"""Fit estimators from verified CSV values; persist a raw-input inference adapter."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.utils import Bunch
from core.training.pipeline import build_pipeline, categorical
from core.training.engine import TARGET, id_hash, frame_hash
from core.training.split_manager import PARTS


def as_matrix(value):
    return sparse.csr_matrix(value if sparse.issparse(value) else np.asarray(value,dtype=float))

class FittedCSVPreprocessor(BaseEstimator,TransformerMixin):
    """Inference only: same frozen export steps plus fitted residual steps.
    The estimator is trained on CSV data, never by fitting this adapter.
    """
    def __init__(self,features,transformers):
        self.features=features;self.transformers=transformers
        self.feature_names_in_=np.asarray(features,dtype=object)
        self.n_features_in_=len(features)
        self.transformers_=[(f'f{i}',t,[c]) for i,(c,t) in enumerate(zip(features,transformers))]
        self.named_transformers_=Bunch(**{n:t for n,t,_ in self.transformers_})
    def fit(self,X,y=None):raise ValueError('Bộ biến đổi CSV đã fit; không được fit lại.')
    def transform(self,X):
        return sparse.hstack([as_matrix(t.transform(X[[c]])) for c,t in zip(self.features,self.transformers)],format='csr')
    def get_feature_names_out(self,input_features=None):
        return np.asarray([f'f{i}__{n}' for i,(c,t) in enumerate(zip(self.features,self.transformers)) for n in t.get_feature_names_out([c])],dtype=object)
    def __sklearn_is_fitted__(self):return True


def load_direct(folder,df,features,algorithm,params,source,ids,seed,config,actions):
    from services.dataset_service import verify_export,digest
    from services.single_csv_service import direct_source
    import sklearn
    folder=Path(folder);entry,path=verify_export(folder,'single');meta=json.loads((folder/'dataset_metadata.json').read_text(encoding='utf-8'));info=meta['transform']
    expected=direct_source(folder,meta,source.get('experiment_mode','standard'))
    if any(source.get(k)!=v for k,v in expected.items()) or frame_hash(df)!=info['source_hash']:raise ValueError('CSV/nguồn huấn luyện không khớp hồ sơ đã lưu.')
    for n in ('transform_metadata.json','transform_fit_ids.npz','transform_steps.joblib','row_ids.csv','preprocessing_config.json'):
        if digest(folder/n)!=meta['files'][n]:raise ValueError('Hồ sơ biến đổi đã thay đổi: '+n)
    if info['sklearn']!=sklearn.__version__:raise ValueError('Phiên bản sklearn khác lúc xuất CSV; cần tạo CSV tương thích.')
    with np.load(folder/'transform_fit_ids.npz',allow_pickle=False) as z:
        if any(not np.array_equal(z[p],ids[p]) for p in PARTS):raise ValueError('Bộ chia không khớp CSV. Tạo CSV mới tại Menu 02 với cấu hình mong muốn.')
    if id_hash(ids['fit'])!=info['fit_hash']:raise ValueError('Fit hash không khớp.')
    if not np.array_equal(pd.read_csv(folder/'row_ids.csv')['STT gốc'].to_numpy()-1,df.index.to_numpy()):raise ValueError('Thứ tự STT nguồn không khớp CSV.')
    saved=json.loads((folder/'preprocessing_config.json').read_text(encoding='utf-8'))
    if config!=saved['config'] or list(actions)!=saved['cleaning_actions']:raise ValueError('Không ghi đè cấu hình tiền xử lý của CSV đã xuất.')
    prefix=joblib.load(folder/'transform_steps.joblib');maps=info['column_map'];scale_default=('Standard' if info['scaling'] else 'None') if info['encoding'] or info['scaling'] else None
    model_pipe,effective=build_pipeline(features,algorithm,params,config,actions,seed,scale_default)
    # Fit only residual operations that were not exported (e.g. One-Hot for
    # Scaled; no additional fit at all for Encoded & Scaled).
    restore=info.get('restore_missing',{});residual={};fulls=[];output_map={};dtype={c:str for c in info['category_text'] if c in features}
    fit_pos=df.index.get_indexer(ids['fit']);fit_mask=np.zeros(len(df),dtype=bool);fit_mask[fit_pos]=True
    for _,template,cols in model_pipe.named_steps['preprocess'].transformers:
        c=cols[0];p=prefix[c];done=[] if p is None else list(p.named_steps)
        if done!=info['prefix_steps'][c] or done!=[n for n,_ in template.steps][:len(done)]:raise ValueError('Cấu hình bộ biến đổi đã xuất không tương thích: '+c)
        steps=template.steps[len(done):]
        if steps:
            if maps[c]!=[c]:raise ValueError('Không được biến đổi lại cột One-Hot.')
            values=pd.read_csv(path,usecols=[c],dtype={c:dtype[c]} if c in dtype else None,float_precision='round_trip',low_memory=False)
            if c in restore:values[c]=values[c].fillna(restore[c])
            t=clone(Pipeline(steps)).fit(values.loc[fit_mask,[c]]);residual[c]=t
        else:t=None
        full=Pipeline((p.steps if p is not None else [])+(t.steps if t is not None else []));fulls.append(full)
        output_map[c]=list(map(str,full.get_feature_names_out([c])))
        if t is None and output_map[c]!=maps[c]:raise ValueError('Ánh xạ cột đầu ra không khớp: '+c)
    columns=[n for c in features for n in maps[c]];blocks=[];offset=0
    # Reading actual published columns from disk (bounded chunks); no base
    # feature values enter this matrix. PII and label excluded from X.
    with pd.read_csv(path,usecols=columns+[TARGET],dtype=dtype,float_precision='round_trip',chunksize=4000,low_memory=False) as reader:
        for chunk in reader:
            n=len(chunk);labels=pd.to_numeric(chunk[TARGET],errors='raise').to_numpy()
            if not np.array_equal(labels,df[TARGET].iloc[offset:offset+n].to_numpy()):raise ValueError('Nhãn CSV không khớp nguồn.')
            for c in set(features)&set(restore):chunk[c]=chunk[c].fillna(restore[c])
            blocks.append(sparse.hstack([as_matrix(residual[c].transform(chunk[[c]]) if c in residual else chunk[maps[c]].to_numpy()) for c in features],format='csr'));offset+=n
    if offset!=len(df):raise ValueError('Số dòng CSV không khớp.')
    matrix=sparse.vstack(blocks,format='csr');pre=FittedCSVPreprocessor(list(features),fulls)
    # Check replay against published values on each partition before fit.
    for p in PARTS:
        pos=df.index.get_indexer(ids[p][:min(32,len(ids[p]))]);diff=matrix[pos]-pre.transform(df.iloc[pos][features]);diff.eliminate_zeros()
        if diff.nnz and np.max(np.abs(diff.data))>1e-10:raise ValueError('Bộ dự đoán không tái tạo đúng CSV đã xuất.')
    if not np.isfinite(matrix.data).all():raise ValueError('Ma trận huấn luyện còn NaN/Inf.')
    details={'input_columns':int(matrix.shape[1]),'selected_csv_columns':columns,'feature_column_map':output_map,'reused_export_steps':{c:info['prefix_steps'][c] for c in features},'residual_steps':{c:list(t.named_steps) for c,t in residual.items()},'frozen_fit_hash':info['fit_hash'],'export_sha256':entry['sha256'],'training_input':'direct_csv','selection_basis':'original_features'}
    return matrix,Pipeline([('preprocess',pre),('model',model_pipe.named_steps['model'])]),effective,details
