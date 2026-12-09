"""Fit-only statistical feature analysis. No mutation of source data or model."""
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from core.data.data_dictionary import FIELDS,PRIVATE,LEAK,REVIEW
from core.training.engine import TARGET,partition,frame_hash,id_hash
from core.training.split_manager import shared_split,validate_split,PARTS
from core.training.pipeline import NormalizeColumn,categorical

METHODS=('Pearson','Spearman','Mutual Information')

def candidates(df,mode='standard'):
    return [c for c in df if c in FIELDS and c not in PRIVATE|LEAK|{TARGET} and (mode!='official' or c not in REVIEW)]

def partitions(df,source,pair,settings,root=None):
    args=(settings['test']/100,settings['val']/100,int(settings['seed']),settings['grouped'],settings['limit'])
    if pair:
        sid,parts=shared_split(*pair,*args,root=root)
        prefix='raw' if source['kind']=='raw' else 'clean'
        ids={k:parts[prefix+'_'+k] for k in PARTS}
        p=validate_split(df,ids)
        if settings['grouped'] and (p['group_overlap'] or p['group_overlap_fit_validation']):raise ValueError('Nhóm nghiệp vụ giao nhau; chọn phương pháp làm sạch/phân chia khác.')
    else:
        sid=None;p=partition(df,*args);ids={k:df.index.to_numpy()[p[k]].astype('int64') for k in PARTS}
    return sid,ids

def analyze(df,fit_ids,features,method,seed=42):
    if method not in METHODS:raise ValueError('Phương pháp không hợp lệ.')
    if not features or len(set(features))!=len(features) or not set(features)<=set(candidates(df)):raise ValueError('Thuộc tính không hợp lệ.')
    if not len(fit_ids) or len(set(fit_ids))!=len(fit_ids) or not df.index.is_unique or not pd.Index(fit_ids).isin(df.index).all():raise ValueError('STT Fit không hợp lệ.')
    fit=df.loc[fit_ids,features+[TARGET]];y=pd.to_numeric(fit[TARGET],errors='coerce')
    if not y.isin([0,1]).all() or y.nunique()!=2:raise ValueError('Fit cần đủ hai lớp hợp lệ.')
    numeric={c:pd.to_numeric(fit[c],errors='coerce').replace([np.inf,-np.inf],np.nan) for c in features if not categorical(c) or FIELDS[c][1]=='Nhị phân'}
    # Pairwise complete observations; nominal categories never enter a correlation matrix.
    mat=pd.DataFrame({**numeric,TARGET:y},index=fit.index).corr(method='spearman' if method=='Spearman' else 'pearson',min_periods=3)
    rows=[]
    for c in features:
        # Hotel dictionary: all admitted features except ADR are nominal, binary or integer counts/calendar values.
        discrete=c!='adr'
        s=numeric.get(c)
        if s is None:
            # Factorize nominal labels for MI only, as discrete symbols (not ordinal distances).
            raw=NormalizeColumn(True,code=c in ['agent','company']).transform(fit[[c]]).ravel()
            s=pd.Series(raw,index=fit.index);missing=int(s.isna().sum())
        else:missing=int(s.isna().sum())
        val=None;note='';n=len(s)-missing
        if method!='Mutual Information':
            if c not in numeric:note='Danh mục: dùng Mutual Information'
            elif pd.notna(mat.loc[c,TARGET]):val=float(mat.loc[c,TARGET])
            else:note='Không đủ quan sát hoặc thuộc tính không đổi'
        else:
            if n<3 or s.nunique(dropna=True)<2:note='Không đủ quan sát hoặc thuộc tính không đổi'
            elif discrete:
                # Missing gets its own discrete symbol; factorize -1 is a legitimate category.
                x=pd.factorize(s,sort=False)[0].reshape(-1,1)
                val=float(mutual_info_classif(x,y.to_numpy(),discrete_features=True,random_state=seed)[0]);n=len(s)
            else:
                x=s.fillna(s.median()).to_numpy(dtype=float).reshape(-1,1)
                val=float(mutual_info_classif(x,y.to_numpy(),discrete_features=False,random_state=seed)[0]);n=len(s)
        rows.append({'Thuộc tính':c,'Kiểu':FIELDS[c][1],'Điểm':val,'Độ lớn':None if val is None else abs(val),'Số mẫu':n,'Thiếu':missing,'Ghi chú':note or ('Cần xác minh thời điểm ghi nhận' if c in REVIEW else '')})
    ranking=pd.DataFrame(rows).sort_values('Độ lớn',ascending=False,na_position='last',kind='stable').reset_index(drop=True)
    ranking.insert(0,'Hạng',pd.array([i+1 if pd.notna(v) else None for i,v in enumerate(ranking['Điểm'])],dtype='Int64'))
    return mat,ranking

def make_plan(df,source,source_label,token,settings,sid,ids,method,features):
    if not features or len(set(features))!=len(features) or not set(features)<=set(candidates(df,source.get('experiment_mode','standard'))):raise ValueError('Danh sách thuộc tính không hợp lệ.')
    return {'dataset_hash':frame_hash(df),'source':source,'source_label':source_label,'token':token,'settings':settings,'shared_split_id':sid,'split_hashes':{p:id_hash(ids[p]) for p in PARTS},'method':method,'features':list(features)}

def validate_plan(plan,df,source,token,settings,sid,ids,features):
    if (plan['dataset_hash']!=frame_hash(df) or plan['source']!=source or plan['token']!=token or plan['settings']!=settings or plan['shared_split_id']!=sid or plan['split_hashes']!={p:id_hash(ids[p]) for p in PARTS} or plan['features']!=list(features)):
        raise ValueError('Cấu hình đã lưu từ Menu 03 không khớp nguồn, bộ chia hoặc thuộc tính. Hãy phân tích lại hoặc sử dụng cấu hình hiện tại tại Menu 04.')


def training_candidates(df,mode='standard'):
    """All prediction-eligible fields in source order; explicit leakage research remains separate."""
    from core.training.experiment_policy import allowed_features
    return [c for c in df if c in allowed_features(mode) and c not in REVIEW]


def ranking_signature(df,source,token,settings,method,features):
    import hashlib,json
    return hashlib.sha256(json.dumps([frame_hash(df),source,token,settings,method,features],sort_keys=True).encode()).hexdigest()


def ranked_eligible(ranking,eligible):
    """Unscored and ineligible fields must never be promoted into Top K."""
    z=ranking.loc[ranking['Thuộc tính'].isin(eligible) & ranking['Điểm'].notna()].copy()
    z=z.loc[np.isfinite(z['Điểm'].astype(float))]
    return z.sort_values('Độ lớn',ascending=False,kind='stable').reset_index(drop=True)


def top_k_features(ranking,eligible,k):
    z=ranked_eligible(ranking,eligible)
    if isinstance(k,bool) or not isinstance(k,(int,np.integer)) or not 1<=k<=len(z):
        raise ValueError(f'K phải là số nguyên từ 1 đến {len(z)}.')
    chosen=set(z.iloc[:k]['Thuộc tính'])
    return [c for c in eligible if c in chosen]


def analyze_all(df,source,token,pair,settings,features,root=None):
    """One partition, all three rankings. Preserve each method's existing mathematics."""
    sid,ids=partitions(df,source,pair,settings,root=root)
    results={}
    for method in METHODS:
        matrix,ranking=analyze(df,ids['fit'],features,method,int(settings['seed']))
        results[method]={'sig':ranking_signature(df,source,token,settings,method,features),
                         'sid':sid,'ids':ids,'matrix':matrix,'ranking':ranking}
    return results


def resolve_ranking(df,source,token,pair,settings,method,features,analyses=None,local=None,root=None):
    """Reuse a matching analysis; otherwise automatically compute on the current Fit only."""
    sig=ranking_signature(df,source,token,settings,method,features)
    for origin,item in (('menu03',(analyses or {}).get(method)),('menu04',local)):
        if item and item.get('sig')==sig:
            return item,origin
    sid,ids=partitions(df,source,pair,settings,root=root)
    matrix,rank=analyze(df,ids['fit'],features,method,int(settings['seed']))
    return {'sig':sig,'sid':sid,'ids':ids,'matrix':matrix,'ranking':rank},'computed'
