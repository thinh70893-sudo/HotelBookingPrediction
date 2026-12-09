"""One user-named CSV per workflow. Fitted export steps are retained privately.
The published CSV is the training matrix source; original columns are retained
only for lineage, grouped splitting, ranking and replay of the fitted model.
"""
import json, os, re, shutil, tempfile, uuid
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from config.settings import ROOT
from core.data.data_dictionary import PRIVATE, LEAK
from core.training.engine import TARGET, frame_hash, id_hash
from core.training.pipeline import build_pipeline, categorical
from core.training.split_manager import shared_split, PARTS
from services.dataset_service import digest, pair_frames, read_csv, summary, csv_path
from services.model_storage import write_json
from services.preprocessing_review_service import ReviewExport

DEFAULT_SPLIT={'test':20,'val':20,'seed':42,'grouped':True,'limit':None}

def safe_name(name):
    name=str(name).strip()
    if name.lower().endswith('.csv'):name=name[:-4].strip()
    if not name or len(name)>120 or name.endswith(('.', ' ')) or re.search(r'[<>:"/\\|?*\x00-\x1f]',name) or name in ('.','..') or name.split('.')[0].upper() in {'CON','PRN','AUX','NUL',*(f'COM{i}' for i in range(1,10)),*(f'LPT{i}' for i in range(1,10))}:raise ValueError('Tên CSV không hợp lệ.')
    if name.casefold() in {'row_ids','removed_rows','preprocessing_log','dataset_metadata','transform_metadata','preprocessing_config','quality_validation','hotel_booking(1)'}:raise ValueError('Tên CSV được dành riêng.')
    return name+'.csv'

def split_args(settings):return (settings['test']/100,settings['val']/100,int(settings['seed']),bool(settings['grouped']),settings['limit'])

def _apply(t,x):return t.transform(x) if t is not None else x.to_numpy()

def _prefix_steps(c,full,config,enc,scale):
    if c in LEAK:return []
    if enc or scale:
        return [(n,s) for n,s in full.steps if n not in ('encode','category_text') or enc]
    # No optional transformation: retain untouched values unless a learned
    # cleaning operation was explicitly configured. Outlier treatment uses the
    # same fit-only imputation prerequisite as the original pipeline.
    missing=c in config.get('missing',{})
    out=config.get('outliers',{}).get(c,{}).get('method','Giữ nguyên')!='Giữ nguyên'
    if not(missing or out):return []
    return [(n,s) for n,s in full.steps if n in ('normalize','impute') or (n=='outlier' and out)]

class SingleReview(ReviewExport):
    def __init__(self,raw,clean,config,actions,log,source_name,source_sha,leak_selection,encoding,scaling,name,settings=None,root=None,split_root=None,batch_size=4000):
        self.root=Path(root or ROOT/'data'/'processed');self.root.mkdir(parents=True,exist_ok=True)
        self.split_root=Path(split_root or ROOT/'data'/'splits');self._temp=tempfile.TemporaryDirectory(prefix='.review_',dir=self.root);self.work=Path(self._temp.name)
        self.closed=False;self.raw=raw;self._base=self._published=None;self.variants={};self._info=None
        try:
            self.filename=safe_name(name);self.check_name(source_name);self.choices={'single':self.filename}
            a,b=pair_frames(raw,clean);selected=sorted(set(leak_selection))
            if not set(selected)<=LEAK:raise ValueError('Lựa chọn Leakage không hợp lệ.')
            from core.preprocessing.engine import replay
            pd.testing.assert_frame_equal(replay(raw,actions),clean)
            vid='CLEAN_'+uuid.uuid4().hex[:12];self.folder=self.work/vid;self.folder.mkdir()
            folder=self.folder;self.row_ids=a.index.to_numpy(dtype='int64')+1
            a.to_csv(folder/'_source_before_fit.dat',index=False,encoding='utf-8-sig')
            pd.DataFrame({'STT gốc':self.row_ids}).to_csv(folder/'row_ids.csv',index=False)
            # Preserve provenance without exposing extra result CSVs.
            write_json(folder/'preprocessing_log.json',log)
            aa=read_csv(folder/'_source_before_fit.dat');aa.index=a.index;bb=aa.drop(columns=sorted(LEAK));base=aa.drop(columns=selected)
            cfg={k:v for k,v in config.items() if k not in ('encoding','scaling')};fixed=[x for x in actions if x['kind'] in ('fill','map')]
            write_json(folder/'preprocessing_config.json',{'schema_version':3,'source_file':source_name,'source_sha256':source_sha,'config':cfg,'cleaning_actions':fixed,'leak_selection':selected})
            meta={'version_id':vid,'source_name':source_name,'source_sha256':source_sha,'raw_hash':frame_hash(raw),'common_hash':frame_hash(bb),'hashes':{'clean36':frame_hash(aa),'clean34':frame_hash(bb)},'rows':len(aa),'created_at':datetime.now(timezone.utc).isoformat(),'single_csv':True}
            settings=dict(settings or DEFAULT_SPLIT);sid,all_ids=shared_split(raw,bb,meta,*split_args(settings),root=self.work/'splits');ids={p:all_ids['clean_'+p] for p in PARTS}
            np.savez_compressed(folder/'transform_fit_ids.npz',**ids)
            features=[c for c in base if c not in PRIVATE|{TARGET}];fit=base.loc[ids['fit']]
            pipe,_=build_pipeline(features,'Decision Tree',{},cfg,fixed,scale_default='Standard' if scaling else 'None')
            prefixes={};maps={};category_text=[];restore_missing={}
            for _,full,cols in pipe.named_steps['preprocess'].transformers:
                c=cols[0];steps=_prefix_steps(c,full,cfg,encoding,scaling);t=clone(Pipeline(steps)).fit(fit[[c]]) if steps else None;prefixes[c]=t
                names=list(map(str,t.named_steps['encode'].get_feature_names_out([c]))) if t is not None and 'encode' in t.named_steps else [c];maps[c]=names
                if categorical(c) and names==[c] and t is not None:category_text.append(c)
                if not(encoding or scaling) and t is not None and 'outlier' in t.named_steps and c not in cfg.get('missing',{}):
                    restore_missing[c]=float(np.asarray(t.transform(pd.DataFrame({c:[np.nan]}))).ravel()[0])
            cols=[n for c in base for n in maps.get(c,[c])]
            if len(set(cols))!=len(cols):raise ValueError('Trùng tên cột mã hóa.')
            for start in range(0,len(base),batch_size):
                chunk=base.iloc[start:start+batch_size];blocks=[];pending={}
                def flush():
                    if pending:blocks.append(pd.DataFrame(pending,index=chunk.index));pending.clear()
                for c in chunk:
                    t=prefixes.get(c)
                    if t is None:pending[c]=chunk[c];continue
                    v=_apply(t,chunk[[c]]);v=v.toarray() if hasattr(v,'toarray') else np.asarray(v)
                    if 'encode' in t.named_steps:flush();blocks.append(pd.DataFrame(v.astype('int8'),columns=maps[c],index=chunk.index))
                    else:
                        v=v.reshape(-1)
                        if c in restore_missing:v=v.copy();v[chunk[c].isna().to_numpy()]=np.nan
                        pending[c]=v
                flush();out=pd.concat(blocks,axis=1)
                if list(out)!=cols:raise ValueError('Cấu trúc CSV không khớp.')
                out.to_csv(folder/self.filename,index=False,header=start==0,mode='w' if start==0 else 'a',encoding='utf-8-sig' if start==0 else 'utf-8')
            joblib.dump(prefixes,folder/'transform_steps.joblib',compress=3)
            entry={'kind':'single','filename':self.filename,'rows':len(base),'columns':len(cols),'encoding':bool(encoding),'scaling':bool(scaling),'sha256':digest(folder/self.filename),'fit_hash':id_hash(ids['fit']),'column_names':cols,'source_columns':len(base.columns),'leak_selection':selected}
            info={'settings':settings,'split_id':sid,'fit_hash':entry['fit_hash'],'source_hash':frame_hash(base),'category_text':category_text,'column_map':maps,'sklearn':sklearn.__version__,'encoding':bool(encoding),'scaling':bool(scaling),'restore_missing':restore_missing,'prefix_steps':{c:list(t.named_steps) if t is not None else [] for c,t in prefixes.items()}}
            write_json(folder/'transform_metadata.json',info)
            write_json(folder/'quality_validation.json',{'raw':summary(raw),'clean36':summary(aa),'clean34':summary(bb),'reviewed':True,'selected_leakage':selected})
            meta.update(output=entry,transform=info,files={p.name:digest(p) for p in folder.iterdir() if p.is_file()});write_json(folder/'dataset_metadata.json',meta)
            self.meta=meta;self._entries={'single':entry}
        except Exception:self.close();raise

    def check_name(self,source_name):
        if self.filename.casefold()==Path(source_name).name.casefold():raise ValueError('Không được dùng tên CSV gốc.')
        from services.dataset_service import versions,csv_catalog
        for p in versions(self.root):
            if any(e['filename'].casefold()==self.filename.casefold() for e in csv_catalog(p)):raise ValueError('Tên CSV đã tồn tại; chọn tên khác.')

    def ensure(self,kinds):
        if self.closed or set(kinds)!={'single'}:raise ValueError('Chỉ có một CSV kết quả.')

    def publish(self,reviewed,private):
        if self.closed or not(reviewed and private):raise ValueError('Cần xác nhận kết quả và quyền lưu nội bộ.')
        self.check_name(self.meta['source_name'])
        for n,h in self.meta['files'].items():
            if digest(self.folder/n)!=h:raise ValueError('Tệp xem trước đã thay đổi: '+n)
        self.split_root.mkdir(parents=True,exist_ok=True)
        for p in (self.work/'splits').glob('SPLIT_*'):
            dst=self.split_root/p.name
            if dst.exists():
                # NPZ zip timestamps may differ; shared_split verifies IDs and order on reuse.
                if json.loads((dst/'split_metadata.json').read_text())!=json.loads((p/'split_metadata.json').read_text()):raise ValueError('Bộ chia đã tồn tại nhưng không khớp.')
            else:os.replace(p,dst)
        final=self.root/self.folder.name;os.replace(self.folder,final);self.close();return final


def load_single_pair(folder,m):
    for n,h in m['files'].items():
        if digest(csv_path(folder,n))!=h:raise ValueError('File phiên bản đã thay đổi: '+n)
    a=read_csv(folder/'_source_before_fit.dat');ids=pd.read_csv(folder/'row_ids.csv')['STT gốc'];a.index=ids.to_numpy(dtype='int64')-1;b=a.drop(columns=sorted(LEAK))
    if not ids.is_unique or not ids.gt(0).all() or len(a)!=m['rows'] or frame_hash(a)!=m['hashes']['clean36'] or frame_hash(b)!=m['common_hash']:raise ValueError('Nguồn CSV không khớp.')
    cfg=json.loads((folder/'preprocessing_config.json').read_text(encoding='utf-8'))
    if frame_hash(a.drop(columns=cfg['leak_selection']))!=m['transform']['source_hash']:raise ValueError('Nguồn lựa chọn không khớp.')
    return a,b,m,cfg


def direct_source(folder,m,mode='standard'):
    e=m['output'];t=m['transform'];return {'name':e['filename'],'kind':'single','folder':m['version_id'],'version_id':m['version_id'],'source_sha256':m['source_sha256'],'raw_hash':m['raw_hash'],'common_hash':m['common_hash'],'pair_hashes':m['hashes'],'experiment_mode':mode,'representation':'direct_csv','export_sha256':e['sha256'],'export_rows':e['rows'],'export_columns':e['columns'],'source_columns':e['source_columns'],'export_fit_hash':e['fit_hash'],'export_split_id':t['split_id'],'split_settings':t['settings'],'encoding':e['encoding'],'scaling':e['scaling'],'leak_selection':e['leak_selection'],'parent_hash':t['source_hash']}
