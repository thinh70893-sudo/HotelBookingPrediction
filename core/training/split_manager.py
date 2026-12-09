"""Persist common evaluation partitions based on original row IDs."""
import hashlib,json,os,uuid,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from config.settings import ROOT
from core.data.data_dictionary import FIELDS,PRIVATE,LEAK,REVIEW
from services.model_storage import write_json

PARTS=('train','test','fit','validation')
def shared_split(raw,clean,meta,test_ratio=.2,validation_ratio=.2,seed=42,grouped=True,sample_limit=None,root=None):
    from core.training.engine import partition,frame_hash,id_hash
    if frame_hash(raw)!=meta['raw_hash'] or frame_hash(clean)!=meta['common_hash']:raise ValueError('Nguồn gốc hoặc phiên bản sạch không khớp hash.')
    settings={'version_id':meta['version_id'],'raw_hash':meta['raw_hash'],'common_hash':meta['common_hash'],'test_ratio':test_ratio,'validation_ratio':validation_ratio,'seed':int(seed),'grouped':bool(grouped),'sample_limit':sample_limit}
    sid='SPLIT_'+hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:24]
    base=Path(root or ROOT/'data'/'splits');base.mkdir(parents=True,exist_ok=True);folder=base/sid
    if folder.exists():
        m=json.loads((folder/'split_metadata.json').read_text(encoding='utf-8'))
        with np.load(folder/'split_indices.npz',allow_pickle=False) as z:ids={k:z[k] for k in z.files}
        if m['settings']!=settings or any(id_hash(v)!=m['hashes'][k] for k,v in ids.items()) or set(ids)!={f'{a}_{p}' for a in ('raw','clean') for p in PARTS} or any(hashlib.sha256(np.asarray(v,dtype='int64').tobytes()).hexdigest()!=m.get('order_hashes',{}).get(k) for k,v in ids.items()):raise ValueError('Shared Split đã thay đổi.')
    else:
        p=partition(raw,test_ratio,validation_ratio,seed,grouped,sample_limit);orig={k:raw.index.to_numpy()[p[k]].astype('int64') for k in PARTS};surv=clean.index.to_numpy()
        common={k:orig[k][np.isin(orig[k],surv)] for k in PARTS}
        # Evaluation cohort identical. Raw fit includes discarded rows assigned to Fit only.
        r={'fit':orig['fit'],'validation':common['validation'],'test':common['test']};r['train']=np.concatenate([r['fit'],r['validation']]);common['train']=np.concatenate([common['fit'],common['validation']]);ids={**{'raw_'+k:v for k,v in r.items()},**{'clean_'+k:v for k,v in common.items()}}
        for name,df in [('raw',raw),('clean',clean)]:validate_split(df,{k:ids[name+'_'+k] for k in PARTS})
        tmp=base/('.tmp_'+uuid.uuid4().hex);tmp.mkdir()
        try:
            np.savez_compressed(tmp/'split_indices.npz',**ids);write_json(tmp/'split_metadata.json',{'split_id':sid,'settings':settings,'hashes':{k:id_hash(v) for k,v in ids.items()},'counts':{k:len(v) for k,v in ids.items()},'order_hashes':{k:hashlib.sha256(np.asarray(v,dtype='int64').tobytes()).hexdigest() for k,v in ids.items()}});os.replace(tmp,folder)
        except Exception:shutil.rmtree(tmp,ignore_errors=True);raise
    return sid,ids

def validate_split(df,ids):
    from core.training.engine import TARGET,BLOCKED
    y=pd.to_numeric(df[TARGET],errors='coerce');out={'y':y.astype(int)}
    if not df.index.is_unique or not y.isin([0,1]).all():raise ValueError('Dữ liệu/nhãn không hợp lệ.')
    for p in PARTS:
        idx=np.asarray(ids[p],dtype='int64');pos=df.index.get_indexer(idx)
        if (pos<0).any() or len(np.unique(idx))!=len(idx) or y.iloc[pos].nunique()!=2:raise ValueError('Shared Split không hợp lệ/thiếu lớp: '+p)
        out[p]=pos
    s={k:set(ids[k]) for k in PARTS}
    if s['train']&s['test'] or s['fit']&s['validation'] or s['fit']|s['validation']!=s['train']:raise ValueError('Các tập giao nhau hoặc không hợp thành Training.')
    cols=[c for c in FIELDS if c in df and c not in BLOCKED|REVIEW];g=pd.util.hash_pandas_object(df[cols],index=False).to_numpy();out['group_columns']=cols;out['group_overlap']=len(set(g[out['train']])&set(g[out['test']]));out['group_overlap_fit_validation']=len(set(g[out['fit']])&set(g[out['validation']]));return out
