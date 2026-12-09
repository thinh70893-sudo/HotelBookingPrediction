"""Legacy V6 multi-variant CSV exports, fitted on the shared Fit cohort.
Legacy training replays the representation recipe on original columns.
New user-named direct CSV exports are handled by single_csv_service.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from core.data.data_dictionary import PRIVATE, LEAK
from core.training.engine import TARGET, id_hash
from core.training.pipeline import build_pipeline, categorical
from core.training.split_manager import shared_split, PARTS
from services.model_storage import write_json

VARIANTS = {
    'encoded': ('hotel_booking_encoded.csv', True, False),
    'scaled': ('hotel_booking_scaled.csv', False, True),
    'encoded_scaled': ('hotel_booking_encoded_scaled.csv', True, True),
}
LABELS = {'encoded':'Encoded – Mã hóa', 'scaled':'Scaled – Chuẩn hóa', 'encoded_scaled':'Encoded & Scaled – Kết hợp'}

def selected_variants(encoding=False, scaling=False):
    return [k for k, (_, e, s) in VARIANTS.items() if (not e or encoding) and (not s or scaling)]

def recipe_config(config, kind):
    """Only change scaling for variants; categories always need numeric encoding for sklearn."""
    cfg={k:v for k,v in (config or {}).items() if k not in ('encoding','scaling')}
    return cfg, ('Standard' if VARIANTS[kind][2] else 'None') if kind in VARIANTS else None

def export_variants(folder, raw, clean, meta, config, actions, encoding, scaling, split_root=None, batch_size=4000, published=None, only_kinds=None):
    from services.dataset_service import digest
    folder=Path(folder); kinds=selected_variants(encoding,scaling)
    # Menu 02 can prepare one selected output at a time for review. The
    # original bulk-export policy and all transformation math stay unchanged.
    if only_kinds is not None:
        requested=set(only_kinds)
        if not requested<=set(kinds):raise ValueError('CSV xem trước không thuộc lựa chọn biến đổi.')
        kinds=[k for k in kinds if k in requested]
        encoding=any(VARIANTS[k][1] for k in kinds)
        scaling=any(VARIANTS[k][2] for k in kinds)
    if not kinds:return {}
    sid,all_ids=shared_split(raw,clean,meta,root=split_root)
    ids={k:all_ids['clean_'+k] for k in PARTS}
    fit=clean.loc[ids['fit']]
    features=[c for c in clean if c not in PRIVATE|LEAK|{TARGET}]
    cfg,_=recipe_config(config,'encoded_scaled')
    # Fit identical per-column transformers used by Menu 04. No full dense matrix.
    pipeline,_=build_pipeline(features,'Logistic Regression',{},cfg,actions,scale_default='Standard' if scaling else 'None')
    fitted={cols[0]:clone(t).fit(fit[cols]) for _,t,cols in pipeline.named_steps['preprocess'].transformers}
    maps={};stats={}
    for c,t in fitted.items():
        if categorical(c):
            names=list(map(str,t.named_steps['encode'].get_feature_names_out([c])))
            maps[c]=names
        elif scaling:
            s=t.named_steps['scale'];stats[c]={'mean':float(s.mean_[0]),'scale':float(s.scale_[0]),'var':float(s.var_[0])}
    schema={k:[n for c in clean for n in (maps[c] if VARIANTS[k][1] and c in maps else [c])] for k in kinds}
    if any(len(set(v))!=len(v) for v in schema.values()):raise ValueError('Tên cột sau One-Hot bị trùng.')
    for start in range(0,len(clean),batch_size):
        chunk=clean.iloc[start:start+batch_size]; enc_values={};normal={};scaled={}
        for c,t in fitted.items():
            if categorical(c):
                if encoding:
                    v=t.transform(chunk[[c]]);v=v.toarray() if hasattr(v,'toarray') else v
                    enc_values[c]=pd.DataFrame(v.astype('int8'),columns=maps[c],index=chunk.index)
            else:
                v=chunk[[c]]
                for name,step in t.steps:
                    if name=='scale':
                        normal[c]=np.asarray(v).reshape(-1);scaled[c]=np.asarray(step.transform(v)).reshape(-1);break
                    v=step.transform(v)
                else:normal[c]=np.asarray(v).reshape(-1)
        for kind in kinds:
            filename,e,s=VARIANTS[kind];blocks=[];pending={}
            def flush():
                if pending:blocks.append(pd.DataFrame(pending,index=chunk.index));pending.clear()
            for c in chunk:
                if c in enc_values and e:flush();blocks.append(enc_values[c])
                elif c in normal:pending[c]=scaled[c] if s else normal[c]
                else:pending[c]=published.loc[chunk.index,c] if published is not None and c in maps else chunk[c]
            flush();out=pd.concat(blocks,axis=1)
            if list(out)!=schema[kind] or len(out)!=len(chunk):raise ValueError('Cấu trúc xuất không khớp.')
            # UTF-8 BOM only once; avoid dense conversion of whole dataset.
            out.to_csv(folder/filename,index=False,header=start==0,mode='w' if start==0 else 'a',encoding='utf-8-sig' if start==0 else 'utf-8')
    np.savez_compressed(folder/'transform_fit_ids.npz',**ids)
    result={}
    for kind in kinds:
        filename,e,s=VARIANTS[kind]
        result[kind]={'filename':filename,'encoding':e,'scaling':s,'rows':len(clean),'columns':len(schema[kind]),'sha256':digest(folder/filename),'parent':'clean34','fit_hash':id_hash(ids['fit']),'shared_split_id':sid,'column_names':schema[kind]}
    write_json(folder/'transform_metadata.json',{'schema_version':1,'source_hash':meta['common_hash'],'split_id':sid,'fit_hash':id_hash(ids['fit']),'fit_rows':len(fit),'settings':{'test_ratio':.2,'validation_ratio':.2,'seed':42,'grouped':True,'sample_limit':None},'category_columns':maps if encoding else {},'scaling_statistics':stats,'variants':result,'policy':'Fit-only; full-row export; original-feature recipe replay for training; PII and target preserved only in CSV.'})
    return result

def materialize_cleaning(raw, clean, meta, config, actions, split_root=None):
    """Apply only explicitly selected learned cleaning operations to all rows.
    Keep the pre-fit base separate so later Fit/Training can learn anew.
    """
    columns=[c for c in clean if c not in PRIVATE|LEAK|{TARGET} and (c in config.get('missing',{}) or c in config.get('outliers',{}))]
    if not columns:return clean,None
    sid,parts=shared_split(raw,clean,meta,root=split_root);fit_ids=parts['clean_fit'];fit=clean.loc[fit_ids]
    pipe,_=build_pipeline(columns,'Decision Tree',{},config,actions,scale_default='None')
    result=clean.copy()
    for _,t,cols in pipe.named_steps['preprocess'].transformers:
        c=cols[0];steps=[(n,s) for n,s in t.steps if n not in ('encode','category_text','scale')];v=clone(t).set_params(steps=steps).fit(fit[[c]]).transform(clean[[c]])
        if c not in config.get('missing',{}):
            # Keep unselected missing entries in a clean-only snapshot.
            v=np.asarray(v).reshape(-1);v[clean[c].isna().to_numpy()]=np.nan
        result[c]=np.asarray(v).reshape(-1)
    return result,{'fit_hash':id_hash(fit_ids),'fit_rows':len(fit_ids),'shared_split_id':sid,'columns':columns,'policy':'selected learned cleaning only; re-fit from base for training'}
