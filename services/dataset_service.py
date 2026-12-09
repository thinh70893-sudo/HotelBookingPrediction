"""Immutable full CSV pairs, original row lineage and file checksums."""
import hashlib,json,os,uuid,shutil
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
from config.settings import ROOT
from core.data.data_dictionary import FIELDS,LEAK,PRIVATE
from core.preprocessing.engine import replay,quality_report,business_masks
from core.training.engine import frame_hash
from services.model_storage import write_json

FILES={'clean36':'hotel_booking_clean_36.csv','clean34':'hotel_booking_clean_34.csv'}
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def read_csv(p):return pd.read_csv(p,low_memory=False,float_precision='round_trip')

def summary(df):
    q,_=quality_report(df)
    return {'rows':len(df),'columns':len(df.columns),'missing':int(df.isna().sum().sum()),'duplicates':int(df.duplicated().sum()),'invalid_values':int(q['Sai miền/kiểu'].sum()),'business_flags':{k:int(v.sum()) for k,v in business_masks(df).items()},'direct_leakage':sorted(set(df)&LEAK)}

def pair_frames(raw,clean):
    if set(raw)!=set(FIELDS) or len(raw.columns)!=36 or list(raw.columns)!=list(clean.columns):raise ValueError('Cần đúng cấu trúc 36 cột gốc; không xóa cột trong bước làm sạch cơ bản.')
    if clean.empty or not raw.index.is_unique or not clean.index.is_unique or not clean.index.isin(raw.index).all():raise ValueError('STT gốc không hợp lệ.')
    y=pd.to_numeric(clean.is_canceled,errors='coerce')
    if not y.isin([0,1]).all() or y.nunique()!=2 or not y.equals(pd.to_numeric(raw.loc[clean.index,'is_canceled'],errors='coerce')):raise ValueError('Nhãn phải hợp lệ, đủ hai lớp và không thay đổi.')
    return clean,clean.drop(columns=sorted(LEAK))

def save_pair(raw,clean,config,actions,log,source_name,source_sha,reviewed,root=None,leak_selection=None,encoding=False,scaling=False,split_root=None,materialize=False):
    if not reviewed:raise ValueError('Cần xác nhận đã kiểm tra các bước làm sạch.')
    a,b=pair_frames(raw,clean)
    selected=sorted(LEAK if leak_selection is None else set(leak_selection))
    if not set(selected)<=LEAK:raise ValueError('Lựa chọn rò rỉ không hợp lệ.')
    extra_name='hotel_booking_clean_35_drop_'+selected[0]+'.csv' if len(selected)==1 else None
    # Check actual operation lineage, including per-step row removals; no PII in removal log.
    state=raw;removed=[];logs=[x for x in log if x.get('Dòng trước')!=x.get('Dòng sau')];i=0
    for act in actions:
        new=replay(state,[act]);gone=state.index.difference(new.index)
        if len(gone):
            label=logs[i] if i<len(logs) else {};i+=1
            removed.extend({'STT gốc':int(j)+1,'Bước':label.get('Bước','Làm sạch'),'Lý do':label.get('Thao tác',act['kind'])} for j in gone)
        state=new
    pd.testing.assert_frame_equal(state,clean)
    base=Path(root or ROOT/'data'/'processed');base.mkdir(parents=True,exist_ok=True);vid='CLEAN_'+uuid.uuid4().hex[:12];tmp=base/('.tmp_'+vid);tmp.mkdir()
    try:
        for kind,df in [('clean36',a),('clean34',b)]:df.to_csv(tmp/FILES[kind],index=False,encoding='utf-8-sig')
        if extra_name:a.drop(columns=selected).to_csv(tmp/extra_name,index=False,encoding='utf-8-sig')
        pd.DataFrame({'STT gốc':a.index+1}).to_csv(tmp/'row_ids.csv',index=False)
        pd.DataFrame(removed,columns=['STT gốc','Bước','Lý do']).to_csv(tmp/'removed_rows.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(log,columns=['Bước','Thao tác','Dòng trước','Dòng sau','Cột trước','Cột sau','Ô thiếu trước','Ô thiếu sau','Thời gian']).to_csv(tmp/'preprocessing_log.csv',index=False,encoding='utf-8-sig')
        cfg={k:v for k,v in config.items() if k not in ('encoding','scaling')};fixed=[x for x in actions if x['kind'] in ('fill','map')]
        write_json(tmp/'preprocessing_config.json',{'schema_version':2,'source_file':source_name,'source_sha256':source_sha,'config':cfg,'cleaning_actions':fixed,'status':'unfitted_configuration','leak_selection':selected,'optional_research_csv':extra_name})
        aa=read_csv(tmp/FILES['clean36']);bb=read_csv(tmp/FILES['clean34']);aa.index=bb.index=a.index;pd.testing.assert_frame_equal(aa.drop(columns=sorted(LEAK)),bb)
        quality={'raw':summary(raw),'clean36':summary(aa),'clean34':summary(bb),'removed_rows':len(removed),'retention':len(a)/len(raw),'reviewed':True,'pending_fit':cfg.get('missing',{}),'pair_verified':True,'leak_selection':selected,'optional_research_csv':extra_name,'pending_outliers':cfg.get('outliers',{})}
        write_json(tmp/'quality_validation.json',quality)
        meta={'version_id':vid,'source_name':source_name,'source_sha256':source_sha,'raw_hash':frame_hash(raw),'common_hash':frame_hash(bb),'hashes':{'clean36':frame_hash(aa),'clean34':frame_hash(bb)},'rows':len(a),'optional_research_csv':extra_name,'created_at':datetime.now(timezone.utc).isoformat(),'files':{p.name:digest(p) for p in tmp.iterdir()}}
        published=None
        if materialize:
            from services.transform_export_service import materialize_cleaning
            published,info=materialize_cleaning(raw,bb,meta,cfg,fixed,split_root=split_root)
            if info:
                # Internal originals retain all pre-fit values for leakage-free training.
                meta['base_files']={k:'_base_'+f for k,f in FILES.items()}
                for k,f in FILES.items():os.replace(tmp/f,tmp/meta['base_files'][k])
                public36=aa.copy()
                for c in info['columns']:public36[c]=published[c]
                public36.to_csv(tmp/FILES['clean36'],index=False,encoding='utf-8-sig');published.to_csv(tmp/FILES['clean34'],index=False,encoding='utf-8-sig')
                if extra_name:public36.drop(columns=selected).to_csv(tmp/extra_name,index=False,encoding='utf-8-sig')
                meta['published_cleaning']=info
                quality.update(clean36=summary(public36),clean34=summary(published),published_cleaning=info)
                write_json(tmp/'quality_validation.json',quality)
        if encoding or scaling:
            from services.transform_export_service import export_variants
            meta['variants']=export_variants(tmp,raw,bb,meta,cfg,fixed,encoding,scaling,split_root=split_root,published=published)
        meta['files']={p.name:digest(p) for p in tmp.iterdir() if p.is_file()}
        write_json(tmp/'dataset_metadata.json',meta);os.replace(tmp,base/vid)
    except Exception:shutil.rmtree(tmp,ignore_errors=True);raise
    return base/vid

def csv_path(folder,filename):
    folder=Path(folder)
    if Path(filename).name!=filename:raise ValueError('Tên CSV không hợp lệ.')
    path=folder/filename
    if not path.exists():
        if (folder/'.trash').is_symlink():raise ValueError('Kho lưu trữ không hợp lệ.')
        path=folder/'.trash'/filename
    if path.is_symlink() or not path.is_file():raise ValueError('CSV không tồn tại: '+filename)
    return path

def csv_catalog(folder):
    folder=Path(folder);m=json.loads((folder/'dataset_metadata.json').read_text(encoding='utf-8'))
    if m.get('single_csv'):
        e=m['output'];return [e] if Path(e['filename']).name==e['filename'] and (folder/e['filename']).is_file() and not (folder/e['filename']).is_symlink() else []
    entries=[{'kind':k,'filename':f,'rows':m['rows'],'columns':36 if k=='clean36' else 34} for k,f in FILES.items()]
    if m.get('optional_research_csv'):entries.append({'kind':'clean35','filename':m['optional_research_csv'],'rows':m['rows'],'columns':35})
    entries.extend({'kind':k,**v} for k,v in m.get('variants',{}).items())
    return [v for v in entries if Path(v['filename']).name==v['filename'] and (folder/v['filename']).is_file() and not (folder/v['filename']).is_symlink()]

def archive_csv(folder,kind):
    folder=Path(folder);entry=next((e for e in csv_catalog(folder) if e['kind']==kind),None)
    if entry is None:raise ValueError('CSV không có trong danh sách.')
    path=folder/entry['filename'];trash=folder/'.trash';trash.mkdir(exist_ok=True)
    if trash.is_symlink() or (trash/path.name).exists():raise ValueError('Kho xóa không hợp lệ.')
    os.replace(path,trash/path.name)

def verify_export(folder,kind):
    folder=Path(folder);entry=next((e for e in csv_catalog(folder) if e['kind']==kind),None)
    if entry is None:raise ValueError('CSV đã xóa hoặc không tồn tại.')
    m=json.loads((folder/'dataset_metadata.json').read_text(encoding='utf-8'));path=csv_path(folder,entry['filename'])
    if digest(path)!=m['files'][entry['filename']]:raise ValueError('CSV đã thay đổi: '+path.name)
    if m.get('single_csv'):
        for n in ('transform_metadata.json','transform_fit_ids.npz','transform_steps.joblib','row_ids.csv','preprocessing_config.json'):
            if digest(csv_path(folder,n))!=m['files'][n]:raise ValueError('Hồ sơ biến đổi đã thay đổi: '+n)
    if kind in m.get('variants',{}):
        for name in ('transform_metadata.json','transform_fit_ids.npz'):
            if digest(csv_path(folder,name))!=m['files'][name]:raise ValueError('Hồ sơ biến đổi không khớp.')
        info=json.loads((folder/'transform_metadata.json').read_text(encoding='utf-8'))
        if info['source_hash']!=m['common_hash'] or info['variants'][kind]!=m['variants'][kind]:raise ValueError('Nguồn biến đổi không khớp.')
    return entry,path

def load_pair(folder):
    folder=Path(folder);m=json.loads((folder/'dataset_metadata.json').read_text(encoding='utf-8'))
    if m['version_id']!=folder.name:raise ValueError('Mã phiên bản sai.')
    if m.get('single_csv'):
        from services.single_csv_service import load_single_pair
        return load_single_pair(folder,m)
    for f in [*FILES.values(),*m.get('base_files',{}).values(),'row_ids.csv','preprocessing_config.json','quality_validation.json','removed_rows.csv','preprocessing_log.csv']:
        if digest(csv_path(folder,f))!=m['files'][f]:raise ValueError('File phiên bản đã thay đổi: '+f)
    ids=pd.read_csv(folder/'row_ids.csv')['STT gốc'];a,b=[read_csv(csv_path(folder,m.get('base_files',FILES)[k])) for k in ('clean36','clean34')]
    if not ids.is_unique or not ids.gt(0).all() or not (ids%1==0).all() or len(ids)!=len(a) or len(a)!=len(b):raise ValueError('STT không khớp.')
    a.index=b.index=ids.astype('int64').to_numpy()-1
    pd.testing.assert_frame_equal(a.drop(columns=sorted(LEAK)),b)
    if set(a)!=set(FIELDS) or frame_hash(a)!=m['hashes']['clean36'] or frame_hash(b)!=m['hashes']['clean34'] or frame_hash(b)!=m['common_hash']:raise ValueError('Hash/cấu trúc dữ liệu không khớp.')
    cfg=json.loads((folder/'preprocessing_config.json').read_text(encoding='utf-8'))
    extra=m.get('optional_research_csv')
    if extra:
        selected=cfg.get('leak_selection',[])
        if len(selected)!=1 or not set(selected)<=LEAK or extra!='hotel_booking_clean_35_drop_'+selected[0]+'.csv':raise ValueError('Cấu trúc CSV bổ sung không hợp lệ.')
        if digest(csv_path(folder,extra))!=m['files'][extra]:raise ValueError('CSV bổ sung đã thay đổi.')
        ex=read_csv(csv_path(folder,extra));ex.index=a.index
        public=read_csv(csv_path(folder,FILES['clean36'])) if m.get('base_files') else a
        public.index=a.index;pd.testing.assert_frame_equal(public.drop(columns=selected),ex)
    return a,b,m,cfg

def versions(root=None):return sorted(p for p in Path(root or ROOT/'data'/'processed').glob('CLEAN_*') if p.is_dir() and not p.is_symlink() and (p/'dataset_metadata.json').is_file())
