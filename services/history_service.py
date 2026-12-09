"""Local experiment registry: metadata can be viewed without unpickling models."""
from pathlib import Path
import json, os, uuid, re, shutil
import pandas as pd
import numpy as np
import joblib
import sklearn
from config.settings import ROOT
from core.training.engine import evaluate,id_hash,BLOCKED
from services.model_storage import write_json
from core.training.experiment_policy import allowed_features,eligible_for_prediction,experimental_leak

REQUIRED=('metadata.json','metrics.json','split_indices.npz','predictions.csv','pipeline.joblib')

def root_path(root=None):return Path(root or ROOT/'saved_models').resolve()

def run_path(run_id,root=None):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',str(run_id)):raise ValueError('Mã lần chạy không hợp lệ.')
    base=root_path(root); p=base/run_id
    if p.is_symlink() or not p.is_dir() or p.resolve().parent!=base:raise ValueError('Không tìm thấy thư mục lần chạy hợp lệ.')
    return p

def read_json(p):return json.loads(p.read_text(encoding='utf-8'))

def catalog(root=None):
    rows=[]
    for p in sorted(root_path(root).glob('*'),reverse=True):
        if not p.is_dir() or p.name.startswith('.') or p.is_symlink():continue
        r={'run_id':p.name,'name':p.name,'status':'OK'}
        try:
            m=read_json(p/'metadata.json'); r.update({k:m.get(k) for k in ['name','algorithm','saved_at']});r['source']=m.get('source',{}).get('name','');r['features']=len(m.get('features',[]));r['dataset_version']=m.get('source',{}).get('version_id','Cũ / chưa gắn phiên bản');r['dataset_type']=m.get('source',{}).get('kind','');
            if r['dataset_type']=='single':r['dataset_type']=' + '.join(['CSV']+(['One-Hot'] if m['source'].get('encoding') else [])+(['StandardScaler'] if m['source'].get('scaling') else []));
            r['input_columns']=m.get('direct_training',{}).get('input_columns',m.get('input_columns'));
            r['experiment_mode']=m.get('experiment_mode','standard');r['shared_split_id']=m.get('shared_split_id');r['leakage']=experimental_leak(m);r['deployment_eligible']=eligible_for_prediction(m); r['fit_seconds']=m.get('timing_seconds',{}).get('final_fit');
            metrics=read_json(p/'metrics.json');r.update({k:metrics['Testing'][k] for k in ['Accuracy','Precision','Recall','F1-score']});r['validation_f1']=metrics['Validation']['F1-score']
            if m.get('run_id')!=p.name:raise ValueError('Mã metadata không khớp thư mục')
            missing=[n for n in REQUIRED if not (p/n).is_file() or (p/n).is_symlink()];
            if missing:raise ValueError('Thiếu / không hợp lệ: '+', '.join(missing))
        except Exception as e:r['status']=str(e)
        rows.append(r)
    return rows

def read_run(run_id,root=None):
    p=run_path(run_id,root); m=read_json(p/'metadata.json'); metrics=read_json(p/'metrics.json')
    if m.get('run_id')!=run_id:raise ValueError('Mã không khớp.')
    pred=pd.read_csv(p/'predictions.csv');
    with np.load(p/'split_indices.npz',allow_pickle=False) as archive:ids={k:archive[k] for k in archive.files}
    result={'metadata':m,'metrics':metrics,'predictions':pred,'ids':ids}
    if (p/'test_examples.json').is_file():
        try:
            examples=pd.read_json(p/'test_examples.json',orient='table'); features=m['features'];
            if set(features)<=allowed_features(m.get('experiment_mode','standard')) and list(examples.columns)==features and set(examples.index)<=set(ids['test']):result['test_examples']=examples
        except Exception:pass
    return result

def integrity(run):
    m=run['metadata']; p=run['predictions'];ids=run['ids'];checks=[]
    def add(label,ok):checks.append({'Kiểm tra':label,'Đạt':bool(ok)})
    add('Nhãn và quy ước lớp',m.get('target')=='is_canceled' and m.get('positive_label')==1 and p.y_true.isin([0,1]).all() and p.y_pred.isin([0,1]).all())
    add('Không có cột bị chặn theo chế độ',bool(m.get('features')) and set(m['features'])<=allowed_features(m.get('experiment_mode','standard')) and (m.get('experiment_mode')!='leakage_a' or (m.get('shared_split_id') and set(m.get('leakage_features',[]))==set(m['features'])&{'reservation_status','reservation_status_date'}=={'reservation_status','reservation_status_date'})))
    add('Train/Test không giao nhau',not set(ids['train'])&set(ids['test']))
    add('Fit/Validation độc lập và hợp thành Train',not set(ids['fit'])&set(ids['validation']) and set(ids['fit'])|set(ids['validation'])==set(ids['train']))
    for k in ['train','test','fit','validation']:
        add('Hash STT '+k,id_hash(ids[k])==m.get('split_hashes',{}).get(k) and len(np.unique(ids[k]))==len(ids[k]))
    for name,part in [('Training','train'),('Validation','validation'),('Testing','test')]:
        z=p.loc[p.partition.eq(part)]; r=run['metrics'][name]; e=evaluate(z.y_true,z.y_pred) if len(z) else {}
        add(name+' — STT và số mẫu',len(z)==len(ids[part])==r.get('n') and set(z.row_id)==set(ids[part]+1) and z.row_id.is_unique)
        add(name+' — chỉ số khớp dự đoán',bool(e) and e['Confusion Matrix']==r['Confusion Matrix'] and all(np.isclose(e[k],r[k],rtol=0,atol=1e-12) for k in ['Accuracy','Precision','Recall','F1-score']))
    return pd.DataFrame(checks)

def load_pipeline(run_id,root=None):
    p=run_path(run_id,root);m=read_json(p/'metadata.json');f=p/'pipeline.joblib'
    if m.get('versions',{}).get('sklearn')!=sklearn.__version__:raise ValueError('Phiên bản scikit-learn khác lần huấn luyện. Hãy dùng đúng môi trường cũ; vẫn xem được metadata và chỉ số.')
    if f.is_symlink():raise ValueError('Không nạp liên kết tượng trưng.')
    return joblib.load(f)

def update_display(run_id,name,notes,root=None):
    if not name.strip():raise ValueError('Tên không được để trống.')
    p=run_path(run_id,root);m=read_json(p/'metadata.json');m.update(name=name.strip(),notes=notes);tmp=p/('.metadata_'+uuid.uuid4().hex+'.tmp');write_json(tmp,m);os.replace(tmp,p/'metadata.json')

def trash_run(run_id,root=None):
    # Preserve the model currently registered for prediction.
    from services.best_model_service import active_model
    active=active_model(Path(root).resolve().parent/'best_models' if root is not None else None)
    if active and active.get('run_id')==run_id:raise ValueError('Không thể xóa mô hình chính thức. Xác nhận mô hình khác tại Menu 06 trước.')
    p=run_path(run_id,root);trash=p.parent/'.trash';trash.mkdir(exist_ok=True);dest=trash/(p.name+'_'+uuid.uuid4().hex[:8]);shutil.move(str(p),str(dest));return dest
