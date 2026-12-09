"""Atomic local storage, one immutable folder per experiment."""
from pathlib import Path
import json,uuid,os,shutil
from datetime import datetime,timezone
import numpy as np
import joblib
from config.settings import ROOT
PREFIX={'Logistic Regression':'LR','KNN':'KNN','Decision Tree':'DT','Random Forest':'RF','SVM':'SVM'}

def write_json(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),allow_nan=False),encoding='utf-8')

def save_run(run,name,notes='',root=None):
    if not name.strip():raise ValueError('Nhập tên lần huấn luyện.')
    root=Path(root or ROOT/'saved_models');root.mkdir(parents=True,exist_ok=True); now=datetime.now(timezone.utc);run_id=PREFIX[run['metadata']['algorithm']]+'_'+now.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8];tmp=root/('.tmp_'+run_id);tmp.mkdir();final=root/run_id
    try:
        meta={**run['metadata'],'run_id':run_id,'name':name.strip(),'notes':notes,'saved_at':now.isoformat()};joblib.dump(run['pipeline'],tmp/'pipeline.joblib',compress=3);write_json(tmp/'metadata.json',meta);write_json(tmp/'metrics.json',run['metrics']);np.savez_compressed(tmp/'split_indices.npz',**run['ids']);run['predictions'].to_csv(tmp/'predictions.csv',index=False,encoding='utf-8-sig')
        if 'test_examples' in run:
            examples=run['test_examples'].loc[:,meta['features']].copy()
            examples.to_json(tmp/'test_examples.json',orient='table',force_ascii=False,double_precision=15)
        os.replace(tmp,final)
    except Exception:
        shutil.rmtree(tmp,ignore_errors=True);raise
    return run_id

def list_runs(root=None):
    root=Path(root or ROOT/'saved_models'); rows=[]
    for p in sorted(root.glob('*/metadata.json'),reverse=True):
        if p.parent.name.startswith('.') or not (p.parent/'pipeline.joblib').is_file():continue
        try:
            m=json.loads(p.read_text(encoding='utf-8')); metrics=json.loads((p.parent/'metrics.json').read_text(encoding='utf-8'));rows.append({'run_id':m['run_id'],'name':m['name'],'algorithm':m['algorithm'],'validation_f1':metrics['Validation']['F1-score'],'test_f1':metrics['Testing']['F1-score'],'saved_at':m['saved_at']})
        except (OSError,ValueError,KeyError):continue
    return rows
