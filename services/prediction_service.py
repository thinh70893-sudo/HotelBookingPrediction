"""Local prediction registry; never loads user-uploaded serialized models."""
from pathlib import Path
from datetime import datetime,timezone
import os,uuid,re,shutil
import pandas as pd
from config.settings import ROOT
from core.training.engine import BLOCKED
from core.training.experiment_policy import require_prediction
from core.selection.analysis import input_schema
from services.history_service import read_run,run_path,load_pipeline,read_json,integrity
from services.best_model_service import load_active,sha256
from services.model_storage import write_json

def open_model(rid=None,models_root=None,best_root=None):
    if rid is None:
        active,pipe,schema=load_active(best_root,models_root);rid=active['run_id'];digest=active['pipeline_sha256']
    else:
        active=None;path=run_path(rid,models_root);digest=sha256(path/'pipeline.joblib');require_prediction(read_json(path/'metadata.json'));pipe=load_pipeline(rid,models_root);schema=None
    run=read_run(rid,models_root);require_prediction(run['metadata'],pipe)
    if not integrity(run)['Đạt'].all():raise ValueError('Kết quả lần chạy không nhất quán.')
    path=run_path(rid,models_root)
    if sha256(path/'pipeline.joblib')!=digest:raise ValueError('Pipeline thay đổi trong lúc nạp.')
    if list(pipe.named_steps)!=['preprocess','model'] or list(pipe.classes_)!=[0,1] or list(pipe.feature_names_in_)!=run['metadata']['features'] or set(pipe.feature_names_in_)&BLOCKED:raise ValueError('Pipeline không khớp metadata.')
    model=pipe.named_steps['model'];m=run['metadata'];allowed={'Logistic Regression':{'LogisticRegression'},'KNN':{'KNeighborsClassifier'},'Decision Tree':{'DecisionTreeClassifier'},'Random Forest':{'RandomForestClassifier'},'SVM':{'LinearSVC','SVC'}}
    if type(model).__name__ not in allowed.get(m['algorithm'],set()):raise ValueError('Thuật toán Pipeline không khớp metadata.')
    params=model.get_params(deep=False)
    for k,v in m.get('parameters',{}).items():
        if (type(model).__name__!=v if k=='variant' else k not in params or params[k]!=v):raise ValueError('Siêu tham số Pipeline không khớp: '+k)
    current=input_schema(run,pipe)
    if schema is not None and schema!=current:raise ValueError('Schema chính thức không khớp Pipeline hiện tại.')
    run.update(pipeline=pipe,schema=current,pipeline_sha256=digest,active=active);return run

def save_prediction(run, x, predictions, mode, assessment=None, overlap_result=None, root=None, explanation_result=None):
    require_prediction(run['metadata']);features=run['metadata']['features']
    if list(x.columns)!=features or set(features)&BLOCKED or list(predictions['STT'])!=list(x.index+1):raise ValueError('Đầu vào lưu không khớp kết quả.')
    base=Path(root or ROOT/'saved_predictions');base.mkdir(parents=True,exist_ok=True);now=datetime.now(timezone.utc);pid='PRED_'+now.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8];tmp=base/('.tmp_'+pid);tmp.mkdir()
    try:
        meta={'prediction_id':pid,'run_id':run['metadata']['run_id'],'algorithm':run['metadata']['algorithm'],'pipeline_sha256':run['pipeline_sha256'],'selection_id':(run.get('active') or {}).get('selection_id'),'saved_at':now.isoformat(),'mode':mode,'n':len(x),'features':features,'dataset_version':run['metadata'].get('source',{}).get('version_id'),'dataset_hash':run['metadata'].get('dataset_hash')}
        write_json(tmp/'metadata.json',meta);x.assign(STT=x.index+1).to_csv(tmp/'input_data.csv',index=False,encoding='utf-8-sig');predictions.to_csv(tmp/'predictions.csv',index=False,encoding='utf-8-sig')
        if assessment is not None:write_json(tmp/'evaluation.json',assessment)
        if overlap_result is not None:write_json(tmp/'overlap.json',overlap_result)
        if explanation_result is not None:write_json(tmp/'explanation.json',explanation_result)
        os.replace(tmp,base/pid)
    except Exception:shutil.rmtree(tmp,ignore_errors=True);raise
    return pid

def history(root=None):
    base=Path(root or ROOT/'saved_predictions');rows=[]
    for p in sorted(base.glob('PRED_*/metadata.json'),reverse=True):
        try:
            if not p.is_symlink() and not p.parent.is_symlink():rows.append(read_json(p))
        except (OSError,ValueError):continue
    return rows

def prediction_path(pid,root=None):
    base=Path(root or ROOT/'saved_predictions').resolve();p=base/str(pid)
    if not re.fullmatch(r'PRED_[A-Za-z0-9_]+',str(pid)) or not p.is_dir() or p.is_symlink() or p.resolve().parent!=base:raise ValueError('Không tìm thấy lịch sử hợp lệ.')
    return p

def read_prediction(pid,root=None):
    p=prediction_path(pid,root);return {k:p.joinpath(k).read_bytes() for k in ('metadata.json','input_data.csv','predictions.csv','evaluation.json','overlap.json','explanation.json') if p.joinpath(k).is_file() and not p.joinpath(k).is_symlink()}

def trash_prediction(pid,root=None):
    p=prediction_path(pid,root);trash=p.parent/'.trash';trash.mkdir(exist_ok=True);shutil.move(str(p),str(trash/(p.name+'_'+uuid.uuid4().hex[:6])))


def recover_source(run, candidates=(), processed_root=None, data_file=None):
    """Recover exact pre-fit source, not an exported transformed CSV or a new split."""
    from config.settings import DATA_FILE
    from core.selection.analysis import exact_frame
    from services.dataset_service import load_pair
    matched=exact_frame(run,candidates)
    if matched is not None:return matched
    base=Path(processed_root or ROOT/'data'/'processed').resolve()
    name=run['metadata'].get('source',{}).get('folder')
    if name and re.fullmatch(r'[A-Za-z0-9_-]+',str(name)):
        folder=base/name
        if folder.is_dir() and not folder.is_symlink() and folder.resolve().parent==base:
            if (folder/'dataset_metadata.json').is_file():
                a,b,m,cfg=load_pair(folder);matched=exact_frame(run,[a,b,a.drop(columns=cfg['leak_selection'])] if m.get('single_csv') else [a,b])
                if matched is not None:return matched
            elif (folder/'row_ids.csv').is_file() and (folder/'preprocessing_config.json').is_file():
                files=[p for p in folder.glob('*.csv') if p.name not in ('row_ids.csv','preprocessing_log.csv')]
                if len(files)==1:
                    df=pd.read_csv(files[0],low_memory=False);ids=pd.read_csv(folder/'row_ids.csv')['STT gốc']
                    if len(ids)==len(df) and ids.is_unique and ids.gt(0).all() and (ids%1==0).all():
                        df.index=ids.astype('int64').to_numpy()-1;matched=exact_frame(run,[df])
                        if matched is not None:return matched
    path=Path(data_file or DATA_FILE)
    if path.is_file():
        matched=exact_frame(run,[pd.read_csv(path,low_memory=False)])
        if matched is not None:return matched
    raise ValueError('Không tìm được dữ liệu khớp Dataset Hash và nhãn đã lưu. Nạp lại đúng CSV nguồn tại Menu 01 hoặc khôi phục phiên bản đã xử lý. Không chia tập mới.')


def verify_saved_partition(run, source, partition):
    """Replay the final fitted pipeline on exact historical rows; preserve source IDs.

    Historical data bypasses new-booking validation: invalid historical rows must not
    be silently dropped from a saved evaluation. No fit, threshold change or split.
    """
    import numpy as np
    from core.selection.analysis import exact_frame
    from core.prediction.engine import predict,evaluation
    from core.training.engine import TARGET
    require_prediction(run['metadata'],run['pipeline'])
    if partition not in ('Training','Testing','All'):raise ValueError('Tập dữ liệu không hợp lệ.')
    if exact_frame(run,[source]) is None:raise ValueError('Dataset Hash hoặc nhãn nguồn không khớp.')
    if not integrity(run)['Đạt'].all():raise ValueError('Bộ phân chia hoặc kết quả đã lưu không hợp lệ.')
    part={'Training':'train','Testing':'test'}.get(partition)
    ids=run['ids'][part] if part else source.index.to_numpy()
    original=source.loc[ids,run['metadata']['features']+[TARGET]].reset_index(drop=True)
    x=original[run['metadata']['features']].copy()
    p=predict(run['pipeline'],x);p.insert(1,'STT gốc',np.asarray(ids,dtype='int64')+1)
    actual=pd.to_numeric(original[TARGET],errors='raise')
    if not actual.isin([0,1]).all():raise ValueError('Nhãn nguồn không hợp lệ.')
    assessment=evaluation(original,p)
    if part:
        saved=run['predictions'].loc[lambda f:f.partition.eq(part)].set_index('row_id').loc[p['STT gốc']]
        if not np.array_equal(saved.y_true.to_numpy(),actual.to_numpy()) or not np.array_equal(saved.y_pred.to_numpy(),p['Nhãn dự đoán'].to_numpy()):
            raise ValueError('Dự đoán kiểm chứng không khớp kết quả đã lưu; kiểm tra lại môi trường và Pipeline.')
    return run,x,p,assessment,original[[TARGET]]
