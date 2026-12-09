"""Verify saved comparison evidence and register one active local model."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json,re,uuid,os,shutil
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from config.settings import ROOT
from services.history_service import run_path,load_pipeline,read_json
from services.comparison_service import build_comparison,list_comparisons
from services.model_storage import write_json
from core.comparison.ranking import rank_models
from core.comparison.metrics_comparison import METRICS
from core.selection.analysis import baseline,input_schema,business
from core.data.data_dictionary import REVIEW
from core.training.experiment_policy import require_prediction


def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def comparison_path(cid,root=None):
    if not re.fullmatch(r'CMP_[A-Za-z0-9_-]+',str(cid)):raise ValueError('Mã so sánh không hợp lệ.')
    base=Path(root or ROOT/'saved_comparisons').resolve();p=base/cid
    if not p.is_dir() or p.is_symlink() or p.resolve().parent!=base:raise ValueError('Không tìm thấy lần so sánh.')
    return p


def verified_comparison(cid, models_root=None, comparisons_root=None):
    p=comparison_path(cid,comparisons_root)
    required=['metadata.json','selected_models.json','recommendation.json','ranking.json','metrics_comparison.csv','compatibility.json']
    if any(not (p/f).is_file() or (p/f).is_symlink() for f in required):raise ValueError('Thiếu file kết quả so sánh hợp lệ.')
    m=read_json(p/'metadata.json'); rec=read_json(p/'recommendation.json'); saved=read_json(p/'selected_models.json')
    if m.get('comparison_id')!=cid or m.get('status')!='comparable' or rec.get('status')!='comparable' or rec.get('partition')!='Validation' or rec.get('criterion')!=m.get('criterion'):raise ValueError('Chỉ xác nhận từ so sánh đủ điều kiện và xếp hạng Validation.')
    result=build_comparison([r['run_id'] for r in saved],models_root,mode=m.get('mode','auto'))
    if result['status']!='comparable':raise ValueError('Các lần chạy hiện không còn đủ điều kiện so sánh.')
    for s,r in zip(saved,result['runs']):
        if any(s.get(k)!=r['metadata'].get(k) for k in ('run_id','algorithm','dataset_hash','split_hashes')):raise ValueError('Thông tin lần chạy đã thay đổi so với bản so sánh.')
    for run in result['runs']:require_prediction(run['metadata'])
    rank,new=rank_models(result['metrics'],result['status'],m['criterion'])
    if rec!=new:raise ValueError('Đề xuất đã lưu không khớp xếp hạng được tính lại.')
    # Display names can change, but evaluation values and ranks cannot.
    for filename, current, cols in [('ranking.json',rank,['Mã','Thuật toán',*METRICS,'Hạng']),('metrics_comparison.csv',result['metrics'],['Mã','Thuật toán','Tập','Số mẫu',*METRICS,'TN','FP','FN','TP'])]:
        old=pd.DataFrame(read_json(p/filename)) if filename.endswith('.json') else pd.read_csv(p/filename)
        order=['Mã']+(['Tập'] if 'Tập' in cols else [])
        try:pd.testing.assert_frame_equal(old[cols].sort_values(order).reset_index(drop=True),current[cols].sort_values(order).reset_index(drop=True),check_dtype=False,rtol=0,atol=1e-12)
        except (AssertionError,KeyError):raise ValueError('Bảng đã lưu không khớp kết quả hiện tại: '+filename)
    return {'metadata':m,'result':result,'ranking':rank,'recommendation':new,'comparison_hashes':{f:sha256(p/f) for f in required}}


def verify_candidate(context,rid,models_root=None, recovered_examples=None):
    if rid not in context['recommendation']['recommended_run_ids']:raise ValueError('Chỉ được chọn mô hình đứng đầu hoặc đồng hạng nhất trên tập Validation.')
    run=next(r for r in context['result']['runs'] if r['metadata']['run_id']==rid)
    # build_comparison omits examples; read original local sample.
    from services.history_service import read_run
    run=read_run(rid,models_root); path=run_path(rid,models_root); hashes={f:sha256(path/f) for f in ('pipeline.joblib','metrics.json','predictions.csv','split_indices.npz','metadata.json')}
    if (path/'test_examples.json').is_file() and not (path/'test_examples.json').is_symlink():hashes['test_examples.json']=sha256(path/'test_examples.json')
    m=run['metadata'];require_prediction(m);pipe=load_pipeline(rid,models_root);require_prediction(m,pipe); features=m['features']
    if not isinstance(pipe,Pipeline) or list(pipe.named_steps)!=['preprocess','model']:raise ValueError('Pipeline không đúng cấu trúc của ứng dụng.')
    check_is_fitted(pipe); model=pipe.named_steps['model'];
    classes={'Logistic Regression':{'LogisticRegression'},'KNN':{'KNeighborsClassifier'},'Decision Tree':{'DecisionTreeClassifier'},'Random Forest':{'RandomForestClassifier'},'SVM':{'LinearSVC','SVC'}}
    if type(model).__name__ not in classes.get(m['algorithm'],set()) or list(pipe.feature_names_in_)!=features or list(pipe.classes_)!=[0,1]:raise ValueError('Pipeline không khớp thuật toán, nhãn hoặc thuộc tính đã lưu.')
    actual_params=model.get_params(deep=False)
    for k,v in m.get('parameters',{}).items():
        if k=='variant':
            if type(model).__name__!=v:raise ValueError('Biến thể SVM không khớp.')
        elif k not in actual_params or actual_params[k]!=v:raise ValueError('Siêu tham số Pipeline không khớp: '+k)
    schema=input_schema(run,pipe)
    examples=run.get('test_examples') if recovered_examples is None else recovered_examples
    if examples is None or examples.empty:raise ValueError('Thiếu mẫu Testing. Khôi phục đúng dữ liệu gốc để kiểm chứng dự đoán.')
    if list(examples.columns)!=features or not examples.index.is_unique or not set(examples.index)<=set(run['ids']['test']):raise ValueError('Mẫu Testing không hợp lệ.')
    p=run['predictions'].query("partition=='test'").set_index('row_id'); actual=pipe.predict(examples); expected=p.loc[examples.index+1,'y_pred'].to_numpy()
    if not np.array_equal(actual,expected):raise ValueError('Dự đoán mẫu không khớp kết quả đã lưu.')
    checks={'status':'verified','sample_count':len(examples),'sample_row_ids':(examples.index+1).tolist(),'sample_predictions_match':True,'sklearn_version':m['versions']['sklearn'],'sha256':hashes,'risky_features':sorted(set(features)&REVIEW),'warnings':m.get('warnings',[]),'limitations':'Kiểm tra nội bộ và dự đoán lại trên mẫu; hash ghi nhận tại lúc kiểm chứng, không chứng minh nguồn gốc hoặc không rò rỉ tuyệt đối.'}
    run['pipeline']=pipe;run['test_examples']=examples
    return {'run':run,'verification':checks,'schema':schema,'baseline':baseline(run)}


def active_model(root=None):
    p=Path(root or ROOT/'best_models')/'active_model.json'
    if not p.exists():return None
    if p.is_symlink():raise ValueError('Active Model không hợp lệ.')
    return read_json(p)


def selection_reason(context, metadata):
    """Explain the verified Validation ranking; never use Testing to select."""
    rec=context['recommendation'];rank=context['ranking'];rid=metadata['run_id'];metric=rec['criterion']
    if rec.get('status')!='comparable' or rec.get('partition')!='Validation' or metric not in METRICS or rid not in rec['recommended_run_ids']:
        raise ValueError('Chưa có căn cứ xếp hạng Validation hợp lệ.')
    selected=rank.loc[rank['Mã']==rid]
    if len(selected)!=1 or int(selected.iloc[0]['Hạng'])!=1:raise ValueError('Mô hình không đứng đầu xếp hạng đã kiểm chứng.')
    row=selected.iloc[0];value=float(row[metric])
    if not np.isfinite(value):raise ValueError('Chỉ số Validation không hợp lệ.')
    text=f"{metadata['algorithm']} đạt {metric} Validation = {value:.2%}, hạng 1 trong {len(rank)} mô hình của báo cáo đã kiểm chứng."
    if len(rec['recommended_run_ids'])>1:
        text+=f" Có {len(rec['recommended_run_ids'])} mô hình đồng hạng; người dùng xác nhận ứng viên đã chọn, không dùng Testing để phá hòa."
    elif len(rank)>1:
        runner_up=float(rank.loc[rank['Mã']!=rid,metric].max())
        text+=f" Cao hơn ứng viên kế tiếp {(value-runner_up)*100:.4f} điểm phần trăm."
    source=metadata.get('source',{})
    if source.get('name'):text+=f" Nguồn dữ liệu: {source['name']}."
    if metadata.get('direct_training',{}).get('training_input')=='direct_csv':text+=' Huấn luyện trực tiếp CSV tương thích.'
    return text+' Testing chỉ dùng đánh giá, không dùng lựa chọn mô hình.'


def activate(context,candidate,reason='',acknowledged=False,root=None,models_root=None,comparisons_root=None,importance_result=None,costs=(0,0)):
    if not acknowledged:raise ValueError('Cần xác nhận điều kiện sử dụng mô hình.')
    m=candidate['run']['metadata'];rid=m['run_id'];cid=context['metadata']['comparison_id']
    # Check source files again immediately before saving; never trust stale session state.
    fresh=verified_comparison(cid,models_root,comparisons_root)
    if fresh['comparison_hashes']!=context['comparison_hashes'] or rid not in fresh['recommendation']['recommended_run_ids']:raise ValueError('Kết quả so sánh đã thay đổi. Kiểm chứng lại.')
    p=run_path(rid,models_root);checks=candidate['verification']
    if checks.get('status')!='verified' or any(sha256(p/f)!=h for f,h in checks['sha256'].items()):raise ValueError('File mô hình đã thay đổi. Kiểm chứng lại.')
    auto_reason=selection_reason(fresh,m)
    note=(reason or '').strip(); final_reason=auto_reason+(' Ghi chú người dùng: '+note if note else '')
    base=Path(root or ROOT/'best_models'); selections=base/'selections';selections.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc);sid='BEST_'+now.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8];tmp=selections/('.tmp_'+sid);tmp.mkdir()
    pointer={'selection_id':sid,'run_id':rid,'comparison_id':cid,'algorithm':m['algorithm'],'pipeline_sha256':checks['sha256']['pipeline.joblib'],'activated_at':now.isoformat(),'schema_version':1}
    try:
        write_json(tmp/'metadata.json',{**pointer,'reason':final_reason,'automatic_reason':auto_reason,'user_note':note,'acknowledged':True,'dataset_hash':m['dataset_hash'],'split_hashes':m['split_hashes']})
        write_json(tmp/'selection_evidence.json',{'recommendation':fresh['recommendation'],'ranking':fresh['ranking'].to_dict('records'),'comparison_hashes':fresh['comparison_hashes']})
        write_json(tmp/'verification.json',checks);write_json(tmp/'evaluation.json',candidate['run']['metrics']);write_json(tmp/'baseline.json',candidate['baseline']);write_json(tmp/'business_analysis.json',business(candidate['run'],*costs));write_json(tmp/'input_schema.json',candidate['schema'])
        if importance_result is not None:
            frame,info=importance_result;frame.to_csv(tmp/'feature_importance.csv',index=False,encoding='utf-8-sig');write_json(tmp/'feature_importance_metadata.json',info)
        os.replace(tmp,selections/sid)
        target=base/('.active_'+uuid.uuid4().hex+'.tmp');write_json(target,pointer);os.replace(target,base/'active_model.json')
    except Exception:shutil.rmtree(tmp,ignore_errors=True);raise
    return pointer


def selection_history(root=None):
    base=Path(root or ROOT/'best_models');out=[]
    for p in sorted((base/'selections').glob('BEST_*/metadata.json'),reverse=True):
        try:out.append(read_json(p))
        except (ValueError,OSError):continue
    return out


def load_active(root=None,models_root=None):
    """Entry point for Menu 08: revalidate pointer and hash before loading."""
    a=active_model(root)
    if not a:raise ValueError('Chưa xác nhận mô hình chính thức.')
    p=run_path(a['run_id'],models_root)
    if not (p/'pipeline.joblib').is_file() or (p/'pipeline.joblib').is_symlink() or sha256(p/'pipeline.joblib')!=a['pipeline_sha256']:raise ValueError('Pipeline chính thức đã thay đổi.')
    sid=a['selection_id']
    if not re.fullmatch(r'BEST_[A-Za-z0-9_-]+',sid):raise ValueError('Mã lựa chọn không hợp lệ.')
    directory=Path(root or ROOT/'best_models')/'selections'/sid
    meta=read_json(directory/'metadata.json');schema=read_json(directory/'input_schema.json')
    if any(meta.get(k)!=a.get(k) for k in ('run_id','comparison_id','pipeline_sha256','selection_id')):raise ValueError('Thông tin mô hình chính thức không khớp.')
    m=read_json(p/'metadata.json');require_prediction(m);pipe=load_pipeline(a['run_id'],models_root);require_prediction(m,pipe)
    if list(pipe.feature_names_in_)!=[r['column'] for r in schema['features']]:raise ValueError('Schema không khớp Pipeline.')
    return a,pipe,schema
