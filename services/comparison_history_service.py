"""Read-only archives and recoverable deletion; never load models."""
import os,uuid
import pandas as pd
import plotly.io as pio
from services.best_model_service import comparison_path,active_model,selection_history
from services.history_service import read_json
TABLES={'metrics':'metrics_comparison.csv','configuration':'configuration_comparison.csv','performance':'performance.csv','gaps':'generalization_gaps.csv','auc':'roc_auc.csv','latency':'latency.csv','learning':'learning_curve.csv','importance':'feature_importance.csv','research_delta':'research_delta.csv','research_counts':'research_pairwise.csv','pairwise':'pairwise.csv'}
PARTS={'Validation':'validation','Testing':'test','Training':'train'}

def read_archive(cid,root=None):
    folder=comparison_path(cid,root)
    def file(name):
        p=folder/name;return p if p.is_file() and not p.is_symlink() else None
    def obj(name,default=None):
        p=file(name);return read_json(p) if p else default
    m=obj('metadata.json')
    if not m or m.get('comparison_id')!=cid:raise ValueError('Báo cáo không hợp lệ.')
    out={'metadata':m,'models':obj('selected_models.json',[]),'recommendation':obj('recommendation.json',{}),'ranking':pd.DataFrame(obj('ranking.json',[])),'checks':pd.DataFrame(obj('compatibility.json',[])),'importance_info':obj('feature_importance_metadata.json',{}),'research':obj('research_metadata.json',{}),'roc_reference':obj('roc_reference.json',{}),'roc':{}}
    for k,name in TABLES.items():
        p=file(name)
        if p:out[k]=pd.read_csv(p)
    if 'metrics' not in out:raise ValueError('Thiếu bảng chỉ số đã lưu.')
    for part,slug in PARTS.items():
        p=file('roc_'+slug+'.json')
        if p:out['roc'][part]=pio.read_json(p)
    return out

def read_paired(cid,part,root=None,research=False):
    if part not in ('test','validation'):raise ValueError('Tập đánh giá không hợp lệ.')
    folder=comparison_path(cid,root)
    name='research_'+part+'.csv' if research else ('predictions_comparison.csv' if part=='test' else 'validation_comparison.csv')
    p=folder/name;return pd.read_csv(p) if p.is_file() and not p.is_symlink() else None

def delete_comparison(cid,root=None,best_root=None):
    folder=comparison_path(cid,root);active=active_model(best_root)
    if (active and active.get('comparison_id')==cid) or any(x.get('comparison_id')==cid for x in selection_history(best_root)):
        raise ValueError('Báo cáo là căn cứ của Best Model đã xác nhận; không thể xóa.')
    trash=folder.parent/'.trash'
    if trash.is_symlink():raise ValueError('Thư mục lưu trữ không hợp lệ.')
    trash.mkdir(exist_ok=True);dest=trash/(cid+'_'+uuid.uuid4().hex[:8]);os.replace(folder,dest);return dest
