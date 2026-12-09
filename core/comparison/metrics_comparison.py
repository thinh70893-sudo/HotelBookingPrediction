"""Read saved metrics and metadata, without fitting or predicting again."""
import json
import pandas as pd
METRICS=['Accuracy','Precision','Recall','F1-score']
SETS=['Training','Validation','Testing']

def metrics_table(runs):
    rows=[]
    for r in runs:
        m=r['metadata']
        for part in SETS:
            e=r['metrics'][part]; (tn,fp),(fn,tp)=e['Confusion Matrix']
            rows.append({'Mã':m['run_id'],'Tên':m['name'],'Thuật toán':m['algorithm'],'Tập':part,'Số mẫu':e['n'],**{k:e[k] for k in METRICS},'TN':tn,'FP':fp,'FN':fn,'TP':tp})
    return pd.DataFrame(rows)

def configurations(runs):
    def dump(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,default=str)
    rows=[]
    for r in runs:
        m=r['metadata'];s=m['split'];t=s['counts']
        rows.append({'Mã':m['run_id'],'Tên':m['name'],'Thuật toán':m['algorithm'],'Nguồn':m.get('source',{}).get('name',''),'Dataset Hash':m['dataset_hash'],'Phiên bản dữ liệu':m.get('source',{}).get('version_id','Cũ'),'Chế độ':m.get('experiment_mode','standard'),'Shared Split':m.get('shared_split_id'),'Leakage':', '.join(m.get('leakage_features',[])),'Cấu hình phân lớp':m.get('feature_selection',{}).get('selection_id',''),'Số thuộc tính':len(m['features']),'Số cột vào thuật toán':m.get('direct_training',{}).get('input_columns',m.get('input_columns')),'Mã hóa CSV':m.get('source',{}).get('encoding'),'Chuẩn hóa CSV':m.get('source',{}).get('scaling'),'Thuộc tính':', '.join(m['features']),'Training':t['train'],'Fit':t['fit'],'Validation':t['validation'],'Testing':t['test'],'Tỷ lệ Test đặt':s['test_ratio'],'Tỷ lệ Validation trong Train':s['validation_ratio_of_train'],'Seed':s['seed'],'Chia theo nhóm':s['grouped'],'Siêu tham số':dump(m['parameters']),'Tiền xử lý':dump(m['preprocessing']),'Quy tắc cố định':dump(m.get('fixed_actions',[])),'Phiên bản':dump(m['versions']),'Split Hash':dump(m['split_hashes'])})
    return pd.DataFrame(rows)

def performance_table(runs,sizes):
    rows=[]
    for r in runs:
        m=r['metadata'];t=m['timing_seconds'];n=r['metrics']['Testing']['n'];rid=m['run_id'];pred=t.get('test_predict')
        rows.append({'Mã':rid,'Tên':m['name'],'Fit cuối (s)':t.get('final_fit'),'Fit Validation (s)':t.get('validation_fit'),'Predict Test (s)':pred,'Test (ms/mẫu)':1000*pred/n if pred is not None and n else None,'Joblib (MB)':sizes.get(rid,0)/1024**2})
    return pd.DataFrame(rows)

def gaps(metrics):
    a=metrics.pivot(index='Mã',columns='Tập',values=METRICS)
    return pd.DataFrame({f'{k} Train–Test':a[k]['Training']-a[k]['Testing'] for k in METRICS}).reset_index()
