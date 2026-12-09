"""Check independent evaluation cohorts, not identical model configurations."""
import re
import pandas as pd
from services.history_service import integrity
from core.data.data_dictionary import REVIEW
from core.training.experiment_policy import eligible_for_prediction

PARTS=('train','fit','validation','test')

def same_row_origin(a,b):
    """Equal dataset hash, or a documented common Raw/Clean pair with shared split.

    Row IDs alone are not evidence of a common source. Cross-CSV comparison
    deliberately requires the existing legacy lineage metadata.
    """
    if a.get('dataset_hash')==b.get('dataset_hash'):return True
    x,y=a.get('source',{}),b.get('source',{})
    if not a.get('shared_split_id') or not b.get('shared_split_id'):return False
    # New independently named CSVs may share the same original cohort even
    # when version IDs differ. Verify each source lineage independently;
    # the caller separately checks exact evaluation IDs and labels.
    new=any(s.get('representation')=='direct_csv' for s in (x,y))
    if new:
        if not all(x.get(k) and x.get(k)==y.get(k) for k in ('source_sha256','raw_hash')):return False
    elif a['shared_split_id']!=b['shared_split_id'] or not all(x.get(k) and x.get(k)==y.get(k) for k in ('version_id','source_sha256','raw_hash','common_hash','pair_hashes')):return False
    for m,s in ((a,x),(b,y)):
        kind=s.get('kind')
        if kind in ('encoded','scaled','encoded_scaled'):kind='clean34'
        expected=s.get('parent_hash') if kind=='single' and s.get('representation')=='direct_csv' else s.get('raw_hash') if kind=='raw' else s.get('pair_hashes',{}).get(kind) if kind in ('clean34','clean36') else None
        if not expected or m.get('dataset_hash')!=expected:return False
    return True

def compatibility(runs,controlled=False):
    if len(runs)<2:raise ValueError('Chọn ít nhất hai lần huấn luyện.')
    ids=[r['metadata']['run_id'] for r in runs]
    if len(set(ids))!=len(ids):raise ValueError('Mỗi lần chạy chỉ được chọn một lần.')
    rows=[]
    def check(scope,name,ok,detail='',level='error'):
        rows.append({'Phạm vi':scope,'Kiểm tra':name,'Đạt':bool(ok),'Mức độ':level,'Chi tiết':detail})
    for r in runs:
        m=r['metadata'];rid=m['run_id'];p=r['predictions'];s=m.get('split',{})
        try:
            for item in integrity(r).to_dict('records'):check(rid,item['Kiểm tra'],item['Đạt'])
            check(rid,'Chỉ có ba tập dự đoán hợp lệ',set(p.partition)=={'train','validation','test'})
            tr=p[p.partition=='train'].set_index('row_id').y_true
            va=p[p.partition=='validation'].set_index('row_id').y_true
            check(rid,'Nhãn Validation khớp nhãn Training',tr.reindex(va.index).equals(va))
            check(rid,'Đủ hai lớp ở từng tập',all(p.loc[p.partition==k,'y_true'].nunique()==2 for k in ('train','validation','test')))
        except Exception as ex:check(rid,'Kiểm chứng nội bộ',False,str(ex))
        check(rid,'Dataset Hash hợp lệ',bool(re.fullmatch('[0-9a-f]{64}',str(m.get('dataset_hash','')))))
        overlap=s.get('group_overlap_train_test')
        check(rid,'Không ghi nhận nhóm nghiệp vụ giao Train/Test',overlap==0,f'Số nhóm giao: {overlap}',level='fairness')
        overlap_val=s.get('group_overlap_fit_validation')
        check(rid,'Không ghi nhận nhóm giao Fit/Validation',overlap_val in (0,None),f'Số nhóm giao: {overlap_val}',level='fairness')
        check(rid,'Có số liệu giao nhóm Fit/Validation',overlap_val is not None,'Lần chạy cũ chưa ghi số liệu này.',level='warning')
        check(rid,'Chia theo nhóm nghiệp vụ',s.get('grouped') is True,'Không chia theo nhóm: cần thận trọng với bản ghi tương tự.',level='warning')
        risky=sorted(set(m.get('features',[]))&REVIEW)
        check(rid,'Đủ điều kiện dự đoán chính thức',eligible_for_prediction(m),'Cột rò rỉ, định danh hoặc chưa xác minh thời điểm: '+', '.join(risky),level='fairness')
        check(rid,'Cảnh báo khi huấn luyện',not m.get('warnings'),'; '.join(m.get('warnings',[])),level='warning')
    base=runs[0];bm=base['metadata']
    for r in runs[1:]:
        m=r['metadata'];scope=bm['run_id']+' ↔ '+m['run_id']
        check(scope,'Cùng nguồn STT đã xác minh',same_row_origin(bm,m),'Cùng hash hoặc cùng phiên bản cha Raw/Clean và Shared Split đã lưu.',level='fairness')
        check(scope,'Cùng Dataset Hash',bm.get('dataset_hash')==m.get('dataset_hash'),'Khác CSV được phép nếu xác minh nguồn và tập đánh giá chung.',level='fairness' if controlled else 'warning')
        for part in PARTS:
            check(scope,'Cùng STT '+part,set(base['ids'][part])==set(r['ids'][part]),'Fit/Train có thể khác khi so sánh hiệu quả; Validation/Test phải giống.',level='fairness' if controlled or part in ('validation','test') else 'warning')
        for part in ('train','validation','test'):
            def labels(run):
                p=run['predictions'];return p.loc[p.partition==part].set_index('row_id').y_true.sort_index()
            try:ok=labels(base).equals(labels(r))
            except Exception:ok=False
            check(scope,'Cùng nhãn thực tế '+part,ok,level='fairness' if controlled or part!='train' else 'warning')
        def non_scale(meta):
            return [{k:v for k,v in item.items() if k!='scaling'} for item in meta.get('preprocessing',[])]
        check(scope,'Cùng thuộc tính đầu vào',bm.get('features')==m.get('features'),'Khác Features được phép khi so sánh hiệu quả; không quy kết riêng do thuật toán.',level='fairness' if controlled else 'warning')
        check(scope,'Cùng xử lý thiếu, ngoại lai, mã hóa và quy tắc cố định',non_scale(bm)==non_scale(m) and bm.get('fixed_actions',[])==m.get('fixed_actions',[]),'Khác Pipeline được phép khi so sánh hiệu quả.',level='fairness' if controlled else 'warning')
        for field,title in [('algorithm','Thuật toán'),('parameters','Siêu tham số'),('versions','Phiên bản thư viện')]:
            check(scope,title+' giống nhau',bm.get(field)==m.get(field),'Khác biệt cấu hình không tự động chặn xếp hạng.',level='warning')
    df=pd.DataFrame(rows)
    if (~df['Đạt'] & df['Mức độ'].eq('error')).any():status='invalid'
    elif (~df['Đạt'] & df['Mức độ'].eq('fairness')).any():status='reference'
    else:status='comparable'
    return status,df
