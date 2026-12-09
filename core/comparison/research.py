"""Controlled A/B comparison, separate from deployment ranking."""
import pandas as pd
from core.data.data_dictionary import LEAK
from core.comparison.prediction_comparison import paired_predictions,pairwise
from core.comparison.metrics_comparison import METRICS
from services.history_service import integrity

def compare_pair(runs):
    if len(runs)!=2:return None
    modes={r['metadata'].get('experiment_mode'):r for r in runs}
    bmode=next((m for m in ('official','leakage_b','cleaning_clean') if m in modes),None)
    if bmode is None:return None
    if 'leakage_a' in modes:kind='leakage';a,b=modes['leakage_a'],modes[bmode]
    elif 'cleaning_raw' in modes:kind='cleaning';a,b=modes['cleaning_raw'],modes[bmode]
    else:return None
    x,y=a['metadata'],b['metadata'];sx,sy=x['source'],y['source'];errors=[]
    def check(ok,msg):
        if not ok:errors.append(msg)
    check(all(integrity(r)['Đạt'].all() for r in (a,b)),'Kết quả lưu không nhất quán')
    direct=any(s.get('representation')=='direct_csv' for s in (sx,sy))
    check(bool(x.get('shared_split_id')) and bool(y.get('shared_split_id')) and (direct or x.get('shared_split_id')==y.get('shared_split_id')),'Shared Split khác nhau')
    for k in (('source_sha256','raw_hash','common_hash','pair_hashes') if direct else ('version_id','source_sha256','raw_hash','common_hash','pair_hashes')):check(bool(sx.get(k)) and sx.get(k)==sy.get(k),'Khác nguồn: '+k)
    check(x['algorithm']==y['algorithm'] and x['parameters']==y['parameters'] and x['versions']==y['versions'],'Thuật toán, siêu tham số hoặc thư viện khác nhau')
    check(all(x['split'].get(k)==y['split'].get(k) for k in ('seed','grouped','test_ratio','validation_ratio_of_train','sample_limit')),'Khác cấu hình chia')
    check(all(r['metadata']['split'].get('grouped') and r['metadata']['split'].get('group_overlap_train_test')==0 and r['metadata']['split'].get('group_overlap_fit_validation')==0 for r in (a,b)),'Cần chia nhóm, không giao nhóm giữa các tập')
    for p in ('test','validation'):
        check(set(a['ids'][p])==set(b['ids'][p]),'Khác STT '+p)
        def labels(r):
            z=r['predictions'];return z.loc[z.partition==p].set_index('row_id').y_true.sort_index()
        check(labels(a).equals(labels(b)),'Khác nhãn '+p)
    def parent(s):
        if s.get('kind')=='single':return 'clean'+str(36-len(s.get('leak_selection',[])))
        return s.get('kind')
    if kind=='leakage':
        check(parent(sx)=='clean36' and parent(sy)=='clean34','Sai loại CSV')
        check(x['dataset_hash']==sx.get('pair_hashes',{}).get('clean36') and y['dataset_hash']==sy.get('common_hash'),'Hash CSV không khớp')
        check(set(x['features'])-set(y['features'])==LEAK and set(y['features'])<=set(x['features']) and [c for c in x['features'] if c not in LEAK]==y['features'],'Chỉ được khác đúng 2 cột Leakage, cùng thứ tự cột chung')
        check([r for r in x['preprocessing'] if r['column'] not in LEAK]==y['preprocessing'] and [r for r in x['fixed_actions'] if r['column'] not in LEAK]==y['fixed_actions'],'Khác Pipeline trên cột chung')
        for p in ('train','fit'):check(set(a['ids'][p])==set(b['ids'][p]),'Khác STT '+p)
    else:
        check(parent(sx)=='raw' and parent(sy)=='clean34','Sai loại CSV')
        check(x['dataset_hash']==sx.get('raw_hash') and y['dataset_hash']==sy.get('common_hash'),'Hash CSV không khớp')
        if direct:check(not sy.get('encoding') and not sy.get('scaling'),'Đối chứng làm sạch cần CSV không bật biến đổi bổ sung.')
        check(x['features']==y['features'] and not set(x['features'])&LEAK,'Thuộc tính đầu vào không giống nhau hoặc có Leakage')
        for p in ('train','fit'):check(set(b['ids'][p])<=set(a['ids'][p]),'Clean không phải tập con của Raw: '+p)
    if errors:return {'kind':kind,'valid':False,'errors':errors}
    rows=[]
    for part in ('Validation','Testing'):
        for metric in METRICS:
            av=a['metrics'][part][metric];bv=b['metrics'][part][metric];rows.append({'Tập':part,'Chỉ số':metric,'A':av,'B':bv,'A - B (điểm %)':100*(av-bv)})
    paired={p:paired_predictions([a,b],'comparable',p) for p in ('test','validation')}
    counts,_=pairwise(paired['test'],[x['run_id'],y['run_id']])
    return {'kind':kind,'valid':True,'errors':[],'a':x['run_id'],'b':y['run_id'],'delta':pd.DataFrame(rows),'paired':paired,'counts':counts,'fit_counts':[len(a['ids']['fit']),len(b['ids']['fit'])]}

def compare_features(runs):
    """Controlled comparison: A is strict superset of B; no automatic deployment ranking."""
    from core.data.data_dictionary import PRIVATE,LEAK,FIELDS
    if len(runs)!=2:return None
    a,b=sorted(runs,key=lambda r:len(r['metadata']['features']),reverse=True)
    x,y=a['metadata'],b['metadata'];fa,fb=x['features'],y['features'];errors=[]
    def check(ok,msg):
        if not ok:errors.append(msg)
    check(all(integrity(r)['Đạt'].all() for r in (a,b)),'Kết quả lưu không nhất quán')
    check(set(fb)<set(fa) and [c for c in fa if c in fb]==fb,'B phải là tập con thực sự của A, giữ cùng thứ tự các cột chung')
    check(set(fa)<=set(FIELDS)-PRIVATE-LEAK-{'is_canceled'},'Không dùng định danh, nhãn hoặc Leakage')
    check(x['dataset_hash']==y['dataset_hash'] and x.get('source')==y.get('source'),'Cần cùng nguồn và phiên bản dữ liệu')
    check(x.get('experiment_mode')==y.get('experiment_mode') and x.get('experiment_mode')!='leakage_a','Cần cùng chế độ huấn luyện không Leakage')
    check(x.get('shared_split_id')==y.get('shared_split_id'),'Shared Split khác nhau')
    check(x['algorithm']==y['algorithm'] and x['parameters']==y['parameters'] and x['versions']==y['versions'],'Khác thuật toán, siêu tham số hoặc thư viện')
    check(all(x['split'].get(k)==y['split'].get(k) for k in ('seed','grouped','test_ratio','validation_ratio_of_train','sample_limit')),'Khác cấu hình chia')
    check(all(r['metadata']['split'].get('grouped') and r['metadata']['split'].get('group_overlap_train_test')==0 and r['metadata']['split'].get('group_overlap_fit_validation') in (0,None) for r in (a,b)),'Cần chia theo nhóm, không giao nhóm giữa các tập')
    for p in ('fit','train','validation','test'):check(set(a['ids'][p])==set(b['ids'][p]),'Khác STT '+p)
    for p in ('train','validation','test'):
        def labels(r):
            z=r['predictions'];return z.loc[z.partition==p].set_index('row_id').y_true.sort_index()
        check(labels(a).equals(labels(b)),'Khác nhãn '+p)
    for k in ('preprocessing','fixed_actions'):
        check([r for r in x.get(k,[]) if r['column'] in fb]==y.get(k,[]),'Khác xử lý cột chung: '+k)
    for m in (x,y):
        sel=m.get('feature_selection')
        if sel:check(sel.get('fit_hash')==m['split_hashes']['fit'],'Cấu hình lựa chọn thuộc tính không khớp tập Fit')
    if errors:return {'kind':'features','valid':False,'errors':errors}
    rows=[]
    for part in ('Validation','Testing'):
        for metric in METRICS:
            av=a['metrics'][part][metric];bv=b['metrics'][part][metric];rows.append({'Tập':part,'Chỉ số':metric,'A':av,'B':bv,'A - B (điểm %)':100*(av-bv)})
    paired={p:paired_predictions([a,b],'comparable',p) for p in ('test','validation')};counts,_=pairwise(paired['test'],[x['run_id'],y['run_id']])
    return {'kind':'features','valid':True,'errors':[],'a':x['run_id'],'b':y['run_id'],'delta':pd.DataFrame(rows),'paired':paired,'counts':counts,'fit_counts':[len(a['ids']['fit']),len(b['ids']['fit'])],'feature_counts':[len(fa),len(fb)],'removed_features':[c for c in fa if c not in fb]}
