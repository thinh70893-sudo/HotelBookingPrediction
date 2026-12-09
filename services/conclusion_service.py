"""Read-only summary of the confirmed Best Model; never unpickle, fit or predict."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from config.settings import ROOT
from services.best_model_service import active_model, sha256
from services.history_service import read_json, read_run, run_path, integrity
from core.training.experiment_policy import require_prediction
from core.comparison.metrics_comparison import METRICS
from core.comparison.diagnostics import roc_points
from core.data.data_dictionary import describe_field

FEATURE = 'Thuộc tính'
MEAN = 'Mức giảm F1 trung bình'
STD = 'Độ lệch chuẩn'
# Conditional business suggestions, not claims about causal effects or direction.
ADVICE = {
    'lead_time': 'Theo dõi thời gian đặt trước và ưu tiên xác nhận lại các đơn được dự đoán có nguy cơ hủy cao.',
    'previous_cancellations': 'Dùng lịch sử hủy kết hợp với dự đoán để ưu tiên xác nhận đơn; không tự động từ chối khách.',
    'previous_bookings_not_canceled': 'Kết hợp lịch sử đặt phòng thành công khi lập kế hoạch chăm sóc và xác nhận đơn.',
    'market_segment': 'Theo dõi tỷ lệ hủy và hiệu quả xác nhận theo phân khúc thị trường.',
    'distribution_channel': 'Theo dõi nguy cơ hủy theo kênh phân phối để điều chỉnh quy trình xác nhận.',
    'customer_type': 'Xem xét quy trình chăm sóc và xác nhận phù hợp với từng loại khách hàng.',
    'hotel': 'Theo dõi chất lượng dự báo và nhu cầu phòng riêng theo loại khách sạn.',
    'agent': 'Đối chiếu tỷ lệ hủy theo đại lý, kiểm tra quy trình xác nhận với đối tác.',
    'company': 'Đối chiếu kết quả dự báo theo nhóm công ty và kiểm tra quy trình xác nhận với đối tác.',
    'reserved_room_type': 'Theo dõi nhu cầu theo loại phòng đã đặt để hỗ trợ kế hoạch công suất.',
    'is_repeated_guest': 'Xem xét cách xác nhận và chăm sóc khách quay lại phù hợp với nguy cơ dự đoán.',
    'arrival_date_month': 'Theo dõi nhu cầu và rủi ro hủy theo mùa để lập kế hoạch công suất.',
    'arrival_date_week_number': 'Theo dõi nhu cầu và rủi ro hủy theo tuần để lập kế hoạch công suất.',
    'arrival_date_day_of_month': 'Theo dõi nhu cầu theo ngày dự kiến đến để lập kế hoạch phòng.',
    'arrival_date_year': 'Kiểm tra độ ổn định của dự báo theo thời gian trước khi sử dụng cho giai đoạn mới.',
    'stays_in_weekend_nights': 'Kết hợp dự báo hủy với số đêm cuối tuần khi lập kế hoạch phòng.',
    'stays_in_week_nights': 'Kết hợp dự báo hủy với số đêm trong tuần khi lập kế hoạch phòng.',
    'meal': 'Theo dõi nhu cầu gói ăn uống và xác nhận dịch vụ kèm theo đối với đơn có nguy cơ cao.',
    'adults': 'Kiểm tra nhu cầu phòng và số khách khi xác nhận đơn có nguy cơ cao.',
    'children': 'Xác nhận số khách và nhu cầu gia đình khi rà soát đơn có nguy cơ cao.',
    'babies': 'Xác nhận nhu cầu phục vụ gia đình có trẻ nhỏ khi rà soát đơn có nguy cơ cao.',
}


def _file(base, name):
    p = base / name
    if not p.is_file() or p.is_symlink():
        raise ValueError('Thiếu hoặc không hợp lệ: ' + name)
    return p


def _importance(directory, features, test_n):
    """Only use the importance saved inside this particular BEST selection."""
    columns = [FEATURE, MEAN, STD]
    empty = pd.DataFrame(columns=columns)
    p, q = directory/'feature_importance.csv', directory/'feature_importance_metadata.json'
    if not p.exists() and not q.exists():
        return empty, None, 'missing'
    try:
        f = pd.read_csv(_file(directory, p.name), encoding='utf-8-sig')
        info = read_json(_file(directory, q.name))
        if not set(columns)<=set(f) or f[FEATURE].duplicated().any() or set(f[FEATURE])!=set(features):
            raise ValueError('Danh sách thuộc tính không khớp Best Model.')
        f = f[columns].copy()
        for k in (MEAN, STD): f[k] = pd.to_numeric(f[k],errors='raise')
        if not np.isfinite(f[[MEAN, STD]].to_numpy()).all() or (f[STD]<0).any() or (f[MEAN].abs()>1+1e-12).any():
            raise ValueError('Điểm Importance không hợp lệ.')
        if (info['partition']!='Testing' or info['scoring']!='f1 (positive=1)'
                or not 1<=int(info['sample_n'])<=min(test_n,5000)
                or not 2<=int(info['repeats'])<=10
                or not 0<=float(info['original_f1'])<=1):
            raise ValueError('Thông tin thực nghiệm Importance không hợp lệ.')
        top = f[f[MEAN]>0].sort_values([MEAN,FEATURE],ascending=[False,True]).head(5).reset_index(drop=True)
        return top,info,'ok' if len(top) else 'no_positive'
    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError) as ex:
        return empty,None,'invalid'


SOURCE_LABELS = {'raw':'Raw 36', 'clean36':'Clean 36', 'clean34':'Clean 34',
                 'encoded':'Encoded', 'scaled':'Scaled', 'encoded_scaled':'Encoded & Scaled',
                 'single':'CSV kết quả tự đặt tên'}


def _configuration(m, metrics):
    """Report the actual saved training recipe, not the defaults of the algorithm."""
    source=m.get('source',{}); selection=m.get('feature_selection',{}); rows=m.get('preprocessing')
    def methods(kind, key):
        if not isinstance(rows,list):return 'Chưa lưu'
        applicable=[r.get(key) for r in rows if r.get('type')==kind]
        if not applicable:return 'Không có thuộc tính phù hợp'
        if any(v is None for v in applicable):return 'Chưa lưu đầy đủ'
        labels={'None':'Không', 'One-Hot':'One-Hot Encoding','Standard':'StandardScaler',
                'Min-Max':'MinMaxScaler','Robust':'RobustScaler'}
        return ' / '.join(labels.get(v,str(v)) for v in sorted(set(applicable)))
    n=len(m['features']); mode=selection.get('mode')
    scope=f'Toàn bộ ({n})' if mode=='all' else f'Top {n}' if mode=='top' else f'{n} (chưa lưu chế độ chọn)'
    if mode=='top' and selection.get('method'):scope+=' · '+str(selection['method'])
    kind=source.get('kind');counts=m.get('split',{}).get('counts',{})
    return {'source_name':source.get('name') or 'Chưa lưu tên CSV',
            'source_label':SOURCE_LABELS.get(kind,kind or 'Chưa lưu loại CSV'),
            'encoding':methods('category','encoding'),'scaling':methods('numeric','scaling'),
            'scope':scope,'training_n':metrics['Training']['n'],
            'validation_n':metrics['Validation']['n'],'testing_n':metrics['Testing']['n'],
            'total_n':metrics['Training']['n']+metrics['Testing']['n'],
            'fit_n':counts.get('fit'),'refit_recipe':kind in ('encoded','scaled','encoded_scaled'),
            'sample_limit':m.get('split',{}).get('sample_limit'),
            'grouped':m.get('split',{}).get('grouped')}


def _saved_testing_replay(run, active, predictions_root):
    """Only report matching *saved* Menu 08 evidence. Never run inference here."""
    base=Path(predictions_root or ROOT/'saved_predictions'); m=run['metadata']
    expected=run['predictions'].loc[lambda f:f.partition.eq('test'),['row_id','y_true','y_pred']].sort_values('row_id').reset_index(drop=True)
    for p in sorted(base.glob('PRED_*/metadata.json'),reverse=True):
        try:
            if p.parent.is_symlink() or p.is_symlink():continue
            info=read_json(p)
            if (info.get('prediction_id')!=p.parent.name or info.get('mode')!='Testing'
                    or info.get('run_id')!=active['run_id'] or info.get('pipeline_sha256')!=active['pipeline_sha256']
                    or info.get('dataset_hash')!=m['dataset_hash'] or info.get('features')!=m['features']
                    or info.get('n')!=len(expected)):continue
            e=read_json(_file(p.parent,'evaluation.json'))
            if e!=run['metrics']['Testing']:continue
            actual=pd.read_csv(_file(p.parent,'predictions.csv'),encoding='utf-8-sig',usecols=['STT gốc','Nhãn thực tế','Nhãn dự đoán'])
            actual=actual.rename(columns={'STT gốc':'row_id','Nhãn thực tế':'y_true','Nhãn dự đoán':'y_pred'})[list(expected)].sort_values('row_id').reset_index(drop=True)
            if not np.array_equal(actual.to_numpy(),expected.to_numpy()):continue
            return {'prediction_id':info['prediction_id'],'saved_at':info.get('saved_at'),'n':len(expected)}
        except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError):continue
    return None


def load_conclusion(root=None,models_root=None,predictions_root=None):
    base = Path(root or ROOT/'best_models').resolve()
    active = active_model(base)
    if active is None: return None
    sid = active.get('selection_id','')
    if not re.fullmatch(r'BEST_[A-Za-z0-9_-]+',sid): raise ValueError('Mã Best Model không hợp lệ.')
    directory = base/'selections'/sid
    if directory.is_symlink() or not directory.is_dir() or directory.resolve().parent!=(base/'selections').resolve():
        raise ValueError('Không tìm thấy hồ sơ Best Model hợp lệ.')
    meta = read_json(_file(directory,'metadata.json'))
    keys = ('selection_id','run_id','comparison_id','algorithm','pipeline_sha256')
    if any(not active.get(k) or meta.get(k)!=active[k] for k in keys) or meta.get('acknowledged') is not True:
        raise ValueError('Hồ sơ Best Model không khớp xác nhận đã lưu.')
    evidence = read_json(_file(directory,'selection_evidence.json'))
    rec = evidence['recommendation'];rid = active['run_id']
    if rec.get('status')!='comparable' or rec.get('partition')!='Validation' or rec.get('criterion') not in METRICS or rid not in rec.get('recommended_run_ids',[]):
        raise ValueError('Thiếu căn cứ xếp hạng Validation hợp lệ.')
    verification = read_json(_file(directory,'verification.json'))
    hashes = verification['sha256'];p = run_path(rid,models_root)
    if verification.get('status')!='verified' or verification.get('sample_predictions_match') is not True or hashes.get('pipeline.joblib')!=active['pipeline_sha256']:
        raise ValueError('Mô hình chưa được kiểm chứng hợp lệ.')
    # Metadata name/notes can be edited in Menu 05. Check immutable artifacts and the important metadata separately.
    for name in ('pipeline.joblib','metrics.json','predictions.csv','split_indices.npz'):
        if sha256(_file(p,name))!=hashes.get(name): raise ValueError('File kết quả đã thay đổi: '+name+'. Kiểm chứng lại tại Menu 06.')
    _file(p,'metadata.json')
    run = read_run(rid,models_root);m = run['metadata']; require_prediction(m)
    schema = read_json(_file(directory,'input_schema.json'))
    if (m['algorithm']!=active['algorithm'] or m['dataset_hash']!=meta['dataset_hash'] or m['split_hashes']!=meta['split_hashes']
            or schema.get('target')!=m.get('target') or schema.get('positive_label')!=m.get('positive_label')
            or [r['column'] for r in schema['features']]!=m['features'] or not integrity(run)['Đạt'].all()):
        raise ValueError('Dữ liệu, nhãn hoặc cấu hình của Best Model không còn khớp.')
    metrics = read_json(_file(directory,'evaluation.json'))
    if metrics!=run['metrics']:raise ValueError('Chỉ số xác nhận không khớp lần chạy.')
    rank = [r for r in evidence['ranking'] if r['Mã']==rid and r['Hạng']==1]
    criterion = rec['criterion']
    if len(rank)!=1 or not np.isclose(float(rank[0][criterion]),metrics['Validation'][criterion],atol=1e-12,rtol=0):
        raise ValueError('Xếp hạng đã lưu không khớp chỉ số Validation.')
    roc = roc_points(run,'test')
    top,info,status = _importance(directory,m['features'],metrics['Testing']['n'])
    advice=[]
    for c in top[FEATURE]:
        if c in ADVICE and ADVICE[c] not in [r['text'] for r in advice]:
            advice.append({'feature':c,'label':describe_field(c)[0],'text':ADVICE[c]})
        if len(advice)==3:break
    return {'active':active,'metadata':m,'metrics':metrics['Testing'],'criterion':criterion,
            'validation_score':metrics['Validation'][criterion],'candidate_count':len(evidence['ranking']),
            'tied':len(rec['recommended_run_ids'])>1,'auc':None if roc is None else roc[1],
            'top':top,'importance_info':info,'importance_status':status,'advice':advice,
            'configuration':_configuration(m,metrics),'testing_replay':_saved_testing_replay(run,active,predictions_root)}
