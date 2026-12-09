from core.data.data_dictionary import PRIVATE,LEAK,REVIEW,FIELDS

def allowed_features(mode):
    return set(FIELDS)-PRIVATE-{'is_canceled'}-(set() if mode=='leakage_a' else LEAK)

def experimental_leak(m):return bool(set(m.get('features',[]))&LEAK)

def eligible_for_prediction(m):
    f=set(m.get('features',[]))
    return bool(f) and f<=set(FIELDS)-PRIVATE-LEAK-REVIEW-{'is_canceled'} and m.get('experiment_mode')!='leakage_a'

def require_prediction(m,pipe=None):
    if not eligible_for_prediction(m):raise ValueError('Mô hình có cột rò rỉ, định danh hoặc thuộc tính chưa xác minh thời điểm ghi nhận; chỉ dùng nghiên cứu.')
    if pipe is not None and list(pipe.feature_names_in_)!=m['features']:raise ValueError('Pipeline không khớp thuộc tính.')
