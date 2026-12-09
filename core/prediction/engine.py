"""Read-only prediction using the complete fitted Pipeline. No fit in this module."""
import csv, io, calendar
from datetime import date
import numpy as np
import pandas as pd
from core.training.engine import BLOCKED, TARGET, evaluate
from core.data.data_dictionary import REVIEW, FIELDS
from core.visualization.inspection import dense

INTEGER_FIELDS={c for c,v in FIELDS.items() if v[1] in ('Định lượng','Thời gian') and c!='adr'}
LIMITS={'arrival_date_month':set(calendar.month_name[1:]),'is_repeated_guest':{'0','1'},'hotel':{'City Hotel','Resort Hotel'}}
BOUNDS={'arrival_date_year':(1,9999),'arrival_date_week_number':(1,53),'arrival_date_day_of_month':(1,31)}

def csv_input(raw,sep=','):
    text=raw.decode('utf-8-sig'); reader=csv.reader(io.StringIO(text),delimiter=sep); header=next(reader,[])
    if not header or len(set(header))!=len(header) or any(not h.strip() for h in header):raise ValueError('CSV rỗng, tên cột trùng hoặc thiếu tên cột.')
    for i,row in enumerate(reader,2):
        if row and len(row)!=len(header):raise ValueError(f'Dòng CSV {i} có số cột không đúng.')
    df=pd.read_csv(io.StringIO(text),sep=sep,dtype=str,keep_default_na=False,on_bad_lines='error')
    if df.empty:raise ValueError('CSV không có dữ liệu.')
    return df

def validate(frame,schema,pipe,require_target=False):
    """Return ordered raw input, issues and valid row mask. Row IDs are upload positions, not training IDs."""
    if not frame.columns.is_unique or frame.empty:raise ValueError('Dữ liệu trống hoặc tên cột trùng.')
    rows=schema['features']; features=[r['column'] for r in rows]
    if not features or set(features)&BLOCKED or features!=list(pipe.feature_names_in_):raise ValueError('Schema đầu vào không hợp lệ.')
    missing=set(features)-set(frame)
    if missing:raise ValueError('Thiếu cột: '+', '.join(sorted(missing)))
    if require_target and TARGET not in frame:raise ValueError('CSV đánh giá cần cột is_canceled.')
    x=frame[features].copy().reset_index(drop=True); issues=[]
    def add(mask,c,msg,level='Lỗi'):
        for i in np.flatnonzero(np.asarray(mask,dtype=bool)):issues.append({'STT':int(i)+1,'Thuộc tính':c,'Mức':level,'Nội dung':msg})
    pre=pipe.named_steps['preprocess']
    for i,r in enumerate(rows):
        c=r['column'];s=x[c]; empty=s.isna()|s.astype('string').str.strip().eq('').fillna(False);s=s.mask(empty,np.nan)
        add(empty,c,'Giá trị thiếu; Pipeline sử dụng quy tắc đã fit.','Cảnh báo')
        if r['type']=='numeric':
            n=pd.to_numeric(s,errors='coerce');finite=np.isfinite(n.astype(float));add(~empty&~finite,c,'Cần số hữu hạn.');n=n.where(finite,np.nan)
            if c in INTEGER_FIELDS:add(n.notna()&(n%1!=0),c,'Cần số nguyên.')
            lo,hi=BOUNDS.get(c,(0,np.inf)) if c in INTEGER_FIELDS or c=='adr' else (-np.inf,np.inf)
            add(n.notna()&((n<lo)|(n>hi)),c,f'Ngoài miền nghiệp vụ [{lo}, {hi}].');x[c]=n.astype(float)
            scaler=pre.named_transformers_[f'f{i}'].named_steps.get('scale')
            if scaler is not None and hasattr(scaler,'data_min_') and not r.get('fixed_actions') and 'outlier' not in pre.named_transformers_[f'f{i}'].named_steps:
                add(n.notna()&((n<scaler.data_min_[0])|(n>scaler.data_max_[0])),c,'Ngoài min/max đã fit; không tự cắt giá trị.','Cảnh báo')
        else:
            # Preserve raw input. Normalize only for checking, not for a second transform.
            x[c]=s.astype(object);norm=pre.named_transformers_[f'f{i}'].named_steps['normalize'].transform(x[[c]])[:,0]; normalized=pd.Series(norm,dtype='string')
            if c in LIMITS:add(~empty&~normalized.isin(LIMITS[c]),c,'Danh mục không hợp lệ theo nghiệp vụ.')
            cats=r.get('categories_after_normalization')
            if cats is not None:add(~empty&normalized.notna()&~normalized.isin(cats),c,'Danh mục chưa học; dùng cơ chế unknown của encoder.','Cảnh báo')
    for cols,msg in [(['adults','children','babies'],'Tổng số khách bằng 0.'),(['stays_in_week_nights','stays_in_weekend_nights'],'Tổng số đêm bằng 0; cần xác minh.')]:
        if set(cols)<=set(x):add(x[cols].notna().all(axis=1)&x[cols].sum(axis=1).eq(0),'+'.join(cols),msg,'Lỗi' if cols[0]=='adults' else 'Cảnh báo')
    add(x.isna().all(axis=1),'Toàn bộ dòng','Không thể dự đoán đơn không có bất kỳ thông tin đầu vào nào.')
    datecols=['arrival_date_year','arrival_date_month','arrival_date_day_of_month']
    if set(datecols)<=set(x):
        def invalid_date(row):
            if row.isna().any():return False
            try:
                y,m,d=row;date(int(y),list(calendar.month_name).index(str(m)),int(d));return False
            except (ValueError,TypeError,OverflowError):return True
        add(x[datecols].apply(invalid_date,axis=1),'Ngày đến','Ngày tháng không hợp lệ.')
    if require_target:
        y=pd.to_numeric(frame[TARGET],errors='coerce').reset_index(drop=True);add(~y.isin([0,1]),TARGET,'Nhãn thực tế phải là 0 hoặc 1.')
    issues=pd.DataFrame(issues,columns=['STT','Thuộc tính','Mức','Nội dung']);valid=~np.isin(np.arange(len(x))+1,issues.loc[issues['Mức']=='Lỗi','STT'])
    return x,issues,valid

def predict(pipe,x):
    if list(x.columns)!=list(pipe.feature_names_in_) or set(x)&BLOCKED or x.empty:raise ValueError('Đầu vào không khớp Pipeline.')
    if list(pipe.classes_)!=[0,1]:raise ValueError('Nhãn mô hình không hợp lệ.')
    labels=pipe.predict(x);out=pd.DataFrame({'STT':x.index.to_numpy()+1,'Nhãn dự đoán':labels,'Kết quả':np.where(labels==1,'Có khả năng hủy','Không hủy')})
    if hasattr(pipe,'predict_proba'):
        p=pipe.predict_proba(x);out['P(không hủy)']=p[:,0];out['P(hủy)']=p[:,1]
    if hasattr(pipe,'decision_function'):out['Decision Score']=np.asarray(pipe.decision_function(x)).reshape(-1)
    return out

def transformed(pipe,x):
    pre=pipe.named_steps['preprocess'];z=pre.transform(x);names=pre.get_feature_names_out();return pd.DataFrame(dense(z),columns=names,index=x.index)

def evaluation(frame,result):
    y=pd.to_numeric(frame[TARGET].iloc[result['STT'].to_numpy()-1],errors='raise');return evaluate(y,result['Nhãn dự đoán'])

def overlap(run,pipe,x,source):
    """Match transformed feature vectors exactly. A match is not proof of same reservation."""
    from core.selection.analysis import exact_frame
    if source is None or exact_frame(run,[source]) is None:return {'status':'unverified','message':'Không tìm được đúng Dataset Hash; chưa xác minh độc lập.'}
    # Hash fitted feature vectors, not the target or PII.
    cols=list(pipe.feature_names_in_)
    def hashes(f):
        # Use fitted preprocessing so equivalent input codes/values match, including imputation.
        result=[]
        for start in range(0,len(f),1000):
            a=transformed(pipe,f.iloc[start:start+1000]);result.extend(pd.util.hash_pandas_object(a,index=False).tolist())
        return np.asarray(result,dtype=np.uint64)
    h=hashes(x);result={'status':'checked','message':'Đối chiếu vector đặc trưng sau biến đổi; trùng vector không chứng minh trùng đơn. Không trùng cũng không chứng minh độc lập.'}
    for part in ('train','test'):
        ref=hashes(source.loc[run['ids'][part],cols]);result[part+'_matches']=int(np.isin(h,ref).sum())
    return result
