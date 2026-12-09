"""Pure data operations. Row index is the original zero-based record position.
Rules that learn from values are previewed on an explicit reference partition;
never commit learned values to the clean CSV. Refit on actual training folds later.
"""
import numpy as np
import pandas as pd
from core.data.data_dictionary import FIELDS, PRIVATE, LEAK, REVIEW, role

TARGET='is_canceled'
NUMERIC=[c for c,v in FIELDS.items() if v[1]=='Định lượng']
CATEGORICAL=[c for c,v in FIELDS.items() if v[1] in ('Danh mục','Danh mục thời gian','Mã danh mục','Nhị phân') and c not in LEAK]
BLOCKED=PRIVATE|LEAK|{TARGET}
MONTHS='January February March April May June July August September October November December'.split()

def missing_report(df):
    n=df.isna().sum(); return pd.DataFrame({'Thuộc tính':n.index,'Số ô thiếu':n.values,'Tỷ lệ (%)':n.values/max(len(df),1)*100})

def quality_report(df):
    result=[]
    for c in df:
        s=df[c]; bad=pd.Series(False,index=df.index)
        if c in NUMERIC or c in ['arrival_date_year','arrival_date_week_number','arrival_date_day_of_month',TARGET,'is_repeated_guest']:
            n=pd.to_numeric(s,errors='coerce'); bad=s.notna() & (n.isna() | ~np.isfinite(n))
            if c!= 'adr': bad |= n.notna() & ((n<0)|(n%1!=0))
            if c in [TARGET,'is_repeated_guest']: bad |= s.notna() & ~n.isin([0,1])
            if c=='arrival_date_week_number': bad |= n.notna() & ~n.between(1,53)
            if c=='arrival_date_day_of_month': bad |= n.notna() & ~n.between(1,31)
        if c=='arrival_date_month': bad=s.notna() & ~s.isin(MONTHS)
        if c=='reservation_status_date': bad=s.notna() & pd.to_datetime(s,errors='coerce',format='%Y-%m-%d').isna()
        result.append((c,str(s.dtype),int(s.isna().sum()),int(s.nunique()),int(bad.sum()),bool(s.nunique()<=1),bad))
    return pd.DataFrame([r[:-1] for r in result],columns=['Thuộc tính','Kiểu lưu trữ','Thiếu','Phân biệt','Sai miền/kiểu','Không biến thiên']),{r[0]:r[-1] for r in result}

def business_masks(df):
    n=lambda c:pd.to_numeric(df[c],errors='coerce')
    rules={}
    for cols,name in [(['adults','children','babies'],'Tổng số khách = 0'),(['stays_in_week_nights','stays_in_weekend_nights'],'Tổng số đêm = 0')]:
        if set(cols)<=set(df): rules[name]=pd.concat([n(c) for c in cols],axis=1).sum(axis=1,min_count=len(cols)).eq(0)
    if 'adr' in df:
        rules['Giá phòng âm']=n('adr').lt(0);rules['Giá phòng = 0']=n('adr').eq(0);rules['Giá phòng > 1.000 (ngưỡng rà soát)']=n('adr').gt(1000)
    for c,limit in [('adults',10),('children',5),('babies',2)]:
        if c in df: rules[f'{c} > {limit} (ngưỡng rà soát)']=n(c).gt(limit)
    dates=['arrival_date_year','arrival_date_month','arrival_date_day_of_month']
    if set(dates)<=set(df):
        tmp=pd.DataFrame({'year':n(dates[0]),'month':df[dates[1]].map(dict(zip(MONTHS,range(1,13)))),'day':n(dates[2])})
        rules['Ngày đến không hợp lệ']=tmp.notna().all(axis=1)&pd.to_datetime(tmp,errors='coerce').isna()
    return rules

def duplicate_report(df,cols):
    if not cols: raise ValueError('Cần ít nhất một cột để kiểm tra trùng.')
    allmask=df.duplicated(subset=cols,keep=False); excess=df.duplicated(subset=cols,keep='first')
    rows=df.loc[allmask].copy()
    if len(rows):
        groups=rows.groupby(cols,dropna=False,sort=False,observed=True).ngroup()
        rows.insert(0,'Nhóm nghi trùng',groups.map(lambda g:f'DUP_{int(g)+1:06d}'))
    else: rows.insert(0,'Nhóm nghi trùng',pd.Series(dtype='str'))
    return rows,int(excess.sum()),int(rows['Nhóm nghi trùng'].nunique())

def numeric_columns(df): return [c for c in NUMERIC if c in df]

def outlier_bounds(s,method='IQR',factor=1.5,low=1,high=99):
    n=pd.to_numeric(s,errors='coerce'); n=n[np.isfinite(n)]
    if n.empty: return np.nan,np.nan,np.nan,np.nan
    q1,q3=n.quantile([.25,.75]);
    if method=='IQR': a,b=q1-factor*(q3-q1),q3+factor*(q3-q1)
    elif method=='Z-score': a,b=n.mean()-factor*n.std(ddof=0),n.mean()+factor*n.std(ddof=0)
    else: a,b=n.quantile([low/100,high/100])
    return float(a),float(b),float(q1),float(q3)

def outlier_mask(s,bounds):
    n=pd.to_numeric(s,errors='coerce'); return n.lt(bounds[0])|n.gt(bounds[1])

def outlier_report(df,method,factor,low=1,high=99):
    rows=[]
    for c in numeric_columns(df):
        b=outlier_bounds(df[c],method,factor,low,high); count=int(outlier_mask(df[c],b).sum())
        rows.append([c,b[2],b[3],b[0],b[1],count,count/max(len(df),1)*100])
    return pd.DataFrame(rows,columns=['Thuộc tính','Q1','Q3','Ngưỡng dưới','Ngưỡng trên','Số ngoại lai','Tỷ lệ (%)'])

def leakage_report(df):
    return pd.DataFrame([{'Thuộc tính':c,'Vai trò':role(c),'Khuyến nghị':('Loại bắt buộc khỏi X' if c in LEAK|PRIVATE else 'Xác minh thời điểm ghi nhận; mặc định không chọn' if c in REVIEW else 'Tách riêng y' if c==TARGET else 'Ứng viên; xác minh thời điểm dự đoán'),'Phân biệt':int(df[c].nunique())} for c in df])

def leakage_evidence(df,c):
    if TARGET not in df or c not in df:return pd.DataFrame()
    s=df[c].astype('string').fillna('(Thiếu)'); y=df[TARGET].astype('string').fillna('(Thiếu)')
    return pd.crosstab(s,y,dropna=False).reset_index()

def eligible(df): return [c for c in df if c not in BLOCKED]

def reference(df,seed=42):
    # Preview only, not an official split. Keep reference separate from later training.
    if len(df)<2:return df
    return df.sample(n=max(1,int(len(df)*.8)),random_state=seed)

def fit_missing(s,method):
    if method=='Mean': return pd.to_numeric(s,errors='coerce').mean()
    if method=='Median': return pd.to_numeric(s,errors='coerce').median()
    if method=='Mode':
        m=s.mode(dropna=True); return m.iloc[0] if len(m) else np.nan
    raise ValueError(method)

def fill(s,value):
    if pd.isna(value): raise ValueError('Không tìm được giá trị thay thế hợp lệ.')
    if isinstance(value,str) and pd.api.types.is_numeric_dtype(s): s=s.astype('string')
    try:return s.fillna(value)
    except (TypeError,ValueError):return s.astype(object).fillna(value)

def apply_action(df,action):
    kind=action['kind']; out=df.copy(deep=False)
    if kind=='fill':
        c=action['column']; out[c]=fill(df[c],action['value'])
    elif kind=='drop_rows': out=df.drop(index=action['indices'],errors='ignore')
    elif kind=='drop_columns':
        if TARGET in action['columns']:raise ValueError('Không được xóa biến mục tiêu.')
        out=df.drop(columns=action['columns'],errors='ignore')
    elif kind=='map':
        c=action['column'];out[c]=df[c].replace(action['mapping'])
    else:raise ValueError('Thao tác không hợp lệ.')
    if out.empty:raise ValueError('Thao tác làm rỗng dữ liệu; không áp dụng.')
    return out

def replay(df,actions):
    for a in actions:df=apply_action(df,a)
    return df

def encoding_map(s,method):
    vals=s.astype('string').dropna(); counts=vals.value_counts(); cats=sorted(counts.index.tolist())
    if method=='One-Hot':return {c:i for i,c in enumerate(cats)}
    if method=='Binary Mapping':
        if len(cats)!=2:raise ValueError('Binary Mapping yêu cầu đúng 2 danh mục trong tập tham chiếu.')
        return dict(zip(cats,[0,1]))
    if method=='Frequency':return (counts/max(len(vals),1)).to_dict()
    raise ValueError(method)

def encode_page(s,mapping,method):
    text=s.astype('string'); known=text.isin(mapping)
    if method=='One-Hot':
        return pd.DataFrame({f'{s.name}={v}':text.eq(v).fillna(False).astype('uint8') for v in mapping},index=s.index)
    # Unknown binary category -> -1; unknown frequency -> 0, missing same fallback.
    return pd.DataFrame({str(s.name):text.map(mapping).fillna(-1 if method=='Binary Mapping' else 0)},index=s.index)

def scale_params(s,method):
    n=pd.to_numeric(s,errors='coerce'); n=n[np.isfinite(n)]
    if n.empty:raise ValueError('Không có dữ liệu số hợp lệ.')
    if method=='Standard':a,b=n.mean(),n.std(ddof=0)
    elif method=='Min-Max':a,b=n.min(),n.max()-n.min()
    elif method=='Robust':a,b=n.median(),n.quantile(.75)-n.quantile(.25)
    else:a,b=0,1
    return float(a),float(b if b!=0 else 1),bool(b==0)

def scale_values(s,params): return (pd.to_numeric(s,errors='coerce')-params[0])/params[1]
