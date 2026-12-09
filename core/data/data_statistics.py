import pandas as pd
from .data_dictionary import describe_field, role, PRIVATE


def overview(df):
    return {'rows':len(df), 'cols':len(df.columns), 'missing':int(df.isna().sum().sum()),
            'missing_rows':int(df.isna().any(axis=1).sum()), 'missing_cols':int(df.isna().any().sum()),
            'duplicates':int(df.duplicated().sum()), 'numeric':len(df.select_dtypes(include='number').columns),
            'other':len(df.select_dtypes(exclude='number').columns)}


def profile(df):
    return pd.DataFrame([{'STT':i,'Thuộc tính':c,'Tên tiếng Việt':describe_field(c)[0], 'Kiểu lưu trữ':str(df[c].dtype),
                          'Bản chất':describe_field(c)[1], 'Có dữ liệu':int(df[c].notna().sum()),
                          'Thiếu':int(df[c].isna().sum()), 'Thiếu (%)':round(df[c].isna().mean()*100,4),
                          'Phân biệt':int(df[c].nunique()), 'Vai trò dự kiến':role(c)}
                         for i,c in enumerate(df.columns,1)])


def numeric_summary(s):
    n = pd.to_numeric(s, errors='coerce').dropna()
    if n.empty: return pd.DataFrame(columns=['Chỉ số','Giá trị'])
    q1,q3=n.quantile([.25,.75]); iqr=q3-q1
    vals={'Số giá trị hợp lệ':len(n),'Trung bình':n.mean(),'Độ lệch chuẩn mẫu':n.std(),'Nhỏ nhất':n.min(),
          'Q1 (25%)':q1,'Trung vị (50%)':n.median(),'Q3 (75%)':q3,'Lớn nhất':n.max(), 'IQR':iqr,
          'Ngưỡng dưới IQR':q1-1.5*iqr,'Ngưỡng trên IQR':q3+1.5*iqr,
          'Ngoại lai IQR':int(((n<q1-1.5*iqr)|(n>q3+1.5*iqr)).sum())}
    return pd.DataFrame({'Chỉ số':list(vals),'Giá trị':list(vals.values())})


def frequencies(s):
    # Tách thiếu khỏi giá trị thực, tránh gộp với chuỗi "Thiếu".
    counts=s.dropna().value_counts(sort=True)
    result=pd.DataFrame({'Giá trị':counts.index.astype(str),'Số lượng':counts.values,'Loại':'Có dữ liệu'})
    if s.isna().any():
        result=pd.concat([result,pd.DataFrame([{'Giá trị':'(Thiếu)','Số lượng':int(s.isna().sum()),'Loại':'Thiếu'}])],ignore_index=True)
    result['Tỷ lệ (%)']=result['Số lượng']/len(s)*100 if len(s) else 0
    return result


def target_distribution(df):
    if 'is_canceled' not in df: raise ValueError('Không có cột is_canceled.')
    s=df['is_canceled']; n=pd.to_numeric(s,errors='coerce')
    counts=[int(n.eq(0).sum()),int(n.eq(1).sum()),int(s.isna().sum()),int((s.notna() & ~n.isin([0,1])).sum())]
    return pd.DataFrame({'Nhãn':['Không hủy (0)','Hủy (1)','Thiếu','Không hợp lệ'],'Số lượng':counts,'Tỷ lệ (%)':[x/len(df)*100 for x in counts]})


def hotel_distribution(df):
    if not {'hotel','is_canceled'} <= set(df): return pd.DataFrame()
    n=pd.to_numeric(df['is_canceled'],errors='coerce')
    tmp=pd.DataFrame({'Khách sạn':df['hotel'].fillna('(Thiếu)'), 'Nhãn':n})
    tmp=tmp[tmp['Nhãn'].isin([0,1])]
    if tmp.empty: return pd.DataFrame()
    t=pd.crosstab(tmp['Khách sạn'],tmp['Nhãn']).reindex(columns=[0,1],fill_value=0)
    t.columns=['Không hủy','Hủy']; t['Tổng']=t.sum(axis=1);t['Tỷ lệ hủy (%)']=t['Hủy']/t['Tổng']*100
    return t.reset_index()


def mask_private(df):
    out=df.copy()
    for c in PRIVATE.intersection(out.columns):
        out[c]=out[c].map(lambda v: '••••••' if pd.notna(v) else v)
    return out
