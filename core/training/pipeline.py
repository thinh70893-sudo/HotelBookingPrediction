"""Train-only preprocessing; all estimators compatible with sklearn.clone/joblib."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC, LinearSVC
from core.data.data_dictionary import FIELDS
from core.preprocessing.engine import outlier_bounds

ALGORITHMS=['Logistic Regression','KNN','Decision Tree','Random Forest','SVM']
SCALE_MODELS={'Logistic Regression','KNN','SVM'}

def categorical(c):
    return FIELDS.get(c,('', 'Chưa xác định',''))[1] in ('Danh mục','Danh mục thời gian','Mã danh mục','Nhị phân','Chưa xác định')

class NormalizeColumn(BaseEstimator,TransformerMixin):
    def __init__(self, categorical=False, actions=(), code=False): self.categorical=categorical; self.actions=actions; self.code=code
    def fit(self,X,y=None): return self
    def transform(self,X):
        s=pd.Series(np.asarray(X).reshape(-1))
        for a in self.actions:
            if a['kind']=='fill':
                if isinstance(a['value'],str): s=s.astype(object)
                s=s.fillna(a['value'])
            elif a['kind']=='map': s=s.replace(a['mapping'])
        if self.categorical:
            s=s.astype('string')
            if self.code: s=s.str.replace(r'^([+-]?\d+)\.0+$',r'\1',regex=True)
            return s.to_numpy(dtype=object,na_value=np.nan).reshape(-1,1)
        return pd.to_numeric(s,errors='coerce').replace([np.inf,-np.inf],np.nan).to_numpy(dtype=float).reshape(-1,1)
    def get_feature_names_out(self,input_features=None): return np.asarray(input_features if input_features is not None else ['value'],dtype=object)

class DateOrdinal(BaseEstimator,TransformerMixin):
    """Explicit date conversion for leakage experiments only."""
    def fit(self,X,y=None):return self
    def transform(self,X):
        d=pd.to_datetime(pd.Series(np.asarray(X).reshape(-1)),errors='coerce',format='%Y-%m-%d');return ((d-pd.Timestamp('1970-01-01')).dt.total_seconds()/86400).to_numpy(dtype=float).reshape(-1,1)
    def get_feature_names_out(self,input_features=None):return np.asarray(input_features,dtype=object)

class OutlierTransformer(BaseEstimator,TransformerMixin):
    def __init__(self, config=None): self.config=config
    def fit(self,X,y=None):
        cfg=self.config or {}; s=pd.Series(np.asarray(X,dtype=float).reshape(-1)); self.bounds_=outlier_bounds(s,cfg.get('detection','IQR'),cfg.get('factor',1.5),cfg.get('low',1),cfg.get('high',99)); self.median_=float(s.median());return self
    def transform(self,X):
        a=np.asarray(X,dtype=float).copy(); m=(self.config or {}).get('method'); lo,hi=self.bounds_[:2]
        if m=='Capping': a=np.clip(a,lo,hi)
        elif m=='Median': a[(a<lo)|(a>hi)]=self.median_
        elif m=='Log1p':
            if (a<0).any(): raise ValueError('Log1p yêu cầu giá trị không âm; hãy xử lý dữ liệu âm ở Menu 02.')
            a=np.log1p(a)
        return a
    def get_feature_names_out(self,input_features=None):return np.asarray(input_features if input_features is not None else ['value'],dtype=object)

class CategoryEncoder(BaseEstimator,TransformerMixin):
    def __init__(self, method='Frequency'): self.method=method
    def fit(self,X,y=None):
        s=pd.Series(np.asarray(X).reshape(-1)); counts=s.value_counts(); cats=sorted(counts.index.tolist())
        if self.method=='Binary Mapping':
            if len(cats)!=2: raise ValueError('Binary Mapping yêu cầu đúng 2 danh mục sau điền thiếu trong tập fit. Chọn One-Hot nếu không đủ.')
            self.mapping_=dict(zip(cats,[0,1]))
        else:self.mapping_=(counts/len(s)).to_dict()
        return self
    def transform(self,X):return pd.Series(np.asarray(X).reshape(-1)).map(self.mapping_).fillna(-1 if self.method=='Binary Mapping' else 0).to_numpy(dtype=float).reshape(-1,1)
    def get_feature_names_out(self,input_features=None):return np.asarray(input_features if input_features is not None else ['value'],dtype=object)

def effective_config(features,algorithm,config,scale_default=None):
    cfg=config or {}; rows=[]
    for c in features:
        cat=categorical(c); missing=cfg.get('missing',{}).get(c,{}).get('method'); out=cfg.get('outliers',{}).get(c,{}); enc=cfg.get('encoding',{}).get(c,{}).get('method','One-Hot'); scale=cfg.get('scaling',{}).get(c,{}).get('method',scale_default or ('Standard' if algorithm in SCALE_MODELS else 'None'))
        if cat:
            missing=missing or ('Constant' if c in ['agent','company','country'] else 'Mode'); scale='None'; out={}
            if missing not in ['Mode','Constant']: raise ValueError(f'{c}: phương pháp điền thiếu không phù hợp danh mục.')
            if enc not in ['One-Hot','Frequency','Binary Mapping']:raise ValueError(f'{c}: mã hóa không được hỗ trợ: {enc}')
        else:missing=missing or 'Median'; enc='None'
        rows.append({'column':c,'type':'category' if cat else 'numeric','missing':missing,'encoding':enc,'scaling':scale,'outlier':out})
    return rows

def build_pipeline(features,algorithm,params,config=None,actions=(),seed=42,scale_default=None):
    rows=effective_config(features,algorithm,config,scale_default); transformers=[]
    for i,r in enumerate(rows):
        c=r['column']; cat=r['type']=='category'; fixed=tuple(a for a in actions if a.get('column')==c and a['kind'] in ['fill','map']); method=r['missing']
        fill={'agent':'No_Agent','company':'No_Company','country':'Unknown'}.get(c,'Unknown')
        strategy={'Mean':'mean','Median':'median','Mode':'most_frequent','Constant':'constant'}[method]
        steps=[('normalize',DateOrdinal() if c=='reservation_status_date' else NormalizeColumn(cat,fixed,c in ['agent','company','is_repeated_guest'])),('impute',SimpleImputer(strategy=strategy,fill_value=fill if cat else 0,keep_empty_features=True))]
        if cat:
            steps.append(('category_text',NormalizeColumn(True)))
            steps.append(('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=True) if r['encoding']=='One-Hot' else CategoryEncoder(r['encoding'])))
        else:
            if r['outlier']:steps.append(('outlier',OutlierTransformer(r['outlier'])))
            scaler={'Standard':StandardScaler,'Min-Max':MinMaxScaler,'Robust':RobustScaler}.get(r['scaling'])
            if scaler:steps.append(('scale',scaler()))
        transformers.append((f'f{i}',Pipeline(steps),[c]))
    p=dict(params)
    if algorithm=='Logistic Regression': model=LogisticRegression(random_state=seed,**p)
    elif algorithm=='KNN':model=KNeighborsClassifier(n_jobs=-1,**p)
    elif algorithm=='Decision Tree':model=DecisionTreeClassifier(random_state=seed,**p)
    elif algorithm=='Random Forest':model=RandomForestClassifier(random_state=seed,n_jobs=-1,**p)
    elif algorithm=='SVM':
        variant=p.pop('variant','LinearSVC'); model=LinearSVC(random_state=seed,**p) if variant=='LinearSVC' else SVC(random_state=seed,**p)
    else:raise ValueError('Thuật toán không được hỗ trợ.')
    return Pipeline([('preprocess',ColumnTransformer(transformers,sparse_threshold=1.0,remainder='drop')),('model',model)]),rows
