"""Optional comparison diagnostics; never fit on Validation or Testing."""
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve,roc_auc_score,f1_score
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from core.selection.analysis import exact_frame
from core.training.engine import TARGET

def positive_scores(model,x):
    if list(model.classes_)!=[0,1]:raise ValueError('Nhãn lớp không hợp lệ.')
    if hasattr(model,'predict_proba'):return np.asarray(model.predict_proba(x)[:,1],dtype=float),'probability'
    if hasattr(model,'decision_function'):return np.asarray(model.decision_function(x),dtype=float),'decision_score'
    raise ValueError('Mô hình không hỗ trợ điểm liên tục.')

def roc_points(run,part):
    p=run['predictions'].query('partition == @part')
    if 'y_score' not in p or p.empty:return None
    v=pd.to_numeric(p.y_score,errors='coerce').to_numpy()
    if not np.isfinite(v).all() or p.y_true.nunique()!=2:return None
    x,y,_=roc_curve(p.y_true,v);return pd.DataFrame({'FPR':x,'TPR':y}),float(roc_auc_score(p.y_true,v))

def latency(pipe,examples,repeats=15):
    if examples is None or examples.empty:raise ValueError('Thiếu mẫu đầu vào đã lưu.')
    # same protocol, one row at a time, no disk load, no fit
    x=[examples.iloc[[i]] for i in range(len(examples))];pipe.predict(x[0]);times=[]
    for i in range(repeats):
        t=time.perf_counter();pipe.predict(x[i%len(x)]);times.append((time.perf_counter()-t)*1000)
    return float(np.median(times)),float(np.percentile(times,95))

def learning_curve_saved(run,pipe,df):
    if exact_frame(run,[df]) is None:raise ValueError('Cần đúng CSV gốc của lần chạy.')
    ids=run['ids']['fit'];val=run['ids']['validation'];features=run['metadata']['features'];y=df[TARGET].astype(int);rows=[]
    seen=set()
    for frac in (.25,.5,.75,1.):
        n=min(len(ids),max(2,int(len(ids)*frac)))
        if n in seen or n<pipe.named_steps['model'].get_params().get('n_neighbors',1):continue
        seen.add(n)
        if n<len(ids) and len(ids)-n<2:continue
        sub=ids if n==len(ids) else train_test_split(ids,train_size=n,stratify=y.loc[ids],random_state=42)[0]
        if y.loc[sub].nunique()!=2:continue
        if run['metadata'].get('direct_training'):
            # Learning Curve is a separate experiment: refit a fresh ordinary
            # pipeline on the subset, never reuse a transformer fit on more rows.
            from core.training.pipeline import build_pipeline
            meta=run['metadata'];cfg={}
            for r in meta['preprocessing']:
                for key in ('missing','encoding','scaling'):cfg.setdefault(key,{})[r['column']]={'method':r[key]}
                if r.get('outlier'):cfg.setdefault('outliers',{})[r['column']]=r['outlier']
            m,_=build_pipeline(features,meta['algorithm'],meta['parameters'],cfg,meta.get('fixed_actions',[]),meta['split']['seed'])
        else:m=clone(pipe)
        m.fit(df.loc[sub,features],y.loc[sub]);rows.append({'Số mẫu Fit':len(sub),'Fit F1':f1_score(y.loc[sub],m.predict(df.loc[sub,features]),zero_division=0),'Validation F1':f1_score(y.loc[val],m.predict(df.loc[val,features]),zero_division=0)})
    if not rows:raise ValueError('Tập Fit quá nhỏ để lập Learning Curve cho cấu hình này.')
    return pd.DataFrame(rows)
