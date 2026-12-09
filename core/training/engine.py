"""Independent partitions, official sklearn metrics, reproducible experiment payload."""
import hashlib, json, time, warnings, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report
from core.data.data_dictionary import FIELDS,PRIVATE,LEAK,REVIEW
from .pipeline import build_pipeline
TARGET='is_canceled'; BLOCKED=PRIVATE|LEAK|{TARGET}

def evaluate(y,pred):
    kw=dict(average='binary',pos_label=1,zero_division=0)
    return {'Accuracy':float(accuracy_score(y,pred)),'Precision':float(precision_score(y,pred,**kw)),'Recall':float(recall_score(y,pred,**kw)),'F1-score':float(f1_score(y,pred,**kw)),'Confusion Matrix':confusion_matrix(y,pred,labels=[0,1]).tolist(),'classification_report':classification_report(y,pred,labels=[0,1],target_names=['Không hủy (0)','Hủy (1)'],output_dict=True,zero_division=0),'n':len(y)}

def frame_hash(df):
    # No identifiers in digest; normalize categorical codes to strings via source data.
    frame=df[[c for c in sorted(df.columns) if c not in PRIVATE]]
    h=hashlib.sha256(json.dumps(list(frame.columns)).encode());h.update(pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes());return h.hexdigest()

def id_hash(ids):return hashlib.sha256(np.sort(np.asarray(ids,dtype='int64')).tobytes()).hexdigest()

def partition(df,test_ratio=.2,validation_ratio=.2,seed=42,grouped=True,sample_limit=None):
    if TARGET not in df:raise ValueError('Thiếu biến mục tiêu is_canceled.')
    y=pd.to_numeric(df[TARGET],errors='coerce')
    if not y.isin([0,1]).all() or y.nunique()!=2:raise ValueError('Nhãn phải chỉ gồm 0 và 1, không thiếu và đủ hai lớp; xử lý tại Menu 02.')
    if not df.index.is_unique:raise ValueError('STT gốc phải duy nhất.')
    y=y.astype(int); positions=np.arange(len(df));
    if sample_limit and sample_limit<len(df):positions,_=train_test_split(positions,train_size=int(sample_limit),stratify=y,random_state=seed)
    # Fixed grouping columns independent of selected features; no labels/PII/post-booking fields.
    group_cols=[c for c in FIELDS if c in df and c not in BLOCKED|REVIEW];groups=pd.util.hash_pandas_object(df[group_cols],index=False).to_numpy() if group_cols else None
    if grouped and groups is None:raise ValueError('Không có cột nghiệp vụ để chia theo nhóm.')
    def split(pos,ratio):
        if grouped:
            a,b=next(GroupShuffleSplit(n_splits=1,test_size=ratio,random_state=seed).split(pos,y.iloc[pos],groups[pos]));return pos[a],pos[b]
        return train_test_split(pos,test_size=ratio,random_state=seed,stratify=y.iloc[pos])
    train,test=split(positions,test_ratio); fit,val=split(train,validation_ratio)
    for name,idx in [('Train',train),('Validation',val),('Fit',fit),('Test',test)]:
        if y.iloc[idx].nunique()!=2:raise ValueError(f'{name} không đủ hai lớp. Đổi tỷ lệ, seed hoặc tăng dữ liệu.')
    overlap=0 if groups is None else len(set(groups[train])&set(groups[test]))
    return {'train':train,'test':test,'fit':fit,'validation':val,'group_columns':group_cols,'group_overlap':overlap,'y':y}

def train_experiment(df,features,algorithm,params,config=None,actions=(),source=None,test_ratio=.2,validation_ratio=.2,seed=42,grouped=True,sample_limit=None,scale_default=None,progress=None,experiment_mode="standard",shared_ids=None,shared_split_id=None,direct_folder=None):
    from .experiment_policy import allowed_features,eligible_for_prediction
    from services.transform_export_service import VARIANTS,recipe_config
    direct=(source or {}).get('representation')=='direct_csv'
    if (source or {}).get('kind') in VARIANTS:
        if (source or {}).get('common_hash')!=frame_hash(df):raise ValueError('CSV biến đổi định dạng cũ cần đúng nguồn Clean 34 để tái tạo phép biến đổi an toàn.')
        config,scale_default=recipe_config(config,source['kind'])
    if experiment_mode not in ("standard","official","cleaning_raw","cleaning_clean","leakage_a","leakage_b"):raise ValueError("Chế độ không hợp lệ.")
    if experiment_mode=="leakage_a" and (not LEAK<=set(features) or shared_ids is None or not shared_split_id):raise ValueError("Leakage A cần cả hai cột và Shared Split.")
    if experiment_mode in ("official","leakage_b","cleaning_clean") and set(df)&LEAK:raise ValueError("Cần CSV Clean 34.")
    if experiment_mode!="standard" and (shared_ids is None or not shared_split_id):raise ValueError("Chế độ thực nghiệm này cần bộ chia chung (Shared Split).")
    if experiment_mode=="official" and not eligible_for_prediction({"features":features}):raise ValueError("Thuộc tính chưa phù hợp dự đoán lúc đặt phòng.")
    if not features or len(set(features))!=len(features) or not set(features)<=allowed_features(experiment_mode) or not set(features)<=set(df):raise ValueError('Danh sách X không hợp lệ hoặc có nhãn, dữ liệu rò rỉ/định danh.')
    progress=progress or (lambda pct,msg:None);progress(5,'Chia dữ liệu');
    if shared_ids is None:split=partition(df,test_ratio,validation_ratio,seed,grouped,sample_limit)
    else:
        from .split_manager import validate_split
        split=validate_split(df,shared_ids)
        if grouped and (split['group_overlap'] or split['group_overlap_fit_validation']):raise ValueError('Nhóm nghiệp vụ giao nhau sau làm sạch; cần điều chỉnh phân chia hoặc phương pháp làm sạch.')
    y=split['y'];X=df[features]
    if algorithm=='KNN' and params.get('n_neighbors',5)>len(split['fit']):raise ValueError('K lớn hơn số mẫu fit.')
    ids={k:df.index.to_numpy()[split[k]].astype('int64') for k in ['train','test','fit','validation']}
    details=None
    if direct:
        from .direct_csv import load_direct
        from config.settings import ROOT
        from services.single_csv_service import split_args
        if (test_ratio,validation_ratio,seed,grouped,sample_limit)!=split_args(source['split_settings']):raise ValueError('Cấu hình bộ chia không khớp CSV đã xuất.')
        if shared_split_id!=(source or {}).get('export_split_id'):raise ValueError('Bộ chia không khớp CSV; tạo phiên bản phù hợp ở Menu 02.')
        progress(10,'Đọc trực tiếp các cột CSV đã chọn')
        X,pipeline,effective,details=load_direct(direct_folder or ROOT/'data'/'processed'/source['folder'],df,features,algorithm,params,source,ids,seed,config or {},actions)
        final_model=pipeline.named_steps['model'];check=clone(final_model)
    else:
        pipeline,effective=build_pipeline(features,algorithm,params,config,actions,seed,scale_default);check=clone(pipeline);final_model=pipeline
    def xy(name):idx=split[name];return (X[idx] if direct else X.iloc[idx]),y.iloc[idx]
    def fit_predict(model,fit_name,eval_name):
        x0,y0=xy(fit_name);x1,y1=xy(eval_name);t=time.perf_counter();model.fit(x0,y0);ft=time.perf_counter()-t;t=time.perf_counter();pred=model.predict(x1);return evaluate(y1,pred),ft,time.perf_counter()-t,pred
    def continuous(model,x):
        # Store scores only; do not alter labels, fit or measured predict timings.
        if hasattr(model,'predict_proba'):return model.predict_proba(x)[:,1]
        if hasattr(model,'decision_function'):return model.decision_function(x)
        return np.full(len(x),np.nan)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always');progress(15,'Fit mô hình trên phần Fit trong Training');validation,vt,vp,vpred=fit_predict(check,'fit','validation');vscores=continuous(check,xy('validation')[0]);del check
        progress(50,'Fit mô hình cuối trên toàn bộ Training');train,ft,tp,trpred=fit_predict(final_model,'train','train');progress(80,'Đánh giá trên Testing độc lập');xt,yt=xy('test');t=time.perf_counter();pred=final_model.predict(xt);test_time=time.perf_counter()-t;test=evaluate(yt,pred);tscores=continuous(final_model,xt);trscores=continuous(final_model,xy('train')[0])
    progress(95,'Chuẩn bị kết quả và cấu hình');ids={k:df.index.to_numpy()[split[k]].astype('int64') for k in ['train','test','fit','validation']}; digest=frame_hash(df)
    predictions=pd.concat([pd.DataFrame({'row_id':ids[k]+1,'partition':k,'y_true':y.iloc[split[k]].to_numpy(),'y_pred':p,'y_score':scores}) for k,p,scores in [('validation',vpred,vscores),('train',trpred,trscores),('test',pred,tscores)]],ignore_index=True)
    metrics={'Validation':validation,'Training':train,'Testing':test}
    meta={'schema_version':1,'algorithm':algorithm,'parameters':params,'features':features,'target':TARGET,'positive_label':1,'source':source or {},'dataset_hash':digest,'split_hashes':{k:id_hash(v) for k,v in ids.items()},'split':{'test_ratio':test_ratio,'validation_ratio_of_train':validation_ratio,'seed':seed,'grouped':grouped,'sample_limit':sample_limit,'group_columns':split['group_columns'],'group_overlap_train_test':split['group_overlap'],'counts':{k:len(v) for k,v in ids.items()}},'preprocessing':effective,'fixed_actions':[a for a in actions if a.get('column') in features and a['kind'] in ['fill','map']],'timing_seconds':{'validation_fit':vt,'validation_predict':vp,'final_fit':ft,'train_predict':tp,'test_predict':test_time},'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__},'warnings':list(dict.fromkeys(str(w.message) for w in captured))}
    meta.update(experiment_mode=experiment_mode,shared_split_id=shared_split_id,leakage_features=sorted(set(features)&LEAK),deployment_eligible=eligible_for_prediction({'features':features,'experiment_mode':experiment_mode}));meta['split']['group_overlap_fit_validation']=split.get('group_overlap_fit_validation');
    if details is not None:meta['direct_training']=details
    else:meta['input_columns']=len(pipeline.named_steps['preprocess'].get_feature_names_out())
    progress(100,'Hoàn thành');return {'pipeline':pipeline,'metadata':meta,'metrics':metrics,'predictions':predictions,'ids':ids,'test_examples':df[features].iloc[split['test'][:10]].copy()}
