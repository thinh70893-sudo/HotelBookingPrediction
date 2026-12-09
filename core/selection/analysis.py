"""Post-selection diagnostics. Never tune or refit the candidate on Testing."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from core.training.engine import evaluate, frame_hash, TARGET
from core.data.data_dictionary import describe_field, REVIEW


def exact_frame(run, candidates):
    m=run['metadata']
    for df in candidates:
        if df is None: continue
        try:
            if not df.index.is_unique or frame_hash(df)!=m['dataset_hash']: continue
            for part in ('train','validation','test'):
                p=run['predictions'].query('partition == @part').set_index('row_id').y_true
                y=pd.to_numeric(df.loc[p.index.to_numpy()-1,TARGET],errors='raise')
                if not np.array_equal(y.to_numpy(),p.to_numpy()): raise ValueError('Nhãn nguồn không khớp')
            return df
        except (ValueError,KeyError,TypeError): continue
    return None


def baseline(run):
    """Use the saved true training labels; no original feature matrix is required."""
    p=run['predictions']; train=p[p.partition=='train'].set_index('row_id').y_true
    out={}
    for part,label in [('validation','Validation'),('train','Training'),('test','Testing')]:
        fit=train.loc[run['ids']['fit']+1] if part=='validation' else train
        y=p[p.partition==part].y_true.to_numpy(); model=DummyClassifier(strategy='most_frequent')
        model.fit(np.zeros((len(fit),1)),fit.to_numpy()); pred=model.predict(np.zeros((len(y),1)))
        out[label]={**evaluate(y,pred),'fit_n':len(fit),'predicted_class':int(pred[0])}
    return out


def transformed_importance(run,pipeline,df,sample_limit=1000,repeats=3,seed=42,grouped=True):
    """Measure F1 drop on the fitted estimator's actual transformed columns.
    Jointly permute a whole one-hot group to keep valid category combinations.
    A separate per-column diagnostic is descriptive and may break one-hot constraints.
    """
    from scipy import sparse
    from sklearn.metrics import f1_score
    if df is None or exact_frame(run,[df]) is None:raise ValueError('Cần đúng Dataset Hash và nhãn đã lưu.')
    if not 10<=sample_limit<=5000 or not 2<=repeats<=10:raise ValueError('Giới hạn mẫu 10–5000, số lặp 2–10.')
    ids=np.sort(run['ids']['test']);chosen=np.random.default_rng(seed).choice(ids,size=min(len(ids),sample_limit),replace=False)
    features=run['metadata']['features'];x=df.loc[chosen,features];y=df.loc[chosen,TARGET].astype(int)
    if y.nunique()!=2:raise ValueError('Mẫu chưa đủ hai lớp; tăng số mẫu.')
    pre=pipeline.named_steps['preprocess'];model=pipeline.named_steps['model'];z=pre.transform(x);is_sparse=sparse.issparse(z);dense=z.toarray() if is_sparse else np.asarray(z);names=list(pre.get_feature_names_out());mapping=run['metadata'].get('direct_training',{}).get('feature_column_map',{})
    if len(names)!=dense.shape[1]:raise ValueError('Số cột biến đổi không khớp mô hình.')
    groups=[];offset=0
    for i,c in enumerate(features):
        cols=mapping.get(c) or list(pre.named_transformers_[f'f{i}'].get_feature_names_out([c]));n=len(cols)
        if grouped:groups.append((c,c,list(range(offset,offset+n))))
        else:groups.extend((str(col),c,[offset+j]) for j,col in enumerate(cols))
        offset+=n
    if offset!=dense.shape[1]:raise ValueError('Ánh xạ thuộc tính không khớp số cột.')
    def score(a):return f1_score(y,model.predict(sparse.csr_matrix(a) if is_sparse else a),zero_division=0)
    original=score(dense);rng=np.random.default_rng(seed);orders=[rng.permutation(len(dense)) for _ in range(repeats)];rows=[]
    for name,origin,idx in groups:
        v=dense.copy();drops=[]
        for order in orders:
            v[:,idx]=dense[order][:,idx];drops.append(original-score(v))
        rows.append({'Thuộc tính':name,'Thuộc tính gốc':origin,'Mức giảm F1 trung bình':float(np.mean(drops)),'Độ lệch chuẩn':float(np.std(drops))})
    table=pd.DataFrame(rows).sort_values('Mức giảm F1 trung bình',ascending=False,kind='stable').reset_index(drop=True)
    if grouped:table=table.drop(columns='Thuộc tính gốc')
    return table,{'partition':'Testing','sample_n':len(x),'repeats':repeats,'seed':seed,'scoring':'f1 (positive=1)','original_f1':float(original),'importance_basis':'transformed_group' if grouped else 'transformed_column'}


def importance(run, pipeline, df, sample_limit=1000, repeats=3, seed=42):
    if run['metadata'].get('direct_training'):return transformed_importance(run,pipeline,df,sample_limit,repeats,seed,grouped=True)
    if df is None or exact_frame(run,[df]) is None: raise ValueError('Cần đúng Dataset Hash và nhãn đã lưu.')
    if not 10<=sample_limit<=5000 or not 2<=repeats<=10: raise ValueError('Giới hạn mẫu 10–5000, số lặp 2–10.')
    ids=np.sort(run['ids']['test']); chosen=np.random.default_rng(seed).choice(ids,size=min(len(ids),sample_limit),replace=False)
    x=df.loc[chosen,run['metadata']['features']]; y=df.loc[chosen,TARGET].astype(int)
    if y.nunique()!=2: raise ValueError('Mẫu chưa đủ hai lớp; tăng số mẫu.')
    result=permutation_importance(pipeline,x,y,scoring='f1',n_repeats=repeats,random_state=seed,n_jobs=1)
    table=pd.DataFrame({'Thuộc tính':x.columns,'Mức giảm F1 trung bình':result.importances_mean,'Độ lệch chuẩn':result.importances_std}).sort_values('Mức giảm F1 trung bình',ascending=False).reset_index(drop=True)
    return table,{'partition':'Testing','sample_n':len(x),'repeats':repeats,'seed':seed,'scoring':'f1 (positive=1)','original_f1':evaluate(y,pipeline.predict(x))['F1-score']}


def business(run, cost_fp=0, cost_fn=0):
    if not all(np.isfinite(v) and v>=0 for v in (cost_fp,cost_fn)):raise ValueError('Chi phí phải hữu hạn và không âm.')
    r=run['metrics']['Testing']; (tn,fp),(fn,tp)=r['Confusion Matrix']
    return {'partition':'Testing','TN':tn,'FP':fp,'FN':fn,'TP':tp,'n':r['n'],'cost_fp':cost_fp,'cost_fn':cost_fn,'estimated_cost':fp*cost_fp+fn*cost_fn,'hypothetical':True}

def optimize_threshold(run, cost_fp=1.0, cost_fn=5.0, objective='cost'):
    """Find the optimal decision threshold on Validation; evaluate on Testing only."""
    if not all(np.isfinite(v) and v >= 0 for v in (cost_fp, cost_fn)):
        raise ValueError('Chi phí FP và FN phải hữu hạn và không âm.')
    if objective not in ('cost', 'f1'):
        raise ValueError("Mục tiêu phải là 'cost' hoặc 'f1'.")
    if objective == 'cost' and cost_fp == 0 and cost_fn == 0:
        raise ValueError('Cần nhập ít nhất một chi phí > 0 để tối ưu theo chi phí.')

    preds = run['predictions']
    if 'y_score' not in preds:
        raise ValueError('Lần chạy này chưa lưu cột điểm liên tục (y_score).')

    val_df = preds[preds['partition'] == 'validation']
    test_df = preds[preds['partition'] == 'test']
    if val_df.empty or test_df.empty:
        raise ValueError('Thiếu dữ liệu Validation hoặc Testing.')

    yv = val_df['y_true'].to_numpy(dtype=int)
    sv = pd.to_numeric(val_df['y_score'], errors='coerce').to_numpy(dtype=float)
    yt = test_df['y_true'].to_numpy(dtype=int)
    st_scores = pd.to_numeric(test_df['y_score'], errors='coerce').to_numpy(dtype=float)
    pt_default = test_df['y_pred'].to_numpy(dtype=int)

    if not (np.isfinite(sv).all() and np.isfinite(st_scores).all()):
        raise ValueError('Điểm dự đoán y_score chứa giá trị NaN/Inf, không thể tối ưu ngưỡng.')
    if len(np.unique(yv)) < 2 or len(np.unique(yt)) < 2:
        raise ValueError('Tập Validation/Testing cần đủ 2 lớp.')

    is_decision = (run['metadata'].get('algorithm') == 'SVM') or (sv.min() < 0) or (sv.max() > 1)
    if is_decision:
        default_t = 0.0
        grid = np.unique(np.concatenate(([0.0], np.quantile(sv, np.linspace(0.02, 0.98, 97)))))
        score_type = 'decision_score'
    else:
        default_t = 0.5
        grid = np.round(np.linspace(0.05, 0.95, 91), 4)
        score_type = 'probability'

    def _stats(y_true, y_pred):
        m = evaluate(y_true, y_pred)
        (tn, fp), (fn, tp) = m['Confusion Matrix']
        cost = float(fp * cost_fp + fn * cost_fn)
        return {**m, 'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp), 'Cost': cost}

    curve_rows = []
    for t in grid:
        pv = (sv >= t).astype(int)
        s = _stats(yv, pv)
        curve_rows.append({
            'Ngưỡng': float(t),
            'Validation Cost': s['Cost'],
            'Validation F1': s['F1-score'],
            'Validation Precision': s['Precision'],
            'Validation Recall': s['Recall'],
            'FP': s['FP'],
            'FN': s['FN'],
        })
    curve = pd.DataFrame(curve_rows)

    if objective == 'cost':
        best_idx = curve.assign(_d=(curve['Ngưỡng'] - default_t).abs()).sort_values(
            ['Validation Cost', 'Validation F1', '_d'], ascending=[True, False, True]
        ).index[0]
    else:
        best_idx = curve.assign(_d=(curve['Ngưỡng'] - default_t).abs()).sort_values(
            ['Validation F1', 'Validation Cost', '_d'], ascending=[False, True, True]
        ).index[0]

    best_t = float(curve.loc[best_idx, 'Ngưỡng'])

    test_default = _stats(yt, pt_default)
    test_opt = _stats(yt, (st_scores >= best_t).astype(int))
    val_default = _stats(yv, val_df['y_pred'].to_numpy(dtype=int))
    val_opt = _stats(yv, (sv >= best_t).astype(int))

    saved_cost = test_default['Cost'] - test_opt['Cost']
    saved_pct = (saved_cost / test_default['Cost'] * 100.0) if test_default['Cost'] > 0 else 0.0

    return {
        'score_type': score_type,
        'objective': objective,
        'cost_fp': float(cost_fp),
        'cost_fn': float(cost_fn),
        'default_threshold': default_t,
        'best_threshold': best_t,
        'curve': curve,
        'validation': {'default': val_default, 'optimized': val_opt},
        'testing': {'default': test_default, 'optimized': test_opt},
        'testing_cost_saved': float(saved_cost),
        'testing_cost_saved_pct': float(saved_pct),
    }

def input_schema(run,pipeline):
    m=run['metadata']; features=m['features']; rows=[]
    for name,transformer,cols in pipeline.named_steps['preprocess'].transformers_:
        if name=='remainder':continue
        if len(cols)!=1 or cols[0] not in features:raise ValueError('Cấu trúc tiền xử lý không đúng danh sách đầu vào.')
        c=cols[0]; steps=transformer.named_steps; description,kind,detail=describe_field(c); enc=steps.get('encode'); cats=None
        if enc is not None:
            if hasattr(enc,'categories_'):cats=[str(v) for v in enc.categories_[0]]
            elif hasattr(enc,'mapping_'):cats=[str(v) for v in enc.mapping_]
        rows.append({'column':c,'label':description,'type':'category' if enc is not None else 'numeric','description':detail,'categories_after_normalization':cats,'allow_missing_for_pipeline':True,'requires_time_review':c in REVIEW,'imputer_strategy':steps['impute'].strategy,'fixed_actions': [a for a in m.get('fixed_actions',[]) if a.get('column')==c]})
    if [r['column'] for r in rows]!=features:raise ValueError('Thứ tự thuộc tính không khớp Pipeline.')
    return {'target':TARGET,'positive_label':1,'features':rows,'supports_predict_proba':hasattr(pipeline,'predict_proba'),'supports_decision_function':hasattr(pipeline,'decision_function')}
