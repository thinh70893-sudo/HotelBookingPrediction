"""Numerical evidence for the selected new booking; no model fitting."""
from core.visualization.inspection import fitted,linear_table,neighbors,forest_probabilities,tree_path

def explanation(run,x):
    pipe,pre,m,names=fitted(run);z=pre.transform(x);alg=run['metadata']['algorithm'];out={'row_id':int(x.index[0])+1,'algorithm':alg,'prediction':int(pipe.predict(x)[0])}
    if hasattr(pipe,'predict_proba'):out['probability_cancel']=float(pipe.predict_proba(x)[0,1])
    if hasattr(pipe,'decision_function'):out['decision_score']=float(pipe.decision_function(x)[0])
    if alg in ('Logistic Regression','SVM') and hasattr(m,'coef_'):
        out['intercept']=float(m.intercept_[0]);out['contributions']=linear_table(m,names,z).to_dict('records')
    elif alg=='KNN':out['neighbors']=neighbors(run,z).to_dict('records')
    elif alg=='Decision Tree':out['path']=tree_path(m,z,names).astype(object).where(lambda f:f.notna(),None).to_dict('records')
    elif alg=='Random Forest':out['tree_probabilities']=forest_probabilities(m,z).to_dict('records')
    elif alg=='SVM' and hasattr(m,'n_support_'):out['support_counts']=m.n_support_.tolist()
    return out
