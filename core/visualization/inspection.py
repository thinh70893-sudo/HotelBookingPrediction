"""Read-only model inspection. Every numerical result comes from the fitted pipeline."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.tree import export_graphviz, plot_tree
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.decomposition import PCA


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def fitted(run):
    pipe=run['pipeline']; pre=pipe.named_steps['preprocess']; model=pipe.named_steps['model']
    names=pre.get_feature_names_out().tolist()
    if len(names)!=model.n_features_in_: raise ValueError('Tên cột sau biến đổi không khớp với mô hình.')
    return pipe,pre,model,names


def linear_table(model,names,z=None):
    w=dense(model.coef_)[0]; f=pd.DataFrame({'Thuộc tính':names,'Hệ số':w})
    if z is not None:
        f['Giá trị biến đổi']=dense(z)[0]; f['Đóng góp']=w*f['Giá trị biến đổi']
    return f


def tree_path(tree,z,names):
    z=np.asarray(dense(z),dtype=np.float32); t=tree.tree_; path=tree.decision_path(z).indices
    rows=[]
    for n in path:
        j=t.feature[n]; leaf=j<0; v=None if leaf else float(z[0,j]); threshold=None if leaf else float(t.threshold[n]);
        rows.append({'Nút':int(n),'Thuộc tính':'Lá' if leaf else names[j],'Giá trị':v,'Ngưỡng':threshold,'Nhánh':'Kết thúc' if leaf else ('Trái (≤)' if v<=threshold else 'Phải (>)'),'Impurity':float(t.impurity[n]),'Số mẫu':int(t.n_node_samples[n]),'Trọng số mẫu':float(t.weighted_n_node_samples[n])})
    return pd.DataFrame(rows)


def forest_probabilities(model,z):
    # Forest internal trees predict encoded class indices; columns match forest.classes_.
    j=list(model.classes_).index(1); p=np.array([tree.predict_proba(z)[0,j] for tree in model.estimators_]); return pd.DataFrame({'Cây':np.arange(1,len(p)+1),'P(hủy)':p,'P(không hủy)':1-p})


def neighbors(run,z):
    _,_,model,_=fitted(run); dist,idx=model.kneighbors(z); ids=np.asarray(run['ids']['train'])[idx[0]]+1
    p=run['predictions']; label=p.loc[p.partition.eq('train')].set_index('row_id')['y_true'].loc[ids].to_numpy()
    d=dist[0]; weights=np.ones_like(d)
    if model.weights=='distance':
        weights=(d==0).astype(float) if np.any(d==0) else 1/d
    elif model.weights!='uniform':raise ValueError('Kiểu trọng số KNN chưa hỗ trợ trực quan hóa.')
    return pd.DataFrame({'Hạng':np.arange(1,len(d)+1),'STT gốc':ids,'Khoảng cách':d,'Nhãn':label,'Trọng số':weights,'Tỷ phần':weights/weights.sum()})


def neighbor_projection(run,z):
    # Only project the selected actual neighbors and query. Never recompute neighbors in 2D.
    _,_,m,_=fitted(run); _,idx=m.kneighbors(z); a=dense(m._fit_X[idx[0]]); allx=np.vstack([dense(z),a]); n=min(2,*allx.shape)
    if n<1:raise ValueError('Không đủ chiều để chiếu.')
    projected=PCA(n_components=n).fit_transform(allx)
    return np.column_stack([projected[:,0],projected[:,1] if n==2 else np.zeros(len(projected))])


def tree_dot(tree,names,depth):
    return export_graphviz(tree,out_file=None,feature_names=names,class_names=['Không hủy','Hủy'],filled=True,rounded=True,impurity=True,node_ids=True,max_depth=depth,precision=4,special_characters=False)


def tree_figure(tree,names,depth):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(min(28, max(12,2**depth*2.5)),max(5,depth*2.2)),layout='tight')
    FigureCanvasAgg(fig)
    plot_tree(tree,feature_names=names,class_names=['Không hủy','Hủy'],filled=True,rounded=True,max_depth=depth,node_ids=True,precision=4,ax=fig.subplots(),fontsize=9)
    return fig


def score_curves(pred):
    y=pred.y_true.to_numpy(); score=pred.score.to_numpy(dtype=float)
    if len(np.unique(y))!=2 or not np.isfinite(score).all():raise ValueError('Cần đủ hai lớp và score hợp lệ.')
    fpr,tpr,_=roc_curve(y,score); precision,recall,_=precision_recall_curve(y,score)
    return {'roc':pd.DataFrame({'FPR':fpr,'TPR':tpr}),'pr':pd.DataFrame({'Recall':recall,'Precision':precision}),'auc':roc_auc_score(y,score),'ap':average_precision_score(y,score)}


def decision_slice(model,z,i,j,span_i,span_j,resolution=25):
    """Conditional 2-D slice of fitted model, all other transformed coordinates fixed."""
    if i==j or min(span_i,span_j)<=0 or not 5<=resolution<=35:raise ValueError('Cấu hình lát cắt không hợp lệ.')
    base=dense(z)[0];a=np.linspace(base[i]-span_i,base[i]+span_i,resolution);b=np.linspace(base[j]-span_j,base[j]+span_j,resolution);xx,yy=np.meshgrid(a,b);grid=np.tile(base,(xx.size,1));grid[:,i]=xx.ravel();grid[:,j]=yy.ravel();grid=sparse.csr_matrix(grid) if sparse.issparse(z) else grid
    return a,b,np.asarray(model.decision_function(grid)).reshape(xx.shape)
