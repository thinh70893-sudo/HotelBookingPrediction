"""Plotly figures for comparison; values come exclusively from saved results."""
import numpy as np
import plotly.express as px
from core.comparison.metrics_comparison import METRICS

def labeled(frame,labels):
    f=frame.copy();f['Lần chạy']=f['Mã'].map(labels);return f

def score_chart(frame,labels,part,metric='Tất cả'):
    f=labeled(frame[frame['Tập']==part],labels);cols=METRICS if metric=='Tất cả' else [metric]
    f=f.melt(id_vars=['Mã','Lần chạy'],value_vars=cols,var_name='Chỉ số',value_name='Giá trị')
    fig=px.bar(f,x='Giá trị',y='Lần chạy',color='Chỉ số',orientation='h',barmode='group',range_x=[0,1],text_auto='.2%',hover_data=['Mã'],title='Đối chiếu chỉ số — '+part)
    fig.update_xaxes(tickformat='.0%');return fig

def matrix_chart(row,normalized=False,max_count=None,title='Confusion Matrix'):
    a=np.array([[row['TN'],row['FP']],[row['FN'],row['TP']]],dtype=int)
    z=np.divide(a,a.sum(axis=1,keepdims=True),out=np.zeros_like(a,dtype=float),where=a.sum(axis=1,keepdims=True)!=0) if normalized else a
    fig=px.imshow(z,x=['Không hủy (0)','Hủy (1)'],y=['Không hủy (0)','Hủy (1)'],text_auto='.1%' if normalized else True,zmin=0,zmax=1 if normalized else max_count,color_continuous_scale='Blues',labels={'x':'Dự đoán','y':'Thực tế','color':'Tỷ lệ' if normalized else 'Số mẫu'},title=title,aspect='auto')
    if normalized:fig.update_coloraxes(colorbar_tickformat='.0%')
    return fig

def generalization_chart(frame,labels,metric):
    fig=px.bar(labeled(frame,labels),x='Lần chạy',y=metric,color='Tập',barmode='group',range_y=[0,1],text_auto='.2%',hover_data=['Mã'],title=metric+' trên ba tập dữ liệu');fig.update_yaxes(tickformat='.0%');return fig

def gap_chart(frame,labels,metric):
    col=metric+' Train–Test';fig=px.bar(labeled(frame,labels),x=col,y='Lần chạy',orientation='h',text_auto='.2%',title='Chênh lệch Train – Test',hover_data=['Mã']);fig.update_xaxes(tickformat='.0%');return fig

def performance_chart(frame,labels,metric):
    return px.bar(labeled(frame,labels),x=metric,y='Lần chạy',orientation='h',text_auto='.4g',title=metric,hover_data=['Mã'])

def disagreement_chart(frame,labels):
    return px.imshow(frame.rename(index=labels,columns=labels),text_auto='.1%',zmin=0,zmax=1,color_continuous_scale='Purples',labels={'color':'Tỷ lệ bất đồng'},title='Ma trận tỷ lệ bất đồng dự đoán — Testing',aspect='auto')
