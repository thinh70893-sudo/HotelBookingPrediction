"""Real ROC and permutation-importance figures, independent of Streamlit."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from core.comparison.diagnostics import roc_points

PARTS={'Testing':'test','Validation':'validation','Training':'train'}
COLORS=['#2563EB','#D97706','#15803D','#DC2626','#7C3AED','#0891B2','#BE185D']


def roc_figure(entries, part):
    """entries: iterable of (display label, run). Never infer scores from predictions."""
    fig=go.Figure(); rows=[]; points=[]
    for i,(label,run) in enumerate(entries):
        value=roc_points(run,PARTS[part]);m=run['metadata'];rid=m.get('run_id',label)
        n=int(run['predictions'].partition.eq(PARTS[part]).sum())
        rows.append({'Mô hình':label,'Mã':rid,'Số mẫu':n,'ROC-AUC':None if value is None else value[1],
                     'Trạng thái':'Thiếu điểm liên tục hoặc thiếu hai lớp' if value is None else 'OK'})
        if value is None:continue
        xy,auc=value
        fig.add_scatter(x=xy.FPR,y=xy.TPR,mode='lines',name=f'{label} (AUC={auc:.3f})',line=dict(color=COLORS[i%len(COLORS)],width=2.6),hovertemplate='FPR: %{x:.4f}<br>TPR: %{y:.4f}<extra>%{fullData.name}</extra>')
        points.append(xy.assign(**{'Mô hình':label,'Mã':rid,'Tập':part,'ROC-AUC':auc}))
    if points:fig.add_scatter(x=[0,1],y=[0,1],mode='lines',name='Ngẫu nhiên (AUC=0.500)',line=dict(color='#64748B',dash='dash',width=1.6),hoverinfo='skip')
    fig.update_layout(template='plotly_white',title=f'ROC Curve — {part}',height=510,margin=dict(l=65,r=35,t=65,b=100),legend=dict(orientation='h',x=0,y=-.19),hovermode='closest',font=dict(size=13))
    fig.update_xaxes(title='False Positive Rate (FPR) — Tỷ lệ cảnh báo nhầm',range=[0,1],dtick=.2,showgrid=True,constrain='domain',zeroline=False)
    fig.update_yaxes(title='True Positive Rate (TPR) — Tỷ lệ phát hiện hủy',range=[0,1],dtick=.2,showgrid=True,scaleanchor='x',scaleratio=1,constrain='domain',zeroline=False)
    return fig,pd.DataFrame(rows),pd.concat(points,ignore_index=True) if points else pd.DataFrame()


def importance_figure(frame, label):
    f=frame.sort_values('Mức giảm F1 trung bình',ascending=False,kind='stable');v=f['Mức giảm F1 trung bình']
    fig=go.Figure(go.Bar(x=v,y=f['Thuộc tính'],orientation='h',marker_color=['#2563EB' if x>=0 else '#D97706' for x in v],error_x=dict(type='data',array=f['Độ lệch chuẩn'],visible=True,color='#64748B',thickness=1),text=[f'{x:.4f}' for x in v],textposition='outside',cliponaxis=False,customdata=np.asarray(f['Độ lệch chuẩn']),hovertemplate='%{y}<br>Δ F1: %{x:.6f}<br>Độ lệch chuẩn: %{customdata:.6f}<extra></extra>'))
    lo=min(0.,float((v-f['Độ lệch chuẩn']).min()));hi=max(0.,float((v+f['Độ lệch chuẩn']).max()));pad=max((hi-lo)*.17,.005)
    fig.update_layout(template='plotly_white',title=f'Permutation Importance — {label}',height=max(420,31*len(f)+130),margin=dict(l=35,r=65,t=65,b=65),showlegend=False,font=dict(size=13))
    fig.update_yaxes(title='Thuộc tính gốc',categoryorder='array',categoryarray=f['Thuộc tính'].tolist(),autorange='reversed',automargin=True)
    fig.update_xaxes(title='Mức giảm F1-score trung bình sau hoán vị',range=[lo-pad,hi+pad],zeroline=True,zerolinecolor='#64748B',automargin=True)
    return fig
