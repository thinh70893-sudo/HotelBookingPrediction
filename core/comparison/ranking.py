"""Validation-only ranking. Testing is never a tie breaker."""
from core.comparison.metrics_comparison import METRICS

def rank_models(metrics,status,criterion='F1-score'):
    if criterion not in METRICS:raise ValueError('Tiêu chí không hợp lệ.')
    if status!='comparable':raise ValueError('Không đủ điều kiện xếp hạng trực tiếp.')
    f=metrics[metrics['Tập']=='Validation'][['Mã','Tên','Thuật toán',*METRICS]].copy()
    f['Hạng']=f[criterion].round(12).rank(method='min',ascending=False).astype(int)
    f=f.sort_values(['Hạng','Mã']).reset_index(drop=True)
    winners=f.loc[f['Hạng']==1,'Mã'].tolist()
    return f,{'criterion':criterion,'partition':'Validation','recommended_run_ids':winners,'unique_winner':winners[0] if len(winners)==1 else None,'status':status}
