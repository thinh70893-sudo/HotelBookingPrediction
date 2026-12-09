"""Paired predictions on verified identical rows only."""
from itertools import combinations
import pandas as pd
import numpy as np

def paired_predictions(runs,status,part='test'):
    if status!='comparable':raise ValueError('Chưa xác minh cùng dữ liệu và phân chia; không ghép theo STT.')
    if part not in ('test','validation','train'):raise ValueError('Tập không hợp lệ.')
    result=None;names=[]
    for r in runs:
        rid=r['metadata']['run_id'];names.append(rid);p=r['predictions'];z=p.loc[p.partition==part,['row_id','y_true','y_pred']].set_index('row_id').sort_index()
        if result is None:result=z.rename(columns={'y_pred':rid})
        else:
            if not z.y_true.equals(result.y_true):raise ValueError('STT hoặc nhãn không khớp.')
            result[rid]=z.y_pred
    correct=result[names].eq(result.y_true,axis=0).sum(axis=1)
    result['Số mô hình đúng']=correct
    result['Nhóm']=np.select([correct==len(names),correct==0,correct==1],['Tất cả đúng','Tất cả sai','Chỉ một đúng'],default='Một số đúng')
    result['Bất đồng']=result[names].nunique(axis=1)>1
    return result.reset_index()

def pairwise(paired,ids):
    matrix=pd.DataFrame(0.,index=ids,columns=ids);rows=[]
    for a,b in combinations(ids,2):
        x=paired[a].eq(paired.y_true);y=paired[b].eq(paired.y_true);diff=int(paired[a].ne(paired[b]).sum());rate=diff/len(paired);matrix.loc[a,b]=matrix.loc[b,a]=rate
        rows.append({'Mô hình A':a,'Mô hình B':b,'Cả hai đúng':int((x&y).sum()),'Chỉ A đúng':int((x&~y).sum()),'Chỉ B đúng':int((~x&y).sum()),'Cả hai sai':int((~x&~y).sum()),'Bất đồng':diff,'Tỷ lệ bất đồng':rate})
    return pd.DataFrame(rows),matrix
