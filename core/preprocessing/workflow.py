"""Nine-step transactional cleaning workflow. Learned transformations are applied by the export service, not by this workflow."""
from copy import deepcopy
from datetime import datetime, timezone
import pandas as pd
import numpy as np
from core.preprocessing import engine as e
from core.data.data_dictionary import FIELDS, PRIVATE, LEAK

STEPS=('Kiểm tra chất lượng','Missing','Duplicate','Outlier','Data Leakage','Kiểm tra lại','Mã hóa','Chuẩn hóa','Lưu CSV')

def start(raw):
    if list(raw.columns)==[] or set(raw.columns)!=set(FIELDS) or len(raw.columns)!=36:
        raise ValueError('Quy trình làm sạch yêu cầu CSV gốc có đúng 36 cột theo cấu trúc dữ liệu.')
    if raw.empty or not raw.index.is_unique:
        raise ValueError('CSV rỗng hoặc STT không duy nhất.')
    return {'raw':raw,'df':raw,'config':{'missing':{},'outliers':{},'features':None},'actions':[], 'log':[], 'step':0,'revision':0,'history':[], 'leak_selection':sorted(LEAK),'saved':None,'audit':None}

def counts(df):
    return [len(df),len(df.columns),int(df.isna().sum().sum())]

def _log(old,new,step,detail):
    a,b=counts(old),counts(new)
    return dict(zip(['Bước','Thao tác','Dòng trước','Dòng sau','Cột trước','Cột sau','Ô thiếu trước','Ô thiếu sau','Thời gian'],[step,detail,a[0],b[0],a[1],b[1],a[2],b[2],datetime.now(timezone.utc).isoformat(timespec='seconds')]))

def plan_missing(df,choices):
    """choices maps each missing column to {method, value?}. Returns explicit actions/config."""
    actual=set(df.columns[df.isna().any()]);
    if set(choices)!=actual:raise ValueError('Chọn phương pháp cho tất cả cột thiếu hiện tại.')
    plan=[]
    # Fixed fills and per-column row removals run in original column order.
    # Row removal masks use original data, each removal logged only once when applied.
    for c in df:
        if c not in choices:continue
        item=choices[c]; m=item['method']; action=None; setting=None
        if c in PRIVATE|{e.TARGET} and m not in ('Giữ nguyên','Xóa dòng thiếu'):raise ValueError('Không điền định danh hoặc nhãn.')
        if m=='Xóa dòng thiếu':action={'kind':'drop_rows','indices':df.index[df[c].isna()].tolist()}
        elif m in ('Mean','Median','Mode'):
            if m!='Mode' and c not in e.NUMERIC:raise ValueError('Mean/Median chỉ dùng với thuộc tính định lượng.')
            if df[c].notna().sum()==0:raise ValueError(f'{c}: không có giá trị để học phương pháp {m}.')
            setting={'method':m}
        elif m=='Giữ nguyên':pass
        else:
            tokens={'country':('Unknown','Unknown'),'agent':('No Agent','No_Agent'),'company':('No Company','No_Company')}
            if m=='Giá trị cố định':
                v=item.get('value')
                if v is None or str(v).strip()=='' or pd.isna(v):raise ValueError('Nhập giá trị cố định không rỗng.')
                if c in e.NUMERIC:
                    v=float(v)
                    if not np.isfinite(v) or (c!='adr' and (v<0 or v%1)):raise ValueError(f'{c}: giá trị cố định sai miền số.')
            elif c in tokens and m==tokens[c][0]:v=tokens[c][1]
            else:raise ValueError('Phương pháp Missing không hợp lệ.')
            action={'kind':'fill','column':c,'value':v}
        plan.append((action,('missing',c,setting),f'{c}: {m}'))
    return plan

def duplicate_scopes(df):
    return {'Toàn bộ cột':list(df),'Nghiệp vụ (bỏ định danh)':[c for c in df if c not in PRIVATE],'Đầu vào (bỏ định danh, nhãn, trạng thái cuối)':[c for c in df if c not in e.BLOCKED]}

def plan_duplicate(df,cols,method,ids=(),confirmed=False):
    if not cols or not set(cols)<=set(df):raise ValueError('Chọn khóa kiểm tra trùng hợp lệ.')
    if method=='Giữ tất cả':return [(None,None,'Giữ tất cả; không giả định trùng giao dịch.')]
    if not confirmed:raise ValueError('Cần xác nhận bản ghi thực sự cần loại.')
    mask=df.duplicated(subset=cols,keep=False)
    if method=='Chọn dòng thủ công':
        remove=list(dict.fromkeys(ids))
        if not remove or not set(remove)<=set(df.index[mask]):raise ValueError('STT cần loại phải thuộc nhóm nghi trùng.')
    elif method in ('Giữ bản đầu','Giữ bản cuối','Loại toàn bộ nhóm'):
        keep={'Giữ bản đầu':'first','Giữ bản cuối':'last','Loại toàn bộ nhóm':False}[method];remove=df.index[df.duplicated(subset=cols,keep=keep)].tolist()
    else:raise ValueError('Phương pháp Duplicate không hợp lệ.')
    return [({'kind':'drop_rows','indices':remove},None,method+'; khóa: '+', '.join(cols))]

def rule_masks(df):
    r=e.business_masks(df); _,bad=e.quality_report(df)
    r.update({f'Sai miền/kiểu: {c}':m for c,m in bad.items() if m.any()})
    return r

def plan_outlier(df,rules,methods,confirmed=False,manual_ids=()):
    masks=rule_masks(df);plan=[]
    if rules or manual_ids:
        if not confirmed:raise ValueError('Cần xác nhận lỗi nghiệp vụ trước khi loại.')
        if not set(rules)<=set(masks):raise ValueError('Quy tắc không hợp lệ.')
        # Separate actions retain exact per-rule attribution; overlapping rows counted once.
        for rule in rules:plan.append(({'kind':'drop_rows','indices':df.index[masks[rule]].tolist()},None,rule))
        if manual_ids:
            if not set(manual_ids)<=set(df.index):raise ValueError('STT ngoài dữ liệu.')
            plan.append(({'kind':'drop_rows','indices':list(dict.fromkeys(manual_ids))},None,'Ngoại lai đã xác minh thủ công'))
    for c,method in methods.items():
        if c not in e.numeric_columns(df):raise ValueError('Thuộc tính ngoại lai không hợp lệ.')
        m=method['method']
        if m not in ('Giữ nguyên','Capping','Median','Log1p'):raise ValueError('Phương pháp ngoại lai không hợp lệ.')
        if m=='Log1p' and pd.to_numeric(df[c],errors='coerce').lt(0).any():
            remaining=df.drop(index=set().union(*(set(a['indices']) for a,_,_ in plan if a and a['kind']=='drop_rows')),errors='ignore')
            if pd.to_numeric(remaining[c],errors='coerce').lt(0).any():raise ValueError(f'{c}: Log1p yêu cầu không âm.')
        plan.append((None,('outliers',c,None if m=='Giữ nguyên' else deepcopy(method)),f'{c}: {m} (cấu hình nếu cần học)'))
    return plan or [(None,None,'Giữ ngoại lai hợp lệ')]

def preview(state,plan):
    df=state['df'];cfg=deepcopy(state['config']);acts=[];logs=[]
    for action,setting,detail in plan:
        old=df
        if action:
            # Drop only currently existing ids; no zero-row actions recorded.
            if action['kind']=='drop_rows':
                action={**action,'indices':df.index[df.index.isin(action['indices'])].tolist()}
                if not action['indices']:action=None
            if action:df=e.apply_action(df,action);acts.append(action)
        if setting:
            group,c,val=setting
            if val is None:cfg[group].pop(c,None)
            else:cfg[group][c]=val
        logs.append(_log(old,df,STEPS[state['step']],detail))
    return df,cfg,acts,logs

def advance(state,plan=(),leak_selection=None):
    if state['step']>=len(STEPS)-1:raise ValueError('Đã đến bước lưu.')
    plan=tuple(plan)
    if state['step'] in (6,7) and any(action is not None or setting is not None for action,setting,_ in plan):
        raise ValueError('Bước xem trước không được sửa dữ liệu hoặc cấu hình. Mã hóa và chuẩn hóa được thực hiện khi chuẩn bị CSV kết quả.')
    if leak_selection is not None and (state['step']!=4 or not set(leak_selection)<=LEAK):raise ValueError('Lựa chọn rò rỉ không hợp lệ.')
    df,cfg,acts,logs=preview(state,plan or [(None,None,'Đã kiểm tra; không thay đổi dữ liệu')])
    state['history'].append((state['step'],state['df'],deepcopy(state['config']),len(state['actions']),len(state['log']),list(state['leak_selection'])))
    state.update(df=df,config=cfg,step=state['step']+1,revision=state['revision']+1,saved=None,audit=None)
    state['actions'].extend(acts);state['log'].extend(logs)
    if leak_selection is not None:state['leak_selection']=sorted(leak_selection)
    return state

def back(state):
    if not state['history']:return
    step,df,cfg,na,nl,leak=state['history'].pop()
    state.update(step=step,df=df,config=cfg,actions=state['actions'][:na],log=state['log'][:nl],leak_selection=leak,revision=state['revision']+1,saved=None,audit=None)

def auto_skip(state):
    while True:
        df=state['df'];step=state['step']
        if step==1 and not df.isna().any().any():advance(state,[(None,None,'Không có ô thiếu — tự bỏ qua')])
        elif step==2 and not any(df.duplicated(subset=c).any() for c in duplicate_scopes(df).values()):advance(state,[(None,None,'Không phát hiện trùng — tự bỏ qua')])
        elif step==3 and not any(m.any() for m in rule_masks(df).values()) and not e.outlier_report(df,'IQR',1.5)['Số ngoại lai'].gt(0).any():advance(state,[(None,None,'Không phát hiện bất thường — tự bỏ qua')])
        else:break
    return state
