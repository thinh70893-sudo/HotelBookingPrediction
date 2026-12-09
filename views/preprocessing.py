"""Menu 02: guided semi-automatic workflow, explicit decisions and full export."""
import json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from core.preprocessing import engine as e, workflow as w
from core.data.data_statistics import mask_private
from core.data.data_dictionary import PRIVATE, LEAK, REVIEW, describe_field
from components.charts import show, COLORS
from services.dataset_service import pair_frames, summary as dataset_summary
from services.single_csv_service import SingleReview, safe_name
from components.preprocessing_stepper import render_stepper

def table(df,height=350):
    out=mask_private(df)
    # Arrow does not support mixed numeric/string objects; retain displayed values.
    for c in out.select_dtypes(include=['object']).columns:
        out[c]=out[c].astype('string')
    st.dataframe(out,hide_index=True,use_container_width=True,height=height)

def with_id(df):
    out=df.copy(deep=False);out.insert(0,'STT gốc',df.index+1);return out

def paginated(df,key,title='Bản ghi chi tiết',cols=None,export=True):
    key += '_' + hashlib.sha256(repr((tuple(df.columns),tuple(cols or []))).encode()).hexdigest()[:10]
    st.markdown('**'+title+'**')
    st.caption(f'{len(df):,} bản ghi; truy cập được tất cả các trang. STT gốc không đổi. Thông tin định danh được che.')
    available=[c for c in df if c not in PRIVATE]
    a,b=st.columns([1,2]); f=a.selectbox('Cột lọc',['(Không lọc)','STT gốc']+available,key=key+'_f'); q=b.text_input('Tìm kiếm giá trị',key=key+'_q')
    if f=='STT gốc' and q:
        try:df=df.loc[df.index==int(q.strip())-1]
        except ValueError:df=df.iloc[0:0]
    elif f!='(Không lọc)' and q:df=df[df[f].astype('string').fillna('(Thiếu)').str.contains(q,case=False,regex=False,na=False)]
    cols=st.multiselect('Cột hiển thị (bỏ chọn = tất cả)',df.columns.tolist(),default=[c for c in (cols or []) if c in df],key=key+'_cols') or df.columns.tolist()
    a,b,c=st.columns(3);size=a.selectbox('Dòng/trang',[50,100,500,1000],index=1,key=key+'_size');pages=max(1,(len(df)+size-1)//size)
    page=b.number_input('Trang',1,pages,1,key=f'{key}_page_{pages}_{size}_{f}_{q}');c.metric('Kết quả lọc',f'{len(df):,}')
    start=(int(page)-1)*size;part=with_id(df.iloc[start:start+size][cols]);table(part,420)
    st.caption(f'Trang {page}/{pages} · {start+1 if len(part) else 0}–{start+len(part)} / {len(df):,}')
    if export:
        with st.expander('Xuất toàn bộ dữ liệu đang lọc (CSV)'):
            prepare=st.button('Chuẩn bị tệp xuất',key=key+'_prepare')
            pack=st.session_state.get(key+'_download')
            if prepare or pack:
                clean=mask_private(with_id(df[cols])); digest=hashlib.sha256(pd.util.hash_pandas_object(clean,index=True).values.tobytes()).hexdigest()
                if prepare:
                    pack=(digest,clean.to_csv(index=False).encode('utf-8-sig'));st.session_state[key+'_download']=pack
                if pack and pack[0]==digest:st.download_button('Tải toàn bộ kết quả lọc',pack[1],file_name=key+'.csv',mime='text/csv',key=key+'_download_btn')
    return df.iloc[start:start+size]

def metrics(df):
    for c,(n,v) in zip(st.columns(4),[('Bản ghi',len(df)),('Thuộc tính',len(df.columns)),('Ô thiếu',int(df.isna().sum().sum())),('Trùng toàn dòng',int(df.duplicated().sum()))]):c.metric(n,f'{v:,}')

def saved_versions(k):
    from services.dataset_service import versions,csv_catalog,verify_export,archive_csv
    folders=versions();st.markdown('**Kho CSV đã lưu**')
    if not folders:st.info('Chưa có CSV sau tiền xử lý.');return
    st.caption('Xuất đầy đủ CSV. Khi xóa, CSV được chuyển vào thùng rác (.trash); dữ liệu gốc và nguồn phục vụ kiểm chứng mô hình được bảo toàn.')
    private=st.checkbox('Đồng ý tải CSV đầy đủ có định danh, chỉ sử dụng nội bộ',key=k+'_downloadack')
    for folder in reversed(folders):
        try:entries=csv_catalog(folder)
        except Exception as ex:st.warning(f'{folder.name}: {ex}');continue
        if not entries:continue
        st.markdown('**'+folder.name+'**')
        for entry in entries:
            kind=entry['kind'];filename=entry['filename'];ident=folder.name+'_'+kind;key=k+'_'+ident
            with st.container(border=True):
                info,a,b,c=st.columns([3.6,1.5,1.7,.8],vertical_alignment='center')
                info.markdown('**'+filename+'**');info.caption(f"{entry['rows']:,} dòng × {entry['columns']:,} cột · {kind}")
                if a.button('Xem toàn bộ CSV',key=key+'_view',use_container_width=True):st.session_state[k+'_action']=(ident,'view')
                if b.button('Lưu toàn bộ về máy',key=key+'_download',disabled=not private,use_container_width=True):st.session_state[k+'_action']=(ident,'download')
                if c.button('Xóa',key=key+'_delete',use_container_width=True):st.session_state[k+'_action']=(ident,'delete')
                if st.session_state.get(k+'_action')==(ident,'view'):
                    try:
                        _,path=verify_export(folder,kind)
                        left,right=st.columns(2)
                        size=left.selectbox('Dòng/trang',[50,100,500,1000],index=1,key=key+'_size');pages=max(1,(entry['rows']+size-1)//size)
                        page=right.number_input('Trang',1,pages,1,key=key+'_page_'+str(size));offset=(int(page)-1)*size
                        # Chunked CSV parser preserves quoted multiline records; never load the whole wide file.
                        with pd.read_csv(path,chunksize=size,low_memory=False) as reader:
                            from itertools import islice
                            part=next(islice(reader,int(page)-1,None),pd.DataFrame())
                        ids=pd.read_csv(folder/'row_ids.csv')['STT gốc'].iloc[offset:offset+len(part)].to_numpy()
                        part.insert(0,'STT gốc',ids);table(part,420);st.caption(f'Trang {page}/{pages} · {offset+1:,}–{offset+len(part):,} / {entry["rows"]:,} · che định danh khi xem')
                    except Exception as ex:st.error(str(ex))
                elif st.session_state.get(k+'_action')==(ident,'download') and private:
                    try:
                        _,path=verify_export(folder,kind)
                        with path.open('rb') as f:st.download_button('Tải CSV đầy đủ',f,file_name=filename,mime='text/csv',key=key+'_file')
                    except Exception as ex:st.error(str(ex))
                elif st.session_state.get(k+'_action')==(ident,'delete'):
                    st.warning('Xóa khỏi danh sách và chuyển file vào .trash; không xóa dữ liệu nguồn đang cần để tái hiện các mô hình đã lưu.')
                    x,y=st.columns(2)
                    if x.button('Xác nhận xóa',key=key+'_confirm_delete'):
                        try:archive_csv(folder,kind);st.session_state.pop(k+'_action',None);st.rerun()
                        except Exception as ex:st.error(str(ex))
                    if y.button('Hủy',key=key+'_cancel_delete'):st.session_state.pop(k+'_action',None);st.rerun()


def parse_ids(text):
    try:return list(dict.fromkeys(int(v.strip())-1 for v in text.split(',') if v.strip()))
    except ValueError:raise ValueError('STT gốc phải là số nguyên, cách nhau dấu phẩy.')

def continue_workflow(p,plan=(),leak=None):
    w.advance(p,plan,leak);w.auto_skip(p)
    if p['step']==5:
        with st.spinner('Đang kiểm tra lại toàn bộ dữ liệu…'):
            a,b=pair_frames(p['raw'],p['df']);audit={'raw':dataset_summary(p['raw']),'clean36':dataset_summary(a),'clean34':dataset_summary(b)}
            w.advance(p,[(None,None,'Kiểm tra lại cấu trúc, nhãn, STT và chất lượng')]);p['audit']=audit
    st.rerun()

def action_panel(p,k,make_plan,confirmed=True):
    a,b=st.columns(2)
    if a.button('Xem trước biến đổi',key=k+'_preview',disabled=not confirmed,use_container_width=True):
        plan=make_plan();df,_,_,logs=w.preview(p,plan);st.session_state[k+'_preview_data']=(repr(plan),w.counts(df),logs)
    pack=st.session_state.get(k+'_preview_data')
    if pack and confirmed:
        plan=make_plan()
        if pack[0]==repr(plan):
            old=w.counts(p['df']);table(pd.DataFrame({'Chỉ số':['Số dòng','Số cột','Ô thiếu'],'Trước':old,'Sau':pack[1]}),150);table(pd.DataFrame(pack[2]),200)
            with st.expander('Xem các dòng dự kiến loại'):
                ids=set().union(*(set(a['indices']) for a,_,_ in plan if a and a['kind']=='drop_rows'))
                if ids:paginated(p['df'].loc[p['df'].index.isin(ids)],k+'_preview_removed',export=False)
                else:st.caption('Không loại dòng.')
        else:st.caption('Lựa chọn đã thay đổi; xem trước lại nếu cần.')
    if b.button('Áp dụng tất cả và tiếp tục',key=k+'_apply',disabled=not confirmed,type='primary',use_container_width=True):
        continue_workflow(p,make_plan())

def scan(p,k):
    st.subheader('Bước 01 — Kiểm tra chất lượng');metrics(p['df']);st.info('Tự động quét đủ 36 cột. Chỉ dừng ở bước cần quyết định; không tự xóa dữ liệu.')
    if st.button('Bắt đầu tiền xử lý tự động',type='primary',key=k+'_start'):
        with st.spinner('Đang quét toàn bộ CSV…'):
            q,_=e.quality_report(p['df']);p['initial_quality']=q
            p['initial_business']={n:int(m.sum()) for n,m in e.business_masks(p['df']).items()}
            continue_workflow(p)

def missing_step(p,k):
    df=p['df'];r=e.missing_report(df);r=r[r['Số ô thiếu']>0];st.subheader('Bước 02 — Dữ liệu thiếu (Missing Values)');st.caption('Chọn phương pháp cho tất cả cột thiếu, sau đó áp dụng một lần. Trung bình, trung vị và mốt được tính từ tập Fit khi xuất CSV; Menu 04 tái sử dụng giá trị hợp lệ từ CSV đã lưu.')
    choices={};defaults={'company':'No Company','agent':'No Agent','country':'Unknown','children':'Mode'}
    for _,row in r.iterrows():
        c=row['Thuộc tính'];a,b=st.columns([2,3]);a.markdown(f'**{c}** — {describe_field(c)[0]}');a.caption(f"{int(row['Số ô thiếu']):,} ô · {row['Tỷ lệ (%)']:.3f}%")
        options=['Giữ nguyên','Xóa dòng thiếu']
        if c not in PRIVATE|{e.TARGET}:
            options+=['Giá trị cố định','Mode']
            if c in e.NUMERIC:options+=['Mean','Median']
            if c in defaults and defaults[c]!='Mode':options+=[defaults[c]]
        m=b.selectbox('Phương pháp '+c,options,index=options.index(defaults[c]) if defaults.get(c) in options else 0,key=k+'_m_'+c,label_visibility='collapsed');item={'method':m}
        if m=='Giá trị cố định':item['value']=b.number_input('Giá trị '+c,value=0.,key=k+'_v_'+c) if c in e.NUMERIC else b.text_input('Giá trị '+c,value='Unknown',key=k+'_v_'+c)
        choices[c]=item
    st.caption('Giữ nguyên = không điền ô thiếu vào bản CSV sạch; Pipeline vẫn dùng phương pháp mặc định khi cần. agent/company trống có thể là không áp dụng.')
    with st.expander('Phân tích Missing chi tiết'):
        table(r,200)
        if st.checkbox('Mở bảng và biểu đồ chi tiết',key=k+'_details') and len(r):
            show(px.bar(r,x='Thuộc tính',y='Số ô thiếu',text_auto=True,title='Missing theo thuộc tính'),k+'_chart');c=st.selectbox('Thuộc tính',r['Thuộc tính'].tolist(),key=k+'_col');paginated(df[df[c].isna()],k+'_missingrows',cols=[c,'is_canceled'],export=False)
    u={c:int(df[c].eq('Undefined').sum()) for c in ['meal','market_segment','distribution_channel'] if c in df and df[c].eq('Undefined').any()}
    if u:st.caption('Undefined không phải NULL: '+', '.join(f'{c}: {n}' for c,n in u.items()))
    mapmeal=bool(u.get('meal')) and st.checkbox('Gộp meal: Undefined → SC (chỉ khi đã xác minh ý nghĩa tương đương)',key=k+'_meal')
    deletes=[c for c,v in choices.items() if v['method']=='Xóa dòng thiếu'];ok=not deletes or st.checkbox('Xác nhận loại dòng thiếu tại: '+', '.join(deletes),key=k+'_confirm')
    def make():
        plan=w.plan_missing(df,choices)
        if mapmeal:plan.append(({'kind':'map','column':'meal','mapping':{'Undefined':'SC'}},None,'meal: Undefined → SC'))
        return plan
    action_panel(p,k,make,ok)

def duplicate_step(p,k):
    df=p['df'];st.subheader('Bước 03 — Dữ liệu trùng (Duplicate)');scopes=w.duplicate_scopes(df)
    report=pd.DataFrame([(n,int(df.duplicated(subset=c).sum()),int(df.duplicated(subset=c,keep=False).sum())) for n,c in scopes.items()],columns=['Phạm vi','Dòng dư','Dòng thuộc nhóm']);table(report,180)
    st.warning('Đơn có thông tin giống nhau chưa chắc trùng giao dịch; mặc định giữ tất cả.')
    scope=st.selectbox('Phạm vi kiểm tra',list(scopes)+['Tùy chọn cột'],index=1,key=k+'_scope');cols=scopes.get(scope)
    if cols is None:cols=st.multiselect('Khóa kiểm tra',list(df),key=k+'_keys')
    if not cols:st.info('Chọn khóa kiểm tra.');return
    mask=df.duplicated(subset=cols,keep=False);st.caption(f'{int(mask.sum()):,} dòng thuộc nhóm nghi trùng.')
    if st.checkbox('Xem nhóm nghi trùng và biểu đồ',key=k+'_detail'):
        show(px.bar(report,x='Phạm vi',y='Dòng dư',text_auto=True),k+'_dupchart');rows,count,groups=e.duplicate_report(df,cols);st.caption(f'{groups:,} nhóm · {count:,} dòng dư.')
        if e.TARGET not in cols and len(rows):st.caption(f"{rows.groupby('Nhóm nghi trùng')[e.TARGET].nunique().gt(1).sum():,} nhóm khác nhãn.")
        paginated(rows,k+'_rows',cols=['Nhóm nghi trùng','hotel','lead_time','is_canceled'],export=False)
    m=st.selectbox('Phương pháp',['Giữ tất cả','Giữ bản đầu','Giữ bản cuối','Loại toàn bộ nhóm','Chọn dòng thủ công'],key=k+'_method');text=st.text_input('STT gốc cần loại, cách nhau dấu phẩy',key=k+'_ids') if m=='Chọn dòng thủ công' else ''
    ok=m=='Giữ tất cả' or st.checkbox('Tôi đã xác minh các bản ghi cần loại',key=k+'_confirm')
    action_panel(p,k,lambda:w.plan_duplicate(df,cols,m,parse_ids(text),ok),ok)

def outlier_step(p,k):
    df=p['df'];st.subheader('Bước 04 — Ngoại lai và lỗi nghiệp vụ');masks=w.rule_masks(df);chosen=[]
    st.markdown('**A. Bất thường nghiệp vụ / sai miền**')
    for n,mask in masks.items():
        count=int(mask.sum())
        if count:
            if st.checkbox(f'{n} — {count:,} dòng',value=n in ('Tổng số khách = 0','Giá phòng âm'),key=k+'_rule_'+n):chosen.append(n)
    union=pd.Series(False,index=df.index)
    for n in chosen:union|=masks[n]
    st.caption(f'{int(union.sum()):,} dòng khác nhau được chọn, không đếm trùng. Bỏ tích nếu muốn giữ. Tổng số đêm = 0 mặc định giữ.')
    if st.checkbox('Xem chi tiết các quy tắc',key=k+'_bizdetail'):
        n=st.selectbox('Quy tắc',list(masks),key=k+'_ruleview');paginated(df.loc[masks[n]],k+'_bizrows',export=False)
    st.markdown('**B. Ngoại lai thống kê**');method=st.radio('Phương pháp phát hiện',['IQR','Z-score','Percentile'],horizontal=True,key=k+'_detection');low,high=1,99
    if method=='Percentile':low,high=st.slider('Phân vị (%)',0,100,(1,99),key=k+'_pct');factor=1.5
    else:factor=st.number_input('Hệ số',.1,10.,1.5 if method=='IQR' else 3.,.1,key=k+'_factor_'+method)
    r=e.outlier_report(df,method,factor,low,high);table(r.round(4),340);st.caption('Mặc định giữ ngoại lai thống kê. Chỉ cấu hình xử lý ngoại lai nếu cần; các ngưỡng cần học được xác định từ tập Fit khi xuất CSV.')
    selected=st.multiselect('Thuộc tính cần Capping / Median / Log1p',r['Thuộc tính'].tolist(),key=k+'_treatcols');methods={}
    for c in selected:
        m=st.selectbox('Xử lý '+c,['Giữ nguyên','Capping','Median','Log1p'],key=k+'_treat_'+c);methods[c]={'method':m,'detection':method,'factor':factor,'low':low,'high':high}
    manual=[]
    if st.checkbox('Xem phân tích ngoại lai chi tiết',key=k+'_statdetail') and len(r):
        c=st.selectbox('Thuộc tính phân tích',r['Thuộc tính'].tolist(),key=k+'_statcol');s=pd.to_numeric(df[c],errors='coerce');bounds=e.outlier_bounds(s,method,factor,low,high);mask=e.outlier_mask(s,bounds)
        st.latex(r'IQR=Q_3-Q_1,\quad [Q_1-kIQR,Q_3+kIQR]' if method=='IQR' else r'[\mu-k\sigma,\mu+k\sigma]' if method=='Z-score' else r'[Q_{p_{low}},Q_{p_{high}}]')
        fig=px.histogram(s.dropna(),x=c,nbins=55,title='Phân phối '+c)
        for v in bounds[:2]:
            if np.isfinite(v):fig.add_vline(x=v,line_dash='dash')
        show(fig,k+'_hist');show(px.box(s.dropna(),y=c,title='Box Plot '+c),k+'_box');paginated(df.loc[mask],k+'_statrows',cols=[c,'is_canceled'],export=False)
        text=st.text_input('STT ngoại lai đã xác minh sai (tùy chọn)',key=k+'_manual');manual=parse_ids(text)
        if not set(manual)<=set(df.index[mask]):raise ValueError('STT phải thuộc danh sách ngoại lai đang xem.')
    ok=not(chosen or manual) or st.checkbox('Tôi xác nhận những dòng được chọn không phù hợp với phạm vi nghiên cứu',key=k+'_confirm')
    action_panel(p,k,lambda:w.plan_outlier(df,chosen,methods,ok,manual),ok)

def leakage_step(p,k):
    st.subheader('Bước 05 — Rò rỉ dữ liệu (Data Leakage)');df=p['df'];selected=[]
    for c in sorted(LEAK):
        if st.checkbox(f'Loại {c} trong bản lựa chọn — {describe_field(c)[0]}',value=c in p['leak_selection'],key=k+'_'+c):selected.append(c)
    st.write(f'Bản lựa chọn: {len(df):,} dòng × {36-len(selected)} cột.')
    st.info('Chỉ xuất một CSV kết quả với đúng các cột Leakage bạn chọn loại. Không chọn cột nào sẽ giữ cả hai cột để nghiên cứu.')
    st.caption('Các cột rò rỉ trực tiếp và 4 định danh vẫn bị chặn khỏi mô hình chính thức. Kiểm soát thuộc tính theo thời điểm tại Menu 04.')
    with st.expander('Bằng chứng và từ điển rò rỉ'):
        if st.checkbox('Mở bảng chi tiết',key=k+'_details'):
            table(e.leakage_report(df),350);c=st.selectbox('Cột đối chiếu nhãn',sorted(LEAK),key=k+'_ev');paginated(e.leakage_evidence(df,c),k+'_evidence',export=False)
    if st.button('Xác nhận và tự kiểm tra lại',type='primary',key=k+'_next'):
        continue_workflow(p,[(None,None,'Cột bị loại khỏi CSV kết quả: '+(', '.join(selected) or 'không cột nào'))],selected)

def transform_step(p,k,kind):
    st.subheader('02.2. Biến đổi dữ liệu (tùy chọn)')
    st.caption('Nguồn biến đổi: dữ liệu đã làm sạch và loại đúng cột Leakage đã chọn. Học bộ biến đổi chỉ trên Fit, áp dụng cho toàn bộ CSV. Không chuẩn hóa nhãn, định danh hoặc cột One-Hot.')
    left,right=st.columns(2)
    enc=left.checkbox('Mã hóa dữ liệu – One-Hot Encoding',value=p.get('export_encoding',False),key=k+'_encoding')
    scale=right.checkbox('Chuẩn hóa dữ liệu – StandardScaler',value=p.get('export_scaling',False),key=k+'_scaling')
    st.latex(r'z=\frac{x-\mu}{\sigma}')
    st.write('CSV kết quả: Làm sạch'+(' + One-Hot' if enc else '')+(' + StandardScaler' if scale else ''))
    st.caption('Chỉ tạo một CSV kết quả. Khi chọn cả hai, hai phép biến đổi được kết hợp trong cùng CSV.')
    if st.button('Xác nhận lựa chọn biến đổi',type='primary',key=k+'_next'):
        p['export_encoding']=enc;p['export_scaling']=scale
        w.advance(p,[(None,None,'One-Hot: '+('Có' if enc else 'Không'))])
        w.advance(p,[(None,None,'StandardScaler: '+('Có' if scale else 'Không'))])
        st.rerun()


_REVIEW_KEY='prep_v3_review_export'

def discard_review():
    pack=st.session_state.pop(_REVIEW_KEY,None)
    if pack:pack[1].close()

def current_review(k):
    pack=st.session_state.get(_REVIEW_KEY)
    if pack and (pack[0]!=k or pack[1].closed):
        discard_review();return None
    return pack[1] if pack else None

def prepare_review(p,k,d,name,settings):
    stage=current_review(k)
    if stage is None:
        stage=SingleReview(p['raw'],p['df'],p['config'],p['actions'],p['log'],d['name'],d['sha'],
                           p['leak_selection'],p.get('export_encoding',False),p.get('export_scaling',False),name,settings)
        st.session_state[_REVIEW_KEY]=(k,stage)
    return stage

def review_paginated(stage,kind,k):
    """Same review controls as before, with paged reads of the actual output."""
    entry=stage.entry(kind);cols=stage.columns(kind)
    st.markdown('**'+entry['filename']+'**')
    st.caption(f"{entry['rows']:,} dòng × {entry['columns']:,} cột · toàn bộ CSV · che định danh khi xem")
    a,b=st.columns([1,2]);f=a.selectbox('Cột lọc',['(Không lọc)','STT gốc']+[c for c in cols if c not in PRIVATE],key=k+'_f');q=b.text_input('Tìm kiếm giá trị',key=k+'_q')
    positions=stage.filter_positions(kind,f,q);total=entry['rows'] if positions is None else len(positions)
    selected=st.multiselect('Cột hiển thị (bỏ chọn = tất cả)',cols,key=k+'_cols') or cols
    a,b,c=st.columns(3);size=a.selectbox('Dòng/trang',[50,100,500,1000],index=1,key=k+'_size');pages=max(1,(total+size-1)//size)
    page=b.number_input('Trang',1,pages,1,key=f'{k}_page_{pages}_{size}_{f}_{q}');c.metric('Kết quả lọc',f'{total:,}')
    part=stage.page(kind,int(page),size,selected,positions);table(with_id(part),420)
    offset=(int(page)-1)*size
    st.caption(f'Trang {page}/{pages} · {offset+1 if len(part) else 0}–{offset+len(part)} / {total:,}')


def final_step(p,k,d):
    st.subheader('02.3. Kiểm tra, đặt tên và lưu CSV');a,b=pair_frames(p['raw'],p['df']);chosen=a.drop(columns=p['leak_selection'])
    st.write(f"Đã loại {len(p['raw'])-len(a):,} dòng · giữ lại {len(a)/len(p['raw']):.4%}.")
    table(pd.DataFrame(p['log']),260)
    if st.checkbox('Xem dữ liệu bị loại (STT gốc)',key=k+'_removed'):
        paginated(p['raw'].loc[~p['raw'].index.isin(a.index)],k+'_gone',export=False)
    if p['saved']:
        st.success('Đã lưu '+p.get('saved_filename',p['saved']))
        if st.button('Chuyển sang Menu 04',type='primary',key=k+'_train'):
            st.session_state['m4_source_v2']=p.get('saved_filename','')+' · '+p['saved'];st.session_state['menu_index']=3;st.rerun()
        if st.button('Xem kho CSV',key=k+'_warehouse'):
            st.session_state['prep_v3_open_warehouse']=True;st.rerun()
        return
    name=st.text_input('Tên CSV kết quả (tự đặt, không ghi đè)',value='hotel_booking_processed',key=k+'_filename')
    try:filename=safe_name(name)
    except ValueError as ex:st.error(str(ex));discard_review();return
    with st.expander('Bộ chia dùng chung Menu 03/04 (Fit học tham số, xuất toàn bộ CSV)',expanded=True):
        x,y,z=st.columns(3);test=x.slider('Testing (%)',10,40,20,5,key=k+'_test');val=y.slider('Validation trong Training (%)',10,40,20,5,key=k+'_val');seed=z.number_input('Random State',0,2147483647,42,1,key=k+'_seed')
        grouped=st.radio('Phương pháp chia',['Theo nhóm nghiệp vụ (khuyến nghị)','Ngẫu nhiên phân tầng theo nhãn'],key=k+'_group').startswith('Theo nhóm')
        scope,count=st.columns([2,1]);limit=None
        if scope.radio('Phạm vi học tham số',[False,True],format_func=lambda v:'Nhập số dòng' if v else 'Toàn bộ dữ liệu',horizontal=True,key=k+'_sample'):
            limit=count.number_input('Số dòng mẫu từ CSV gốc',min_value=min(100,len(a)),max_value=len(a),value=min(10000,len(a)),step=1,key=k+'_limit')
        st.caption('CSV luôn xuất toàn bộ dòng còn lại sau làm sạch. Mẫu chỉ xác định bộ chia dùng để học tham số và huấn luyện. Muốn đổi bộ chia, tạo phiên bản CSV mới.')
    settings={'test':test,'val':val,'seed':int(seed),'grouped':grouped,'limit':limit}
    draft_key=k+'_'+hashlib.sha256(repr((filename,settings)).encode()).hexdigest()[:16]
    stage=current_review(draft_key)
    entry=stage.entry('single') if stage else None
    st.markdown('**Hai CSV đối chiếu trước và sau xử lý**')
    table(pd.DataFrame([{'CSV':d['name'],'Số dòng':len(p['raw']),'Số cột':str(len(p['raw'].columns)),'Trạng thái':'Gốc · giữ nguyên'},{'CSV':filename,'Số dòng':len(chosen),'Số cột':str(entry['columns']) if entry else 'Sau biến đổi','Trạng thái':'Đã chuẩn bị' if entry else 'Chưa chuẩn bị'}]),150)
    if st.button('Chuẩn bị CSV kết quả',key=k+'_prepare',disabled=stage is not None,use_container_width=True):
        with st.spinner('Đang xử lý toàn bộ CSV, học tham số từ Fit…'):
            prepare_review(p,draft_key,d,name,settings)
        st.rerun()
    kind=st.radio('Xem toàn bộ CSV trước khi lưu',['raw','single'],format_func=lambda v:d['name']+' (gốc)' if v=='raw' else filename,horizontal=True,key=k+'_view_result')
    if kind=='raw':paginated(p['raw'],k+'_raw_final',export=False)
    elif stage:review_paginated(stage,'single',draft_key+'_view')
    else:st.info('Nhấn Chuẩn bị CSV kết quả để xem dữ liệu sau xử lý.')
    reviewed=st.checkbox('Đã kiểm tra kết quả và xác nhận các phương pháp giữ/loại',key=draft_key+'_reviewed');private=st.checkbox('Đồng ý lưu đầy đủ CSV có định danh để sử dụng nội bộ, không chia sẻ công khai',key=draft_key+'_private')
    if st.button('Xác nhận và lưu CSV kết quả',disabled=not(stage and reviewed and private),type='primary',key=k+'_save'):
        folder=stage.publish(reviewed,private);p['saved']=folder.name;p['saved_filename']=filename
        st.session_state.pop(_REVIEW_KEY,None);st.session_state['prep_v3_open_warehouse']=True;st.rerun()

def render():
    st.title('02. Tiền xử lý dữ liệu tự động')
    if st.session_state.pop('prep_v3_open_warehouse',False):st.session_state['prep_v3_area']='Quản lý CSV'
    area=st.radio('Khu vực',['Tiền xử lý tự động','Quản lý CSV'],horizontal=True,key='prep_v3_area')
    if area=='Quản lý CSV':saved_versions('prep_v3_saved');return
    d=st.session_state.get('dataset')
    if not d:
        discard_review()
        st.warning('Nạp CSV gốc tại Menu 01 hoặc chọn Quản lý CSV để xem bản đã lưu.')
        if st.button('Về Menu 01'):st.session_state['menu_index']=0;st.rerun()
        return
    token=st.session_state.get('dataset_version',0)
    try:
        p=st.session_state.get('prep_workflow')
        if not p or p.get('token')!=token:
            discard_review()
            p=w.start(d['df']);p['token']=token;st.session_state['prep_workflow']=p
        st.session_state['prep_v2']=p  # compatibility with existing analysis consumers
        k=f'prep_v3_{token}_{p["revision"]}_{p["step"]}'
        if p['step']!=8:current_review(k)  # release draft outside final step
        for key in list(st.session_state.keys()):
            if key.startswith('prep_v3_') and key.endswith('_preview_data') and not key.startswith(k):del st.session_state[key]
        render_stepper(p);st.caption(f"{d['name']} · {len(p['df']):,} dòng hiện tại · không sửa CSV gốc")
        x,y=st.columns(2)
        if x.button('Quay lại bước trước',disabled=not p['history'],key=k+'_back'):
            discard_review()
            w.back(p)
            if p['step']==7:w.back(p)
            st.rerun()
        if y.checkbox('Cho phép bắt đầu lại (không xóa CSV đã lưu)',key=k+'_resetack') and y.button('Bắt đầu lại',key=k+'_reset'):
            discard_review()
            q=w.start(d['df']);q['token']=token;q['revision']=p['revision']+1;st.session_state['prep_workflow']=q;st.rerun()
        if 'initial_quality' in p:
            with st.expander('Kết quả quét ban đầu'):
                table(p['initial_quality'],350);table(pd.DataFrame({'Quy tắc':list(p['initial_business']),'Số dòng':list(p['initial_business'].values())}),230)
        if p['step']==5:
            st.subheader('Bước 06 — Kiểm tra lại');st.info('Nếu cấu trúc hoặc nhãn không hợp lệ, quay lại sửa. Nếu hợp lệ, tiếp tục chọn biến đổi và xuất CSV.')
            if st.button('Kiểm tra lại và tiếp tục',type='primary',key=k+'_recheck'):
                a,b=pair_frames(p['raw'],p['df']);audit={'raw':dataset_summary(p['raw']),'clean36':dataset_summary(a),'clean34':dataset_summary(b)};w.advance(p);p['audit']=audit;st.rerun()
        elif p['step']==6:transform_step(p,k,'encoding')
        elif p['step']==7:transform_step(p,k,'scaling')
        elif p['step']==8:final_step(p,k,d)
        else:[scan,missing_step,duplicate_step,outlier_step,leakage_step][p['step']](p,k)
    except (ValueError,TypeError,KeyError,OverflowError,AssertionError,OSError) as ex:st.error(f'Không thể tiếp tục: {ex}. CSV gốc không thay đổi; có thể quay lại bước trước.')
