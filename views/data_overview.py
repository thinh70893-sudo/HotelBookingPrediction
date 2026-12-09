import pandas as pd
import streamlit as st
import plotly.express as px
from config.settings import DATA_FILE
from core.data.data_loader import read_csv_bytes, fingerprint, schema_report
from core.data.data_dictionary import FIELDS, PRIVATE, describe_field, role
from core.data.data_statistics import overview, profile, numeric_summary, frequencies, target_distribution, hotel_distribution, mask_private
from components.charts import show, COLORS

SECTIONS=['01.1 Nạp CSV','01.2 Mô tả dữ liệu','01.3 Danh sách thuộc tính','01.4 Từ điển dữ liệu','01.5 Thống kê thuộc tính','01.6 Phân bố mục tiêu','01.7 Dữ liệu gốc']

def fmt(n): return f'{n:,}'.replace(',','.')

def table(df, height=360):
    st.dataframe(df,hide_index=True,use_container_width=True,height=height)

def download(df,name,key):
    st.download_button('Tải bảng CSV',df.to_csv(index=False).encode('utf-8-sig'),file_name=name,mime='text/csv',key=key)

def metric_row(items):
    for c,(label,value) in zip(st.columns(len(items)),items): c.metric(label,fmt(value) if isinstance(value,int) else value)

def load(raw,name,sep,encoding):
    try:
        df=read_csv_bytes(raw,sep,encoding)
        info=overview(df); p=profile(df)
    except Exception as e:
        st.error(f'Không nạp được CSV: {e}. Dữ liệu đã nạp trước đó (nếu có) được giữ nguyên.'); return
    st.session_state['dataset']={'df':df,'raw':raw,'name':name,'sha':fingerprint(raw),'overview':info,'profile':p,'schema':schema_report(df),'sep':sep,'encoding':encoding}
    st.session_state['dataset_version']=st.session_state.get('dataset_version',0)+1
    st.success(f'Đã nạp {fmt(len(df))} dòng và {len(df.columns)} cột. Không sửa file gốc.')

def upload_page():
    st.subheader('01.1. Nạp dữ liệu CSV (Data Loading)')
    st.caption('Nạp thủ công từ tệp có sẵn hoặc từ máy tính. Không tự động nạp hoặc xử lý dữ liệu khi mở web.')
    with st.container(border=True):
        source=st.radio('Nguồn dữ liệu',['Tệp đi kèm project','Tải CSV từ máy tính'],horizontal=True)
        uploaded=None
        if source=='Tệp đi kèm project':
            st.write(DATA_FILE.name)
            if DATA_FILE.exists(): st.caption(f'Dung lượng: {DATA_FILE.stat().st_size/1e6:.2f} MB')
            else: st.warning('Không tìm thấy tệp đi kèm. Hãy chọn tải CSV từ máy tính.')
        else: uploaded=st.file_uploader('Chọn tệp CSV',type=['csv'],key='csv_upload')
        a,b=st.columns(2)
        sep=a.selectbox('Dấu phân cách',[',',';','\t'],format_func=lambda v:{',':'Dấu phẩy (,)',';':'Dấu chấm phẩy (;)','\t':'Tab'}[v])
        encoding=b.selectbox('Mã hóa ký tự',['utf-8-sig','utf-8','cp1252','latin-1'])
        if st.button('Nạp dữ liệu',type='primary',disabled=(source=='Tệp đi kèm project' and not DATA_FILE.exists()) or (source!='Tệp đi kèm project' and uploaded is None)):
            with st.spinner('Đang đọc và thống kê toàn bộ tệp...'):
                try:
                    raw=DATA_FILE.read_bytes() if source=='Tệp đi kèm project' else uploaded.getvalue()
                    load(raw,DATA_FILE.name if source=='Tệp đi kèm project' else uploaded.name,sep,encoding)
                except OSError as e: st.error(f'Lỗi đọc tệp: {e}')
    d=st.session_state.get('dataset')
    if d:
        st.markdown('**Tệp đang sử dụng**')
        st.write(d['name']); st.caption(f"SHA-256: {d['sha']}")
        o=d['overview']; metric_row([('Số dòng',o['rows']),('Số cột',o['cols']),('Ô thiếu',o['missing']),('Dòng trùng',o['duplicates'])])
        schema=d['schema']
        if schema['missing'] or schema['extra']:
            st.warning('Cấu trúc khác bộ Hotel Booking 36 cột. Các chức năng phù hợp vẫn hoạt động; cột chưa biết được đánh dấu.')
            st.write('Cột thiếu:',', '.join(schema['missing']) or 'Không'); st.write('Cột thêm:',', '.join(schema['extra']) or 'Không')
        else: st.success('Đủ 36 cột theo từ điển của file đi kèm.')
        if st.button('Gỡ dữ liệu khỏi phiên làm việc'):
            del st.session_state['dataset']; st.rerun()

def description(d):
    df=d['df']; o=d['overview']
    st.subheader('01.2. Mô tả bộ dữ liệu (Dataset Description)')
    st.write('Bộ dữ liệu gồm thông tin các đơn đặt phòng khách sạn và trạng thái hủy. Mục tiêu nghiên cứu: phân lớp nhị phân với nhãn is_canceled. Các chỉ số dưới đây được tính trên tệp đang nạp, chưa làm sạch.')
    metric_row([('Bản ghi',o['rows']),('Thuộc tính',o['cols']),('Cột dạng số',o['numeric']),('Cột khác',o['other'])])
    metric_row([('Ô thiếu',o['missing']),('Cột có thiếu',o['missing_cols']),('Dòng có thiếu',o['missing_rows']),('Trùng toàn dòng',o['duplicates'])])
    rows=[('Tên tệp',d['name']),('Dung lượng',f"{len(d['raw'])/1e6:.2f} MB"),('Biến mục tiêu','is_canceled' if 'is_canceled' in df else 'Không có'),('Số ô dữ liệu',fmt(df.size)),('Tỷ lệ ô thiếu',f"{o['missing']/df.size*100:.4f}%")]
    if 'arrival_date_year' in df:
        y=pd.to_numeric(df['arrival_date_year'],errors='coerce').dropna()
        if len(y): rows.append(('Khoảng năm đến',f'{y.min():g} – {y.max():g}'))
    table(pd.DataFrame(rows,columns=['Nội dung','Kết quả']),height=280)
    left,right=st.columns(2)
    with left:
        p=d['profile']; m=p[p['Thiếu']>0]
        if len(m): show(px.bar(m,x='Thuộc tính',y='Thiếu',text_auto=True,title='Hình 1.1 – Số ô thiếu theo thuộc tính',color_discrete_sequence=COLORS),'overview_missing')
        else: st.success('Không phát hiện ô thiếu.')
    with right:
        if 'hotel' in df:
            f=frequencies(df['hotel']); show(px.bar(f,x='Giá trị',y='Số lượng',text_auto=True,title='Hình 1.2 – Số đơn theo loại khách sạn',color_discrete_sequence=COLORS),'overview_hotels')
            table(f,height=180)
    st.info('Kiểu lưu trữ dạng số không đồng nghĩa với đại lượng định lượng (ví dụ agent, company). Trùng toàn dòng không đồng nghĩa không có trùng nghiệp vụ. Phân tích và xử lý chuyên sâu sẽ thuộc Menu 02.')

def attributes(d):
    st.subheader('01.3. Danh sách thuộc tính (Attributes)')
    st.caption(f"Danh sách đầy đủ {d['overview']['cols']} cột của tệp đang nạp; không cố định số dòng hiển thị theo mẫu.")
    p=d['profile']; a,b=st.columns([2,1]); q=a.text_input('Tìm theo tên cột hoặc tiếng Việt',key='attr_search'); typ=b.selectbox('Kiểu lưu trữ',['Tất cả']+p['Kiểu lưu trữ'].unique().tolist())
    out=p.copy()
    if q: out=out[out['Thuộc tính'].str.contains(q,case=False,regex=False)|out['Tên tiếng Việt'].str.contains(q,case=False,regex=False)]
    if typ!='Tất cả': out=out[out['Kiểu lưu trữ']==typ]
    st.caption(f'Hiển thị {len(out)}/{len(p)} thuộc tính'); table(out,height=560); download(out,'danh_sach_thuoc_tinh.csv','attributes_csv')

def dictionary(d):
    st.subheader('01.4. Từ điển dữ liệu (Data Dictionary)')
    st.caption('Giải nghĩa nghiệp vụ và vai trò dự kiến; không loại hoặc biến đổi cột ở bước này.')
    q=st.text_input('Tìm kiếm từ điển',key='dictionary_search')
    rows=[]
    for i,c in enumerate(d['df'].columns,1):
        title,kind,meaning=describe_field(c)
        rows.append([i,c,title,kind,meaning,role(c)])
    p=pd.DataFrame(rows,columns=['STT','Thuộc tính','Tên tiếng Việt','Bản chất','Ý nghĩa','Vai trò dự kiến'])
    if q: p=p[p[['Thuộc tính','Tên tiếng Việt','Ý nghĩa']].apply(lambda s:s.str.contains(q,case=False,regex=False)).any(axis=1)]
    table(p,height=560); download(p,'tu_dien_du_lieu.csv','dict_csv')
    c=st.selectbox('Xem giải nghĩa chi tiết',d['df'].columns.tolist(),format_func=lambda c:f'{c} — {describe_field(c)[0]}')
    title,kind,meaning=describe_field(c); st.markdown(f'**{title} ({c})**'); st.write(meaning); st.caption(f'Bản chất: {kind} · {role(c)}')
    st.caption('Tham khảo định nghĩa nghiệp vụ: António, Almeida & Nunes (2019), Hotel booking demand datasets, DOI 10.1016/j.dib.2018.11.126. Bốn trường định danh bổ sung không thuộc từ điển 32 cột gốc.')

def statistics(d):
    st.subheader('01.5. Thống kê thuộc tính (Attribute Statistics)')
    df=d['df']; c=st.selectbox('Chọn thuộc tính để phân tích',df.columns.tolist(),format_func=lambda c:f'{c} — {describe_field(c)[0]}',key='stat_col_'+str(st.session_state['dataset_version']))
    s=df[c]; title,kind,meaning=describe_field(c)
    st.write(meaning); metric_row([('Có dữ liệu',int(s.notna().sum())),('Thiếu',int(s.isna().sum())),('Giá trị phân biệt',int(s.nunique())),('Kiểu lưu trữ',str(s.dtype))])
    if c in PRIVATE:
        st.info('Thuộc tính định danh: chỉ hiển thị số lượng và số giá trị phân biệt; không vẽ hoặc xuất danh sách thông tin cá nhân tại mục này.'); return
    if kind=='Định lượng' or (c not in FIELDS and pd.api.types.is_numeric_dtype(s)):
        n=pd.to_numeric(s,errors='coerce').dropna()
        if n.empty: st.warning('Không có giá trị số hợp lệ.'); return
        left,right=st.columns([1,2]); summary=numeric_summary(s)
        with left:
            st.markdown('**Bảng thống kê mô tả**'); table(summary.round(4),height=500); download(summary,'thong_ke_'+c+'.csv','numeric_csv')
        with right:
            bins=st.slider('Số khoảng histogram (xấp xỉ)',10,100,30,5)
            show(px.histogram(n,x=c,nbins=bins,title=f'Hình 1.3 – Phân bố {title}',labels={c:title},color_discrete_sequence=COLORS).update_yaxes(title='Số lượng'),'numeric_hist')
            show(px.box(n,y=c,title=f'Hình 1.4 – Box Plot {title}',labels={c:title},color_discrete_sequence=COLORS),'numeric_box',300)
        st.caption('IQR = Q3 − Q1; ngưỡng dưới/trên = Q1 − 1,5 × IQR / Q3 + 1,5 × IQR. Ngoại lai thống kê không đồng nghĩa dữ liệu sai. Không có dòng nào bị xóa.')
    else:
        f=frequencies(s); max_categories=min(40,len(f)); count=st.slider('Số nhóm hiển thị trên biểu đồ',1,max_categories,min(15,max_categories)) if max_categories>1 else max_categories
        shown=f.head(count).copy(); remain=f.iloc[count:]['Số lượng'].sum()
        if remain: shown=pd.concat([shown,pd.DataFrame([{'Giá trị':'(Các nhóm còn lại)','Số lượng':remain,'Loại':'Tổng hợp','Tỷ lệ (%)':remain/len(s)*100}])],ignore_index=True)
        show(px.bar(shown,x='Giá trị',y='Số lượng',hover_data=['Tỷ lệ (%)','Loại'],text_auto=True,title=f'Hình 1.5 – Tần suất {title}',color_discrete_sequence=COLORS),'categorical_freq',390)
        st.caption('Biểu đồ hiển thị nhóm phổ biến và tổng các nhóm còn lại; bảng dưới chứa mọi giá trị phân biệt. Tỷ lệ tính trên toàn bộ số dòng, gồm thiếu.')
        table(f.round({'Tỷ lệ (%)':4}),height=400); download(f,'tan_suat_'+c+'.csv','freq_csv')

def target(d):
    st.subheader('01.6. Phân bố biến mục tiêu (Target Distribution)')
    df=d['df']
    if 'is_canceled' not in df: st.warning('Tệp không có cột is_canceled.'); return
    t=target_distribution(df); metric_row([('Không hủy (0)',int(t.iloc[0]['Số lượng'])),('Hủy (1)',int(t.iloc[1]['Số lượng'])),('Nhãn thiếu',int(t.iloc[2]['Số lượng'])),('Nhãn sai',int(t.iloc[3]['Số lượng']))])
    a,b=st.columns(2); active=t[t['Số lượng']>0]; cmap=dict(zip(t['Nhãn'],COLORS))
    with a: show(px.pie(active,names='Nhãn',values='Số lượng',hole=.55,color='Nhãn',color_discrete_map=cmap,title='Hình 1.6 – Tỷ trọng nhãn mục tiêu').update_traces(textinfo='percent+label'),'target_donut')
    with b: show(px.bar(t,x='Nhãn',y='Số lượng',color='Nhãn',color_discrete_map=cmap,text_auto=True,title='Hình 1.7 – Số lượng theo nhãn'),'target_bar')
    table(t.round({'Tỷ lệ (%)':4}),height=195); download(t,'phan_bo_nhan.csv','target_csv')
    valid=t.iloc[:2]['Số lượng'];
    if valid.min()>0: st.info(f'Tỷ lệ lớp nhiều / lớp ít: {valid.max()/valid.min():.2f}:1. Đây là thống kê mô tả, chưa áp dụng kỹ thuật cân bằng lớp.')
    else: st.warning('Thiếu ít nhất một trong hai lớp hợp lệ.')
    h=hotel_distribution(df)
    if not h.empty:
        st.markdown('**Phân bố theo loại khách sạn**'); show(px.bar(h,x='Khách sạn',y=['Không hủy','Hủy'],barmode='group',color_discrete_sequence=COLORS,text_auto=True,title='Hình 1.8 – Trạng thái theo khách sạn').update_yaxes(title='Số đơn'),'hotel_target'); table(h.round({'Tỷ lệ hủy (%)':4}),height=200)
        st.caption('Tỷ lệ hủy theo khách sạn chỉ tính trên các nhãn 0/1 hợp lệ.')

def raw_data(d):
    st.subheader('01.7. Xem dữ liệu gốc (Raw Data)')
    df=d['df']; ver=st.session_state['dataset_version']; st.caption('Dữ liệu được phân trang trên toàn bộ tệp. STT là vị trí bản ghi đọc từ CSV (không phải số dòng vật lý nếu CSV có trường nhiều dòng). Không thay đổi dữ liệu gốc.')
    reveal=st.checkbox('Hiển thị thông tin định danh cá nhân',value=False,key='reveal_'+str(ver))
    if reveal: st.warning('Tệp có thể chứa thông tin cá nhân. Chỉ xem trong môi trường được phép; không chia sẻ công khai.')
    cols=st.multiselect('Cột cần xem (bỏ chọn tất cả để hiện toàn bộ)',df.columns.tolist(),key='raw_cols_'+str(ver)) or df.columns.tolist()
    a,b=st.columns([1,2]); filter_cols=[c for c in df.columns if reveal or c not in PRIVATE]; filter_col=a.selectbox('Lọc theo cột',['(Không lọc)']+filter_cols,key='filter_col_'+str(ver)); q=b.text_input('Tìm giá trị chứa chuỗi',key='raw_query_'+str(ver))
    filtered=df if filter_col=='(Không lọc)' or not q else df[df[filter_col].astype('string').str.contains(q,case=False,regex=False,na=False)]
    a,b,c=st.columns(3); size=a.selectbox('Dòng / trang',[50,100,250,500,1000],index=1); pages=max(1,(len(filtered)+size-1)//size)
    page=b.number_input('Trang',min_value=1,max_value=pages,value=1,step=1,key=f'raw_page_{ver}_{size}_{filter_col}_{q}'); c.metric('Số bản ghi phù hợp',fmt(len(filtered)))
    start=(int(page)-1)*size; part=filtered.iloc[start:start+size][cols].copy(); part.insert(0,'STT bản ghi',part.index+1)
    if not reveal: part=mask_private(part)
    st.caption(f'Trang {page}/{pages} · Hiển thị {fmt(start+1) if len(part) else 0}–{fmt(start+len(part))} / {fmt(len(filtered))} bản ghi phù hợp.')
    table(part,height=590); download(part,'trang_du_lieu.csv','raw_page_csv')
    if reveal: st.download_button('Tải nguyên bản CSV (có thông tin định danh)',d['raw'],file_name=d['name'],mime='text/csv',key='raw_full_csv')
    else: st.caption('Tải nguyên bản CSV chỉ xuất hiện khi bật hiển thị thông tin định danh. File gốc luôn được giữ nguyên trong thư mục data/.')

def render():
    st.title('01. Tổng quan dữ liệu')
    st.caption('Data Overview')
    page=st.radio('Chức năng',SECTIONS,horizontal=True,label_visibility='collapsed',key='overview_nav')
    if page==SECTIONS[0]: upload_page(); return
    d=st.session_state.get('dataset')
    if not d:
        st.info('Chưa có dữ liệu. Hãy chọn 01.1 Nạp CSV và nhấn Nạp dữ liệu trước khi phân tích.'); return
    st.caption(f"Tệp đang dùng: {d['name']} · {fmt(len(d['df']))} dòng · {len(d['df'].columns)} cột")
    {SECTIONS[1]:description,SECTIONS[2]:attributes,SECTIONS[3]:dictionary,SECTIONS[4]:statistics,SECTIONS[5]:target,SECTIONS[6]:raw_data}[page](d)
