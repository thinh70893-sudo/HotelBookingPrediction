"""Menu 03 – two correlation matrices and three complete Fit-only rankings."""
import pandas as pd
import streamlit as st
import plotly.express as px
from core.features.analysis import METHODS,candidates,analyze_all,ranking_signature,training_candidates,ranked_eligible
from core.training.engine import TARGET
from services.feature_selection_service import list_plans
from views.model_training import source_selector
from components.charts import show


def render_matrix(m,label):
    st.subheader('Ma trận tương quan — '+label)
    st.caption('Chỉ thuộc tính số và nhị phân; tính trên cặp quan sát hợp lệ. Ô trống: không đủ mẫu hoặc thuộc tính không đổi.')
    fig=px.imshow(m,zmin=-1,zmax=1,color_continuous_scale='RdBu',text_auto='.2f',aspect='auto',labels={'color':'r'})
    fig.update_xaxes(tickangle=-45);show(fig,'m3_matrix_'+label,max(480,len(m)*35+150))
    with st.expander('Bảng hệ số đầy đủ — '+label):st.dataframe(m,use_container_width=True)
    st.download_button('Tải ma trận CSV',m.to_csv().encode('utf-8-sig'),'correlation_'+label.lower()+'.csv',key='m3_matrix_csv_'+label)


def render_ranking(rank,method,eligible):
    st.subheader('Xếp hạng với is_canceled — '+method)
    z=rank.dropna(subset=['Điểm']);fig=px.bar(z.sort_values('Độ lớn'),x='Điểm',y='Thuộc tính',orientation='h',color_discrete_sequence=['#4F46E5'],hover_data=['Độ lớn','Số mẫu','Thiếu']);fig.update_xaxes(range=[-1,1] if method!='Mutual Information' else None)
    if len(z):show(fig,'m3_ranking_'+method,max(350,len(z)*27+100))
    # Keep the complete descriptive ranking, and distinguish the actual Top K order.
    valid=ranked_eligible(rank,eligible)
    positions={c:i+1 for i,c in enumerate(valid['Thuộc tính'])}
    table=rank.copy();table.insert(1,'Hạng Top K',pd.array(table['Thuộc tính'].map(positions),dtype='Int64'))
    st.dataframe(table,hide_index=True,use_container_width=True,column_config={'Điểm':st.column_config.NumberColumn(format='%.4f'),'Độ lớn':st.column_config.NumberColumn(format='%.4f')})
    st.caption(f'{len(valid)} thuộc tính đủ điều kiện Top K. Hạng Top K bỏ qua thuộc tính không đủ điều kiện hoặc chưa có điểm; chọn K tại Menu 04.')
    st.download_button('Tải bảng xếp hạng CSV',table.to_csv(index=False).encode('utf-8-sig'),'feature_ranking_'+method.lower().replace(' ','_')+'.csv',key='m3_rank_csv_'+method)


def render():
    st.title('03. Phân tích thuộc tính')
    st.caption('Feature Analysis & Selection')
    src=source_selector(key='m3_source',analysis=True)
    if not src:return
    df,cfg,actions,source,token,pair=src
    mode=source.get('experiment_mode','standard');features=candidates(df,mode)
    if source.get('representation')=='direct_csv':st.caption('Top K xếp hạng theo thuộc tính gốc trên Fit, sau đó ánh xạ sang cột CSV thực tế. Không coi từng danh mục One-Hot là một thuộc tính gốc.')
    if source.get('variant'):st.caption('Phân tích theo thuộc tính gốc của CSV đã biến đổi, trước One-Hot; xếp hạng chỉ trên Fit để Top K và Feature Importance giữ ý nghĩa nghiệp vụ.')
    if not features:st.error('Không có thuộc tính phù hợp.');return
    a,b,c=st.columns(3);a.metric('Bản ghi',f'{len(df):,}');b.metric('Ứng viên đầu vào',len(features));c.metric('Nhãn mục tiêu',TARGET)
    st.caption('Không phân tích các cột định danh, nhãn mục tiêu như thuộc tính đầu vào hoặc hai cột rò rỉ trực tiếp. Chế độ chính thức còn loại khỏi danh sách phân tích các thuộc tính chưa xác minh thời điểm ghi nhận.')
    direct=source.get('representation')=='direct_csv';sp=source.get('split_settings',{});suffix='_'+token if direct else ''
    with st.expander('Cấu hình phân chia (dùng chung Menu 04)',expanded=False):
        if direct:st.caption('Bộ chia cố định theo CSV đã xuất. Đổi bộ chia tại Menu 02 bằng CSV mới.')
        a,b,c=st.columns(3);test=a.slider('Testing (%)',10,40,sp.get('test',20),5,key='m3_test'+suffix,disabled=direct);val=b.slider('Validation trong Training (%)',10,40,sp.get('val',20),5,key='m3_val'+suffix,disabled=direct);seed=c.number_input('Random State',0,2147483647,sp.get('seed',42),1,key='m3_seed'+suffix,disabled=direct)
        grouped=st.radio('Phương pháp chia',['Theo nhóm nghiệp vụ (khuyến nghị)','Ngẫu nhiên phân tầng theo nhãn'],index=0 if sp.get('grouped',True) else 1,key='m3_group'+suffix,disabled=direct).startswith('Theo nhóm')
        scope,count=st.columns([2,1]);limit=None
        if scope.radio('Phạm vi số dòng',[False,True],format_func=lambda v:'Nhập số dòng' if v else 'Toàn bộ dữ liệu',index=int(sp.get('limit') is not None),horizontal=True,key='m3_sample'+suffix,disabled=direct):
            limit=count.number_input('Số dòng mẫu',min_value=min(100,len(df)),max_value=len(df),value=sp.get('limit') or min(10000,len(df)),step=1,key='m3_limit_'+token,disabled=direct)
    settings={'test':test,'val':val,'seed':int(seed),'grouped':grouped,'limit':limit}
    sig=ranking_signature(df,source,token,settings,'Pearson',features)
    if st.button('Phân tích thuộc tính',type='primary',key='m3_analyze'):
        st.session_state.pop('m3_analyses',None)
        try:
            with st.spinner('Đang tính hai ma trận và ba bảng xếp hạng trên Fit...'):
                st.session_state['m3_analyses']=analyze_all(df,source,token,pair,settings,features)
        except Exception as ex:st.error(str(ex))
    results=st.session_state.get('m3_analyses',{})
    if all(m in results for m in METHODS) and results['Pearson']['sig']==sig:
        ids=results['Pearson']['ids'];st.caption(f"Fit: {len(ids['fit']):,} · Validation: {len(ids['validation']):,} · Testing: {len(ids['test']):,}. Chỉ Fit được dùng để tính điểm. CSV không bị sửa.")
        st.markdown('**03.2. Ma trận tương quan**')
        for method in ('Pearson','Spearman'):
            render_matrix(results[method]['matrix'],method)
        st.markdown('**03.3. Xếp hạng thuộc tính (Feature Ranking)**')
        eligible=training_candidates(df,mode)
        for method in METHODS:
            render_ranking(results[method]['ranking'],method,eligible)
        st.caption('MI không âm, đơn vị nat. Biến danh mục, nhị phân, số đếm và thời gian dạng rời rạc được xử lý như biến rời rạc; ADR được ước lượng như biến liên tục. Giá trị thiếu ở biến rời rạc là một nhóm riêng; ADR thiếu được điền bằng trung vị trên tập Fit. Không cộng gộp MI với hệ số tương quan. Điểm thấp không đồng nghĩa vô ích.')
        st.success('Đã có đủ bảng xếp hạng. Menu 04 tự dùng kết quả nếu nguồn và bộ chia khớp; không cần chọn hay chuyển từng thuộc tính.')
    else:st.info('Nhấn Phân tích thuộc tính để tính từ nguồn và cấu hình hiện tại.')
    with st.expander('Danh sách lựa chọn đã lưu (lịch sử cũ)'):
        plans=list_plans();byid={x['selection_id']:x for x in plans}
        if not plans:st.caption('Chưa có cấu hình.')
        else:
            rid=st.selectbox('Cấu hình',list(byid),format_func=lambda k:f"{k} · {byid[k]['source_label']} · {byid[k]['method']} · {len(byid[k]['features'])} thuộc tính",key='m3_archive')
            st.write(', '.join(byid[rid]['features']))
            st.caption('Lịch sử được giữ nguyên để đối chiếu. Huấn luyện hiện sử dụng Top K hoặc Toàn bộ tại Menu 04.')
    with st.expander('Cơ sở phương pháp và tài liệu'):
        st.markdown('[pandas.DataFrame.corr](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html) · [scikit-learn mutual_info_classif](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html) · [Common pitfalls – Data leakage](https://scikit-learn.org/stable/common_pitfalls.html)')
        st.caption('Pearson/Spearman dùng trị tuyệt đối để xếp hạng, giữ dấu trong bảng; MI ước lượng thông tin giữa X và y. MI rời rạc có thể thiên lệch về biến nhiều giá trị (ví dụ mã đại lý, lead_time). Phân tích là thống kê trên thuộc tính gốc, không phải Feature Importance của mô hình. Không học trên Validation/Testing.')
