"""Shared UI for quantitative model evaluation, not algorithm diagrams."""
import streamlit as st
import plotly.express as px
from core.comparison.evaluation_charts import roc_figure,importance_figure
from core.selection.analysis import importance,transformed_importance
from core.comparison.diagnostics import learning_curve_saved


def display_figure(fig,key):
    st.plotly_chart(fig,use_container_width=True,key=key,config={'displaylogo':False,'toImageButtonOptions':{'format':'png','filename':key,'scale':2}})


def render_roc(entries,part,key,reference=False):
    fig,summary,points=roc_figure(entries,part)
    if reference:st.warning('Các đường ROC chỉ để tham khảo nếu điều kiện đối chiếu không đồng nhất. Không dùng để xếp hạng Best Model.')
    if not points.empty:
        display_figure(fig,key+'_chart')
        st.download_button('Tải tọa độ ROC (CSV)',points.to_csv(index=False).encode('utf-8-sig'),key+'_points.csv',key=key+'_csv')
    else:st.info('Không có điểm dự đoán liên tục hợp lệ để vẽ ROC.')
    st.dataframe(summary,hide_index=True,use_container_width=True,column_config={'ROC-AUC':st.column_config.NumberColumn(format='%.4f')})
    st.caption('Lớp dương = Hủy (1). Dùng xác suất hoặc decision score đã lưu; không dùng nhãn 0/1 để thay thế. AUC càng cao thì khả năng phân biệt thường càng tốt. Lần chạy cũ thiếu điểm liên tục cần huấn luyện lại nếu muốn ROC.')


def render_importance(run,label,load_inputs,key,token,enabled=True):
    direct=bool(run['metadata'].get('direct_training'))
    st.caption('Đo mức giảm F1 trên cột thực tế sau biến đổi; hoán vị đồng thời các cột của cùng thuộc tính gốc. Chỉ dùng để phân tích sau huấn luyện.' if direct else 'Đo mức giảm F1 khi hoán vị từng thuộc tính gốc trên mẫu Testing của mô hình cuối. Chỉ phân tích hậu kiểm, không dùng để chọn lại thuộc tính, điều chỉnh mô hình hoặc xếp hạng Best Model.')
    st.latex(r'I_j=S_{original}-\frac{1}{R}\sum_{r=1}^{R}S_{j,r}')
    a,b=st.columns(2);n=a.number_input('Giới hạn mẫu Testing',10,5000,1000,10,key=key+'_n');reps=b.number_input('Số lần hoán vị',2,10,3,key=key+'_reps')
    signature=(token,int(n),int(reps));state=key+'_result'
    if st.button('Tính Feature Importance',key=key+'_compute',disabled=not enabled):
        st.session_state.pop(state,None)
        try:
            with st.spinner('Đang hoán vị thuộc tính và đánh giá Pipeline đã huấn luyện...'):
                pipe,df=load_inputs();result=importance(run,pipe,df,int(n),int(reps));st.session_state[state]=(signature,result)
        except Exception as ex:st.error(str(ex))
    item=st.session_state.get(state)
    if item and item[0]==signature:
        f,info=item[1];st.caption(f"Testing: {info['sample_n']:,} mẫu · {info['repeats']} lần hoán vị · F1 ban đầu = {info['original_f1']:.4f} · Seed = {info['seed']}")
        display_figure(importance_figure(f,label),key+'_chart');st.dataframe(f,hide_index=True,use_container_width=True)
        st.download_button('Tải Feature Importance (CSV)',f.to_csv(index=False).encode('utf-8-sig'),key+'_importance.csv',key=key+'_csv')
        st.caption('Thanh sai số là độ lệch chuẩn giữa các lần hoán vị, không phải khoảng tin cậy. Điểm âm có thể xảy ra; thuộc tính tương quan có thể chia sẻ thông tin. Không suy luận nhân quả.')

    if direct:
        with st.expander('Chi tiết mức độ quan trọng của từng cột sau biến đổi (tùy chọn)'):
            st.caption('Tính trên dữ liệu số thực tế của mô hình. Hoán vị riêng cột One-Hot có thể tạo tổ hợp không hợp lệ; chỉ dùng chẩn đoán, không dùng thay bảng nhóm thuộc tính gốc. Nhiều cột có thể mất thời gian.')
            state2=key+'_columns_result'
            if st.button('Tính mức độ quan trọng từng cột',key=key+'_columns_compute',disabled=not enabled):
                st.session_state.pop(state2,None)
                try:
                    with st.spinner('Đang tính mức giảm F1 từng cột...'):
                        pipe,df=load_inputs();st.session_state[state2]=(signature,transformed_importance(run,pipe,df,int(n),int(reps),grouped=False))
                except Exception as ex:st.error(str(ex))
            detail=st.session_state.get(state2)
            if detail and detail[0]==signature:
                f,info=detail[1];st.caption(f"{len(f):,} cột thực tế · Testing {info['sample_n']:,} mẫu · F1 ban đầu {info['original_f1']:.4f}")
                st.dataframe(f,hide_index=True,use_container_width=True)
                st.download_button('Tải mức độ quan trọng từng cột (CSV)',f.to_csv(index=False).encode('utf-8-sig'),key+'_columns.csv',key=key+'_columns_download')


def render_learning(run,load_inputs,key,token):
    st.caption('Tùy chọn: huấn luyện các bản sao trên các kích thước Fit, đánh giá cùng Validation. Giữ cố định tập thuộc tính đã chọn; không dùng Testing. Không thay đổi mô hình gốc.')
    if st.button('Tính Learning Curve',key=key+'_compute'):
        st.session_state.pop(key+'_result',None)
        try:
            with st.spinner('Đang huấn luyện bản sao...'):
                pipe,df=load_inputs();st.session_state[key+'_result']=(token,learning_curve_saved(run,pipe,df))
        except Exception as ex:st.error(str(ex))
    item=st.session_state.get(key+'_result')
    if item and item[0]==token:
        f=item[1];fig=px.line(f.melt(id_vars='Số mẫu Fit',var_name='Tập',value_name='F1'),x='Số mẫu Fit',y='F1',color='Tập',markers=True,range_y=[0,1],title='Learning Curve — F1-score',template='plotly_white');display_figure(fig,key+'_chart');st.dataframe(f,hide_index=True,use_container_width=True)
        st.caption('Khoảng cách Fit/Validation chỉ gợi ý quá khớp hoặc thiếu khớp, không tự động kết luận.')
