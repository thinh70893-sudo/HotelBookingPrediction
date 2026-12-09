"""Read saved reports without training or recomputing metrics."""
import pandas as pd
import plotly.express as px
import streamlit as st
from services.comparison_service import list_comparisons
from services.comparison_history_service import read_archive,read_paired,delete_comparison,PARTS
from components.model_visualization import chart,table
from components.comparison_charts import score_chart,matrix_chart,generalization_chart,gap_chart,performance_chart
from components.evaluation_results import display_figure
from core.comparison.evaluation_charts import importance_figure
from core.comparison.metrics_comparison import METRICS
from views.training_history import paged


def render_history():
    st.subheader('Lịch sử so sánh')
    if 'm6_history_notice' in st.session_state:st.success(st.session_state.pop('m6_history_notice'))
    records=list_comparisons()
    if not records:st.info('Chưa có kết quả so sánh đã lưu.');return
    byid={x['comparison_id']:x for x in records}
    st.caption(f'{len(records)} báo cáo đã lưu')
    st.dataframe(pd.DataFrame(records).reindex(columns=['name','saved_at','status','criterion','comparison_id']),hide_index=True,use_container_width=True,column_config={'name':'Tên','saved_at':'Thời gian','status':'Trạng thái','criterion':'Tiêu chí','comparison_id':'Mã'})
    cid=st.selectbox('Chọn lần so sánh',list(byid),format_func=lambda k:f"{byid[k]['name']} · {k}",key='m6_history_pick')
    a,b,_=st.columns([1,1,2])
    if a.button('Xem kết quả',key='m6_history_view'):st.session_state['m6_history_open']=cid
    if b.button('Xóa',key='m6_history_delete'):st.session_state['m6_history_confirm']=cid
    if st.session_state.get('m6_history_confirm')==cid:
        st.warning('Xóa báo cáo so sánh? Các mô hình huấn luyện không bị xóa.')
        a,b=st.columns(2)
        if a.button('Xác nhận xóa',key='m6_history_yes'):
            try:
                delete_comparison(cid)
                for k in ('m6_history_open','m6_history_confirm'):st.session_state.pop(k,None)
                saved=st.session_state.get('m6_saved')
                if saved and saved[2]==cid:st.session_state.pop('m6_saved',None)
                st.session_state['m6_history_notice']='Đã chuyển báo cáo vào thùng rác.';st.rerun()
            except Exception as ex:st.error(str(ex))
        if b.button('Hủy',key='m6_history_no'):st.session_state.pop('m6_history_confirm',None);st.rerun()
    if st.session_state.get('m6_history_open')!=cid:return
    try:r=read_archive(cid)
    except Exception as ex:st.error(str(ex));return
    m=r['metadata'];f=r['metrics'];labels={x['run_id']:f"{i+1}. {x['algorithm']} · {x['name']}" for i,x in enumerate(r['models'])}
    st.markdown('**'+m['name']+'**');st.caption(f"{len(labels)} mô hình · {m.get('saved_at','')} · {m.get('criterion','')}")
    if m.get('notes'):st.write(m['notes'])
    if m.get('status')!='comparable':st.warning('Báo cáo nghiên cứu/tham khảo, không dùng để xác nhận Best Model.')
    section=st.selectbox('Nội dung',['Bảng kết quả','Biểu đồ','ROC Curve','Phân tích lỗi','Hiệu năng','Feature Importance & Learning Curve','Cấu hình & kết luận'],key='m6_archive_section')
    if section in ('Bảng kết quả','Biểu đồ','ROC Curve','Phân tích lỗi'):
        part=st.radio('Tập đánh giá',list(PARTS),horizontal=True,key='m6_archive_part');z=f[f['Tập']==part]
    if section=='Bảng kết quả':
        st.dataframe(z[['Mã','Tên','Thuật toán',*METRICS]],hide_index=True,use_container_width=True,column_config={k:st.column_config.NumberColumn(format='percent') for k in METRICS})
    elif section=='Biểu đồ':
        metric=st.selectbox('Chỉ số biểu đồ',['Tất cả',*METRICS],key='m6_archive_metric');chart(score_chart(f,labels,part,metric),'m6_archive_scores',max(350,len(labels)*(85 if metric=='Tất cả' else 35)+100))
        if 'gaps' in r:
            with st.expander('Tổng quát hóa'):
                metric=st.selectbox('Chỉ số',METRICS,index=3,key='m6_archive_gap');chart(generalization_chart(f,labels,metric),'m6_archive_generalization');chart(gap_chart(r['gaps'],labels,metric),'m6_archive_gaps');table(r['gaps'],'m6_archive_gap_table')
    elif section=='ROC Curve':
        if r['roc_reference'].get(part,m.get('status')!='comparable'):st.warning('ROC chỉ để tham khảo nếu tập đánh giá không đồng nhất.')
        if part in r['roc']:display_figure(r['roc'][part],'m6_archive_roc')
        else:st.info('Báo cáo không có hình ROC đã lưu (báo cáo cũ hoặc thiếu điểm liên tục).')
        if 'auc' in r:table(r['auc'][r['auc']['Tập']==PARTS[part]],'m6_archive_auc')
    elif section=='Phân tích lỗi':
        rid=st.selectbox('Mô hình',list(labels),format_func=labels.get,key='m6_archive_error_model');row=z[z['Mã']==rid].iloc[0]
        norm=st.checkbox('Tỷ lệ theo lớp thực tế',key='m6_archive_norm');chart(matrix_chart(row,norm,int(z[['TN','FP','FN','TP']].max().max()),labels[rid]),'m6_archive_cm',340)
        t=z[['Mã','Tên','FP','FN','TN','TP']].copy();t['Tổng sai']=t.FP+t.FN;table(t,'m6_archive_error_table')
        with st.expander('Đối chiếu từng bản ghi'):
            p=st.radio('Tập',['test','validation'],key='m6_archive_pair');pair=read_paired(cid,p,research=bool(r['research']))
            if pair is not None:paged(pair,'m6_archive_pair_'+p)
            else:st.caption('Không có kết quả ghép bản ghi đã lưu.')
            if 'pairwise' in r:table(r['pairwise'],'m6_archive_pairwise')
    elif section=='Hiệu năng':
        if 'performance' in r:
            pf=r['performance'];table(pf,'m6_archive_performance');metric=st.selectbox('Đại lượng',[c for c in pf if c not in ('Mã','Tên')],key='m6_archive_perf');chart(performance_chart(pf,labels,metric),'m6_archive_perf_chart')
        if 'latency' in r:table(r['latency'],'m6_archive_latency')
    elif section=='Feature Importance & Learning Curve':
        if 'importance' in r:
            info=r['importance_info'];st.caption(f"Feature Importance · {labels.get(info.get('run_id'),info.get('run_id',''))}");display_figure(importance_figure(r['importance'],labels.get(info.get('run_id'),'Mô hình')),'m6_archive_pi');table(r['importance'],'m6_archive_pi_table')
        if 'learning' in r:
            z=r['learning'];chart(px.line(z.melt(id_vars='Số mẫu Fit',value_vars=['Fit F1','Validation F1'],var_name='Tập',value_name='F1'),x='Số mẫu Fit',y='F1',color='Tập',markers=True,range_y=[0,1]),'m6_archive_learning');table(z,'m6_archive_learning_table')
        if 'importance' not in r and 'learning' not in r:st.info('Chưa lưu kết quả phân tích tùy chọn trong báo cáo này.')
    else:
        rec=r['recommendation'];winners=rec.get('recommended_run_ids',[])
        if winners:st.write('**Đề xuất đã lưu:** '+', '.join(labels.get(k,k) for k in winners))
        if not r['ranking'].empty:table(r['ranking'],'m6_archive_rank')
        for k,title in [('research_delta','Chênh lệch A/B'),('research_counts','Đối chiếu A/B'),('configuration','Cấu hình')]:
            if k in r:
                with st.expander(title):table(r[k],'m6_archive_'+k)
        with st.expander('Điều kiện so sánh'):table(r['checks'],'m6_archive_checks')
        st.caption('Best Model chính thức được xác nhận riêng trong tab Best Model.')
