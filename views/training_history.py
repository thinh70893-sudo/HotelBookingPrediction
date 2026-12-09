"""Menu 05: inspect saved experiments without fitting again."""
import json,math
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from services.history_service import catalog,read_run,integrity,update_display,trash_run
from components.model_visualization import chart,table

METRICS=['Accuracy','Precision','Recall','F1-score']
def dump(obj):return json.dumps(obj,ensure_ascii=False,indent=2,default=str)

def paged(df,key):
    a,b=st.columns(2);size=a.selectbox('Dòng / trang',[100,500,1000],key=key+'_size');pages=max(1,math.ceil(len(df)/size));page=b.number_input('Trang',1,pages,1,key=f'{key}_{size}_{pages}');st.caption(f'{len(df):,} bản ghi · Trang {page}/{pages}');st.dataframe(df.iloc[(page-1)*size:page*size],hide_index=True,use_container_width=True);st.download_button('Tải toàn bộ bảng đang lọc',df.to_csv(index=False).encode('utf-8-sig'),file_name=key+'.csv',key=key+'_download')

def evaluate_view(run,key):
    st.caption('Training và Testing: mô hình cuối. Validation: mô hình fit trên phần Fit trong Training, dùng để lựa chọn; không dùng Testing để tối ưu.')
    kind=st.radio('Tập đánh giá',['Testing','Validation','Training'],horizontal=True,key=key+'_part');r=run['metrics'][kind]
    for c,k in zip(st.columns(4),METRICS):c.metric(k,f'{r[k]:.2%}')
    with st.expander('Ma trận nhầm lẫn, công thức và phân tích chi tiết'):
        cm=np.array(r['Confusion Matrix']);tn,fp,fn,tp=cm.ravel();a,b=st.columns(2)
        with a:chart(px.imshow(cm,text_auto=True,x=['Không hủy (0)','Hủy (1)'],y=['Không hủy (0)','Hủy (1)'],labels={'x':'Dự đoán','y':'Thực tế','color':'Số mẫu'},color_continuous_scale='Blues',title='Confusion Matrix — '+kind),key+'_cm')
        with b:
            st.dataframe(pd.DataFrame({'TN':[tn],'FP':[fp],'FN':[fn],'TP':[tp]}),hide_index=True,use_container_width=True);st.latex(r'Accuracy=\frac{TP+TN}{N}');st.write(f'({tp}+{tn})/{cm.sum()} = {r["Accuracy"]:.6f}');st.latex(r'Precision=\frac{TP}{TP+FP},\ Recall=\frac{TP}{TP+FN}');st.write(f'{tp}/{tp+fp} = {r["Precision"]:.6f}; {tp}/{tp+fn} = {r["Recall"]:.6f}');st.latex(r'F_1=\frac{2TP}{2TP+FP+FN}');st.write(f'{2*tp}/{2*tp+fp+fn} = {r["F1-score"]:.6f}');st.caption('Lớp dương = 1; mẫu số 0 quy ước trả về 0.')
        report=pd.DataFrame(r['classification_report']).T.drop(index='accuracy',errors='ignore').rename_axis('Lớp').reset_index();table(report,key+'_report');f=pd.DataFrame([{'Tập':k,**{n:v[n] for n in METRICS}} for k,v in run['metrics'].items()]);chart(px.bar(f.melt(id_vars='Tập',var_name='Chỉ số',value_name='Giá trị'),x='Chỉ số',y='Giá trị',color='Tập',barmode='group',range_y=[0,1],title='Các tập đánh giá đã lưu'),key+'_metrics');table(f,key+'_summary');st.download_button('Tải toàn bộ chỉ số JSON',dump(run['metrics']),file_name='metrics.json',key=key+'_json')

def render():
    st.title('05. Lịch sử huấn luyện');st.caption('Training History')
    rows=catalog();valid=[r for r in rows if r['status']=='OK'];a,b=st.columns(2);a.metric('Lần huấn luyện đã lưu',len(rows));b.metric('Thuật toán',len({r['algorithm'] for r in valid}))
    if st.session_state.get('m5_notice'):st.success(st.session_state.pop('m5_notice'))
    if not rows:
        st.info('Chưa có lần huấn luyện. Hãy lưu mô hình tại Menu 04.')
        if st.button('Đến Menu 04'):st.session_state['menu_index']=3;st.rerun()
        return
    a,b,c=st.columns([2,1,1]);q=a.text_input('Tìm tên hoặc mã',key='m5_search');alg=b.selectbox('Thuật toán',['Tất cả']+sorted({r['algorithm'] for r in valid}),key='m5_alg');source=c.selectbox('Nguồn CSV',['Tất cả']+sorted({str(r.get('dataset_type') or 'Cũ') for r in valid}),key='m5_source')
    filtered=[r for r in rows if q.casefold() in (str(r.get('name',''))+' '+r['run_id']).casefold() and (alg=='Tất cả' or r.get('algorithm')==alg) and (source=='Tất cả' or str(r.get('dataset_type') or 'Cũ')==source)]
    st.subheader('Danh sách huấn luyện đã lưu')
    f=pd.DataFrame(filtered);cols={'run_id':'Mã lần chạy','name':'Tên','algorithm':'Thuật toán','source':'Tên CSV','dataset_type':'Biến đổi','input_columns':'Cột vào mô hình','saved_at':'Thời điểm lưu','validation_f1':'F1 Validation','status':'Trạng thái'}
    if not filtered:st.info('Không có lần chạy phù hợp.');return
    st.dataframe(f.reindex(columns=list(cols)).rename(columns=cols),hide_index=True,use_container_width=True,column_config={'F1 Validation':st.column_config.NumberColumn(format='percent')})
    options=[r['run_id'] for r in filtered];byid={r['run_id']:r for r in filtered}
    if st.session_state.get('m5_pick') not in options:st.session_state['m5_pick']=options[0]
    rid=st.selectbox('Chọn lần huấn luyện để xem / xóa',options,key='m5_pick',format_func=lambda r:f"{byid[r].get('name')} · {r}");key='m5_'+rid
    from services.best_model_service import active_model
    try:active=active_model();protected=bool(active and active.get('run_id')==rid)
    except Exception as ex:protected=True;st.warning('Không đọc được Best Model: '+str(ex))
    if protected:st.caption('Mô hình chính thức được bảo vệ. Xác nhận mô hình khác tại Menu 06 trước khi xóa.')
    else:
        with st.expander('Xóa lần huấn luyện đang chọn'):
            st.caption('Chuyển vào .trash; các báo cáo liên quan có thể không còn đủ điều kiện kiểm chứng.')
            confirmed=st.checkbox('Xác nhận xóa '+rid,key=key+'_delete_confirm')
            if st.button('Xóa lần huấn luyện',disabled=not confirmed,key=key+'_delete'):
                try:
                    trash_run(rid)
                    for k in ('m5_pipeline','m6_result','m6_saved','m7_context','m7_candidate','m7_importance','m7_df'):st.session_state.pop(k,None)
                    st.session_state['m5_notice']='Đã chuyển '+rid+' vào thùng rác.';st.rerun()
                except Exception as ex:st.error(str(ex))
    with st.expander('Xuất danh sách lịch sử'):st.download_button('Tải CSV',f.to_csv(index=False).encode('utf-8-sig'),file_name='training_history.csv')
    try:run=read_run(rid);m=run['metadata']
    except Exception as ex:st.error(f'Không đọc được lần lưu: {ex}');return
    st.divider();st.subheader(m['name']);st.caption(f"{m['algorithm']} · {m['saved_at']} · {rid}")
    if m.get('leakage_features'):st.warning('Chỉ nghiên cứu Data Leakage; không sử dụng dự đoán thực tế.')
    a,b=st.columns(2)
    if a.button('Thêm vào so sánh',key=key+'_compare'):st.session_state['m6_pending']=[rid];st.session_state['menu_index']=5;st.rerun()
    section=st.radio('Chi tiết',['Kết quả','Cấu hình'],horizontal=True,key=key+'_v4_section')
    if section=='Kết quả':
        evaluate_view(run,key)
        with st.expander('Dự đoán đã lưu theo từng bản ghi'):
            part=st.selectbox('Tập',['test','train','validation'],format_func=lambda x:{'test':'Testing','train':'Training','validation':'Validation'}[x],key=key+'_predpart');p=run['predictions'].query('partition == @part').copy();p['Kết quả']=np.select([(p.y_true==0)&(p.y_pred==0),(p.y_true==0)&(p.y_pred==1),(p.y_true==1)&(p.y_pred==0),(p.y_true==1)&(p.y_pred==1)],['TN','FP','FN','TP'],default='Không hợp lệ');flt=st.multiselect('Loại kết quả',['TN','FP','FN','TP'],default=['TN','FP','FN','TP'],key=key+'_filter');p=p[p['Kết quả'].isin(flt)];q=st.text_input('Tìm STT dòng gốc',key=key+'_row');
            if q.strip():p=p[p.row_id.astype(str).str.contains(q.strip(),regex=False)]
            paged(p,key+'_pred_'+part)
    elif section=='Cấu hình':
        table(pd.DataFrame([{'Tham số':k,'Giá trị':str(v)} for k,v in m['parameters'].items()]),key+'_params');st.write('Phiên bản thư viện',m['versions']);st.write('Thời gian (giây)',m['timing_seconds']);st.write('Ghi chú:',m.get('notes',''))
        if m.get('warnings'):st.warning('\n'.join(m['warnings']))
        with st.expander('Dữ liệu, thuộc tính và Pipeline'):
            st.json(m['source']);
            if m.get('direct_training'):st.json(m['direct_training'],expanded=False)
            st.write('Lựa chọn thuộc tính',m.get('feature_selection','Không dùng cấu hình Menu 03'));st.write('Phân chia',m['split']);st.code(m['dataset_hash'],language='text');st.json(m['split_hashes']);table(pd.DataFrame({'Thuộc tính':m['features']}),key+'_features');st.dataframe(pd.DataFrame(m['preprocessing']),hide_index=True,use_container_width=True);st.json(m.get('fixed_actions',[]));st.caption('Chỉ số dòng trong NPZ bắt đầu từ 0; STT trong CSV dự đoán bắt đầu từ 1.')
        with st.expander('Kiểm chứng, đổi tên và xuất cấu hình'):
            st.subheader('Kiểm chứng kết quả đã lưu');
            if st.button('Đối chiếu STT, hash và tính lại chỉ số từ nhãn đã lưu',key=key+'_verify'):
                try:st.session_state[key+'_checks']=integrity(run)
                except Exception as ex:st.error(str(ex))
            if key+'_checks' in st.session_state:st.dataframe(st.session_state[key+'_checks'],hide_index=True,use_container_width=True);st.caption('Kiểm tra tính nhất quán nội bộ, không chứng minh mô hình không có rò rỉ hoặc file chưa từng bị sửa.')
            with st.form(key+'_edit'):
                name=st.text_input('Tên hiển thị',m['name']);notes=st.text_area('Ghi chú',m.get('notes',''))
                if st.form_submit_button('Lưu tên và ghi chú'):
                    try:update_display(rid,name,notes);st.rerun()
                    except Exception as ex:st.error(str(ex))
            st.download_button('Xuất cấu hình lần chạy (JSON)',dump(m),file_name=rid+'_config.json',key=key+'_config');st.download_button('Xuất kết quả đánh giá (JSON)',dump(run['metrics']),file_name=rid+'_metrics.json',key=key+'_metrics');
            if st.button('Sao chép cấu hình sang Menu 04',key=key+'_copy'):
                labels={'official':'Chính thức · Clean 34','cleaning_clean':'Làm sạch B · Clean 34','cleaning_raw':'Làm sạch A · Raw','leakage_a':'Leakage A · Clean 36 (chỉ nghiên cứu)','leakage_b':'Leakage B · Clean 34'}
                mode=m.get('experiment_mode','standard');folder=m.get('source',{}).get('folder')
                if m.get('source',{}).get('kind')=='single' and folder:
                    st.session_state['m4_source_v2']=('Leakage A · ' if mode=='leakage_a' else '')+m['source']['name']+' · '+folder
                elif m.get('source',{}).get('kind') in ('encoded','scaled','encoded_scaled') and folder:
                    from services.transform_export_service import LABELS
                    st.session_state['m4_source_v2']=LABELS[m['source']['kind']]+' · '+folder
                elif mode=='standard' and m.get('source',{}).get('kind')=='clean36' and folder:st.session_state['m4_source_v2']='Clean 36 · không dùng Leakage · '+folder
                elif mode in labels and folder:st.session_state['m4_source_v2']=labels[mode]+' · '+folder
                st.session_state.pop('m3_applied',None);st.session_state['m4_copy_pending']=m;st.session_state['menu_index']=3;st.rerun()
