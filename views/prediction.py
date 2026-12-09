"""Menu 08: inference, explanations, batch evaluation and opt-in history."""
import hashlib,io
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.prediction.engine import csv_input,validate,predict,transformed,evaluation,overlap
from core.training.engine import TARGET
from services.history_service import catalog
from services.best_model_service import active_model
from services.prediction_service import open_model,save_prediction,history,read_prediction,trash_prediction,recover_source,verify_saved_partition
from components.prediction_form import combined_schema,manual_form
from components.model_visualization import chart,table,render_model


def history_view():
    st.subheader('Lịch sử dự đoán')
    rows=history();q=st.text_input('Tìm theo mã dự đoán hoặc mô hình',key='m8_hist_q');rows=[r for r in rows if q.lower() in str(r).lower()]
    if not rows:st.info('Chưa có lần dự đoán đã lưu phù hợp.');return
    st.caption(f'{len(rows):,} lần dự đoán đã lưu')
    cols=['prediction_id','saved_at','algorithm','mode','n','run_id']
    summary=pd.DataFrame(rows).reindex(columns=cols).rename(columns=dict(zip(cols,['Mã dự đoán','Thời gian','Thuật toán','Phương thức','Số dòng','Mô hình'])))
    st.dataframe(summary,hide_index=True,use_container_width=True,height=min(350,38+35*len(summary)))
    pid=st.selectbox('Chọn lần dự đoán',[r['prediction_id'] for r in rows],key='m8_hist_id')
    try:
        files=read_prediction(pid)
        if 'predictions.csv' not in files:raise ValueError('Thiếu CSV kết quả đã lưu.')
        left,right=st.columns([2,1]);left.download_button('Tải toàn bộ CSV kết quả',files['predictions.csv'],file_name=pid+'_predictions.csv',mime='text/csv',key='m8_h_download_'+pid)
        confirm=right.checkbox('Xác nhận xóa',key='m8_trash_ack_'+pid)
        if right.button('Xóa lịch sử',disabled=not confirm,key='m8_trash_'+pid):
            trash_prediction(pid);st.rerun()
        if st.checkbox('Xem kết quả đã lưu',key='m8_h_view_'+pid):
            st.dataframe(pd.read_csv(io.BytesIO(files['predictions.csv'])),hide_index=True,use_container_width=True)
            extra=[n for n in files if n!='predictions.csv']
            if extra:
                with st.expander('Dữ liệu đầu vào và thông tin kiểm chứng đã lưu'):
                    name=st.selectbox('Tệp chi tiết',extra,key='m8_h_detail_'+pid);raw=files[name]
                    if name.endswith('.csv'):st.dataframe(pd.read_csv(io.BytesIO(raw)),hide_index=True,use_container_width=True)
                    else:st.code(raw.decode('utf-8'),language='json')
                    st.download_button('Tải tệp chi tiết',raw,file_name=name,key='m8_h_extra_'+pid+'_'+name)
    except Exception as e:st.error(str(e))


def result_view(item,key,mode):
    run,x,p,assessment,original=item;rid=run['metadata']['run_id'];st.subheader(run['metadata']['algorithm']+' · '+rid);st.caption('SHA-256: '+run['pipeline_sha256']);st.caption('Dự đoán bằng toàn bộ Pipeline, không fit lại. Các mô hình có thể khác tập thuộc tính.')
    if len(p)==1:
        row=p.iloc[0];st.metric('Kết quả',row['Kết quả']);
        if 'P(hủy)' in p:
            prob=float(row['P(hủy)']);fig=go.Figure(go.Indicator(mode='gauge+number',value=prob*100,number={'suffix':'%'},title={'text':'Xác suất hủy ước tính'},gauge={'axis':{'range':[0,100]},'bar':{'color':'#4F46E5'}}));chart(fig,key+'_gauge',300);st.caption('Xác suất mô hình chưa chắc đã được hiệu chỉnh; nhãn lấy từ predict(), không tự đổi ngưỡng.')
            probs=pd.DataFrame({'Lớp':['Không hủy (0)','Hủy (1)'],'Xác suất':[float(row['P(không hủy)']),prob]});fig=px.bar(probs,x='Lớp',y='Xác suất',color='Lớp',color_discrete_sequence=['#0D9488','#EA580C'],title='Xác suất hai lớp');fig.update_yaxes(range=[0,1],tickformat='.0%');chart(fig,key+'_two_classes',290)
        if 'Decision Score' in p:st.metric('Decision Score',f"{row['Decision Score']:.6g}");st.caption('Điểm quyết định không phải xác suất.')
    else:
        a=p['Kết quả'].value_counts().rename_axis('Nhãn').reset_index(name='Số đơn');chart(px.bar(a,x='Nhãn',y='Số đơn',text_auto=True,title='Phân bố dự đoán'),key+'_dist')
        if 'P(hủy)' in p:chart(px.histogram(p,x='P(hủy)',nbins=20,title='Phân bố xác suất hủy ước tính'),key+'_prob')
    f=p
    if assessment is not None:
        f=p.copy();f['Nhãn thực tế']=pd.to_numeric(original[TARGET].iloc[p['STT'].to_numpy()-1]).to_numpy();f['Đúng']=f['Nhãn thực tế']==f['Nhãn dự đoán'];st.subheader('Đối chiếu nhãn thực tế');cols=st.columns(4)
        for col,k in zip(cols,['Accuracy','Precision','Recall','F1-score']):col.metric(k,f'{assessment[k]:.2%}')
        chart(px.imshow(assessment['Confusion Matrix'],x=['Không hủy (0)','Hủy (1)'],y=['Không hủy (0)','Hủy (1)'],text_auto=True,labels={'x':'Dự đoán','y':'Thực tế'},title='Confusion Matrix',color_continuous_scale='Blues'),key+'_cm');st.caption(f"Đánh giá trên {assessment['n']} dòng. "+ ("Khôi phục đúng tập Testing đã lưu; không phải tập kiểm thử mới." if mode=="Testing" else "Chỉ khảo sát, không phải đánh giá độc lập." if mode in ("Training","All") else "Chưa xác minh tính độc lập của CSV."))
        report=pd.DataFrame([{'Lớp':k,**v} for k,v in assessment['classification_report'].items() if isinstance(v,dict)]);table(report,key+'_class_report')
    st.download_button('Tải toàn bộ CSV kết quả',f.to_csv(index=False).encode('utf-8-sig'),file_name='prediction_'+rid+'.csv',mime='text/csv',key=key+'_download')
    st.dataframe(f,hide_index=True,use_container_width=True,height=min(480,38+35*len(f)));selected=st.selectbox('Chọn STT để kiểm chứng và giải thích',p['STT'].tolist(),key=key+'_row');one=x.loc[[selected-1]]
    if st.checkbox('Xem dữ liệu trước/sau biến đổi',key=key+'_trans'):
        table(one.reset_index(drop=True),key+'_raw');table(transformed(run['pipeline'],one).T.rename(columns={selected-1:'Giá trị sau biến đổi'}).rename_axis('Thuộc tính').reset_index(),key+'_transformed')
    explain=st.checkbox('Giải thích dự đoán theo thuật toán',key=key+'_explain')
    if explain:
        try:render_model(run,key+'_viz',prediction_input=one)
        except Exception as e:st.warning('Không thể tạo phần giải thích này: '+str(e))
    if assessment is not None and mode not in ('Training','Testing','All'):
        if st.button('Đối chiếu trùng vector với Training / Testing cũ',key=key+'_overlap'):
            from views.best_model import candidates
            try:
                with st.spinner('Đối chiếu đúng phiên bản dữ liệu...'):st.session_state[key+'_overlap_value']=overlap(run,run['pipeline'],x,candidates(run))
            except Exception as e:st.error(str(e))
        if key+'_overlap_value' in st.session_state:st.json(st.session_state[key+'_overlap_value'])
    if st.checkbox('Đồng ý lưu các thuộc tính đầu vào và kết quả dự đoán vào máy này',key=key+'_save_ack') and st.button('Lưu lịch sử dự đoán',key=key+'_save'):
        try:
            from core.prediction.explanation import explanation
            evidence=explanation(run,one) if explain else None
            st.success('Đã lưu '+save_prediction(run,x,f,mode,assessment,st.session_state.get(key+'_overlap_value'),explanation_result=evidence))
        except Exception as e:st.error(str(e))


def render():
    st.title('08. Kiểm chứng và ứng dụng dự đoán');st.caption('Prediction & Application · Sử dụng Pipeline đã lưu, không huấn luyện lại.')
    section=st.radio('Khu vực',['Kiểm chứng','Dự đoán mới','Lịch sử'],horizontal=True,key='m8_section',label_visibility='collapsed')
    if section=='Lịch sử':history_view();return
    if section=='Kiểm chứng':
        mode=st.radio('Nguồn kiểm chứng',['Testing','Training','All','Đánh giá CSV có nhãn'],horizontal=True,key='m8_verify_mode')
        st.caption('Testing: tái kiểm chứng đúng tập đã lưu; Training/All chỉ tham khảo. CSV có nhãn chưa mặc định độc lập.')
    else:
        mode=st.radio('Phương thức dự đoán',['Một đơn đặt phòng','Dự đoán CSV'],horizontal=True,key='m8_new_mode')
    source=st.radio('Nguồn mô hình',['Best Model','Chọn một mô hình','Nhiều mô hình'],horizontal=True,key='m8_source');available={r['run_id']:r for r in catalog() if r['status']=='OK' and r.get('deployment_eligible')}
    try:
        if source=='Best Model':
            active=active_model()
            if not active:
                st.warning('Chưa có Best Model. Xác nhận ở Menu 06 hoặc chọn mô hình thực nghiệm.');return
            ids=[active['run_id']];selection=active['selection_id'];st.success(f"{active['algorithm']} · {ids[0]}")
        else:
            selection=None
            if not available:st.info('Chưa có mô hình đã lưu từ Menu 04.');return
            fmt=lambda r:f"{available[r]['name']} · {available[r]['algorithm']} · {r}"
            ids=[st.selectbox('Mô hình',list(available),format_func=fmt,key='m8_single')] if source=='Chọn một mô hình' else st.multiselect('Mô hình',list(available),format_func=fmt,key='m8_multi')
            if not ids or (source=='Nhiều mô hình' and len(ids)<2):st.info('Chọn ít nhất hai mô hình.');return
            st.caption('Chế độ thực nghiệm, không thay đổi Best Model.')
        signature=(source,tuple(ids),selection)
        trusted=st.checkbox('Tôi tin cậy mô hình Joblib trong kho nội bộ',key='m8_trust')
        if not trusted:return
        if st.button('Nạp toàn bộ Pipeline',key='m8_load',type='primary'):
            st.session_state.pop('m8_historical',None);st.session_state.pop('m8_loaded',None);st.session_state.pop('m8_result',None);st.session_state.pop('m8_preview',None)
            with st.spinner('Nạp và kiểm tra mô hình...'):runs=[open_model(None if source=='Best Model' else rid) for rid in ids]
            st.session_state['m8_loaded']=(signature,runs)
        loaded=st.session_state.get('m8_loaded')
        if not loaded or loaded[0]!=signature:st.info('Nhấn nạp Pipeline để bắt đầu.');return
        runs=loaded[1];fields=combined_schema(runs);key='m8_'+hashlib.sha256(repr(signature).encode()).hexdigest()[:12]+'_'+mode
        if mode in ('Training','Testing','All'):
            historical_view(runs,signature,mode,key,source,ids,selection);return
        st.caption(f'{len(runs)} Pipeline · {len(fields)} thuộc tính đầu vào hợp nhất');risky=[c for c,r in fields.items() if r['requires_time_review'] or r['description'].startswith('Không có trong')];time_ack=True
        if risky:
            st.warning('Cần có thông tin tại đúng thời điểm dự đoán: '+', '.join(risky));time_ack=st.checkbox('Tôi xác nhận các giá trị này đã biết tại thời điểm dự đoán, không dùng dữ liệu tương lai',key=key+'_time')
        with st.expander('Thông tin mô hình và thuộc tính'):
            for run in runs:
                m=run['metadata'];st.write(m['algorithm']+' · '+m['run_id']);st.caption(str(m.get('source',{}).get('name','')));st.write(', '.join(m['features']))
        st.subheader('Nhập thông tin đặt phòng')
        if mode=='Một đơn đặt phòng':frame=manual_form(fields,key+'_form_')
        else:
            template=pd.DataFrame(columns=list(fields)+([TARGET] if mode=='Đánh giá CSV có nhãn' else []));st.download_button('Tải mẫu CSV',template.to_csv(index=False).encode('utf-8-sig'),'prediction_template.csv',key=key+'_template')
            left,right=st.columns([1,3]);sep=left.selectbox('Dấu phân cách',[',',';','\t'],key=key+'_sep');upload=right.file_uploader('Nạp CSV gốc chưa biến đổi (UTF-8)',type=['csv'],key=key+'_upload')
            if upload is None:return
            frame=csv_input(upload.getvalue(),sep);st.caption(f'{len(frame):,} dòng · {len(frame.columns)} cột');st.dataframe(frame[[c for c in [*fields,TARGET] if c in frame]],hide_index=True,use_container_width=True);extra=set(frame)-set(fields)-({TARGET} if mode=='Đánh giá CSV có nhãn' else set())
            if extra:st.caption('Cột dư không sử dụng hoặc lưu: '+', '.join(sorted(extra)))
        # Signature binds results to exact input and models, even when user edits a form.
        input_hash=hashlib.sha256(frame[[c for c in [*fields,TARGET] if c in frame]].to_csv(index=False).encode()).hexdigest();token=(signature,mode,input_hash,tuple(r['pipeline_sha256'] for r in runs))
        if st.button('Kiểm tra dữ liệu',key=key+'_validate'):
            checked=[validate(frame,r['schema'],r['pipeline'],mode=='Đánh giá CSV có nhãn') for r in runs];st.session_state['m8_preview']=(token,checked);st.session_state.pop('m8_result',None)
        preview=st.session_state.get('m8_preview')
        if not preview or preview[0]!=token:return
        checked=preview[1];valid=checked[0][2].copy()
        for run,(x,issues,mask) in zip(runs,checked):
            valid &= mask;st.write(run['metadata']['algorithm']+' · '+run['metadata']['run_id']);st.caption(f'{int(mask.sum()):,}/{len(mask):,} dòng hợp lệ');
            if not issues.empty:table(issues,key+'_issues_'+run['metadata']['run_id'])
        if not valid.any():st.error('Không có dòng hợp lệ để dự đoán.');return
        allow=True
        if not valid.all():allow=st.checkbox(f'Đồng ý chỉ dự đoán {int(valid.sum()):,} dòng hợp lệ chung, bỏ qua {int((~valid).sum()):,} dòng lỗi đã hiển thị',key=key+'_skip_'+input_hash)
        warn=any(not z[1].empty and z[1]['Mức'].eq('Cảnh báo').any() for z in checked);ack=not warn or st.checkbox('Tôi đã xem cảnh báo và chấp nhận giá trị thiếu/danh mục mới nếu có',key=key+'_warn_'+input_hash)
        if st.button('Tiến hành dự đoán',key=key+'_predict',type='primary',disabled=not (allow and ack and time_ack)):
            st.session_state.pop('m8_result',None)
            # Reload from trusted registry, confirm same model and hash as the validated preview.
            fresh=[open_model(None if source=='Best Model' else rid) for rid in ids]
            if any(a['metadata']['run_id']!=b['metadata']['run_id'] or a['pipeline_sha256']!=b['pipeline_sha256'] or a['schema']!=b['schema'] for a,b in zip(fresh,runs)) or (source=='Best Model' and fresh[0]['active']['selection_id']!=selection):raise ValueError('Mô hình đã thay đổi; nạp và kiểm tra lại.')
            items=[]
            with st.spinner('Dự đoán bằng toàn bộ Pipeline...'):
                for run,(x,_,_) in zip(fresh,checked):
                    x=x.loc[valid];p=predict(run['pipeline'],x);assessment=evaluation(frame,p) if mode=='Đánh giá CSV có nhãn' else None;items.append((run,x,p,assessment,frame[[TARGET]].copy() if assessment is not None else None))
            st.session_state['m8_result']=(token,items)
        result=st.session_state.get('m8_result')
        if result and result[0]==token and allow and ack and time_ack:
            items=result[1];st.success(f'Đã dự đoán {int(valid.sum()):,} dòng bằng {len(items)} mô hình.')
            if len(items)>1:
                merged=pd.DataFrame({'STT':items[0][2]['STT']})
                for run,_,p,_,_ in items:merged[run['metadata']['run_id']]=p['Nhãn dự đoán'].to_numpy()
                table(merged,key+'_multi_result');st.caption('Đối chiếu nhãn dự đoán, không xếp hạng mô hình từ dữ liệu mới. Xác suất chưa hiệu chỉnh không trực tiếp so sánh.')
            choice=st.selectbox('Xem chi tiết mô hình',list(range(len(items))),format_func=lambda i:items[i][0]['metadata']['run_id'],key=key+'_detail');result_view(items[choice],key+'_'+str(choice)+'_'+input_hash[:12]+'_'+items[choice][0]['pipeline_sha256'][:8],mode)
    except Exception as e:st.error(str(e))


def historical_view(runs,signature,mode,key,source,ids,selection):
    st.subheader('Kiểm chứng trên dữ liệu đã lưu')
    st.caption('Khôi phục từng nguồn và STT gốc đúng với mô hình. Không chia dữ liệu lại hoặc loại bớt dòng. All là toàn bộ nguồn, gồm cả dòng không được chọn khi huấn luyện mẫu.')
    with st.expander('Thông tin mô hình và nguồn dữ liệu'):
        for run in runs:
            m=run['metadata'];st.write(m['algorithm']+' · '+m['run_id']);st.caption(str(m.get('source',{}).get('name','')));st.write(', '.join(m['features']))
    token=(signature,mode,tuple(r['pipeline_sha256'] for r in runs))
    if st.button('Thực hiện kiểm chứng',type='primary',key=key+'_verify_saved'):
        st.session_state.pop('m8_historical',None)
        fresh=[open_model(None if source=='Best Model' else rid) for rid in ids]
        if any(a['metadata']['run_id']!=b['metadata']['run_id'] or a['pipeline_sha256']!=b['pipeline_sha256'] or a['schema']!=b['schema'] for a,b in zip(fresh,runs)) or (source=='Best Model' and fresh[0]['active']['selection_id']!=selection):
            raise ValueError('Mô hình đã thay đổi; nạp Pipeline lại.')
        frames=[st.session_state.get('dataset',{}),st.session_state.get('prep_v2',{})]
        frames=[f['df'] for f in frames if f and 'df' in f]
        items=[]
        with st.spinner('Khôi phục dữ liệu và dự đoán bằng Pipeline đã lưu...'):
            for run in fresh:
                df=recover_source(run,frames)
                items.append(verify_saved_partition(run,df,mode))
                del df
        st.session_state['m8_historical']=(token,items)
    saved=st.session_state.get('m8_historical')
    if not saved or saved[0]!=token:return
    items=saved[1]
    if mode=='Testing':st.success('Đã đối chiếu đúng STT, nhãn và dự đoán Testing đã lưu. Đây là tái kiểm chứng, không phải một tập kiểm thử mới.')
    if mode=='Testing':st.caption('Khả năng tổng quát hóa chỉ có ý nghĩa nếu Testing chưa dùng để lựa chọn hoặc tinh chỉnh mô hình; không chứng minh hiệu quả trên thời gian hoặc khách sạn mới.')
    elif mode=='Training':st.info('Đã tái kiểm chứng Training; kết quả chỉ phản ánh dữ liệu đã học.')
    else:st.info('All gồm dữ liệu đã học và dữ liệu khác; chỉ dùng khảo sát, không đánh giá độc lập.')
    if len(items)>1:
        st.caption('Mỗi mô hình sử dụng nguồn và bộ chia riêng. Không gộp các dòng theo vị trí hoặc xếp hạng tại đây.')
    choice=st.selectbox('Xem chi tiết mô hình',list(range(len(items))),format_func=lambda i:items[i][0]['metadata']['run_id'],key=key+'_historical_detail')
    result_view(items[choice],key+'_'+str(choice)+'_'+items[choice][0]['pipeline_sha256'][:12],mode)
