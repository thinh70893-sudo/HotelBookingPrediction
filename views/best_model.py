"""Menu 06.5: verification, post-selection diagnostics, activation."""
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
from config.settings import ROOT, DATA_FILE
from services.comparison_service import list_comparisons
from services.best_model_service import (verified_comparison,verify_candidate,activate,active_model,selection_history,selection_reason)
from services.history_service import read_run
from core.selection.analysis import exact_frame,importance,business,optimize_threshold
from core.comparison.metrics_comparison import METRICS
from components.model_visualization import chart,table
from views.training_history import evaluate_view


def candidates(run):
    d=st.session_state.get('dataset');p=st.session_state.get('prep_v2'); frames=[]
    if d:frames.append(d['df'])
    if p and 'df' in p:frames.append(p['df'])
    source=run['metadata'].get('source',{});base=ROOT/'data'/'processed';folder=base/source.get('folder','')
    if source.get('folder') and folder.resolve().parent==base.resolve() and folder.is_dir():
        try:
            if (folder/'dataset_metadata.json').is_file():
                from services.dataset_service import load_pair
                a,b,m,cfg=load_pair(folder);frames.extend([a,b,a.drop(columns=cfg['leak_selection'])] if m.get('single_csv') else [a,b])
            else:
                from views.model_training import read_saved
                frames.append(read_saved(str(folder),tuple((f.name,f.stat().st_mtime_ns,f.stat().st_size) for f in sorted(folder.iterdir()) if f.is_file()))[0])
        except Exception:pass
    matched=exact_frame(run,frames)
    if matched is not None:return matched
    if DATA_FILE.is_file():
        try:return exact_frame(run,[pd.read_csv(DATA_FILE,low_memory=False)])
        except Exception:pass
    return None


def render_selection(cid):
    """Embedded in Menu 06, retains all existing verification and activation guards."""
    st.caption('Kiểm chứng mô hình chính thức từ báo cáo Validation đã lưu.')
    if st.button('Nạp và kiểm chứng lại xếp hạng',key='m7_load',type='primary'):
        for k in ('m7_context','m7_candidate','m7_importance','m7_df'):st.session_state.pop(k,None)
        try:
            with st.spinner('Đối chiếu dữ liệu và kết quả đã lưu...'):st.session_state['m7_context']=verified_comparison(cid)
        except Exception as ex:st.error(str(ex))
    ctx=st.session_state.get('m7_context')
    if not ctx or ctx['metadata']['comparison_id']!=cid:st.info('Nhấn nạp kết quả so sánh để tiếp tục.');return
    rec=ctx['recommendation'];rank=ctx['ranking'];st.caption(f"Tiêu chí: {rec['criterion']} · Validation. Chỉ trong các lần chạy đã chọn.")
    with st.expander('Xem xếp hạng đã kiểm chứng'):table(rank,'m7_rank_'+cid)
    winners=rec['recommended_run_ids'];rid=st.selectbox('Mô hình đứng đầu',winners,index=0 if len(winners)==1 else None,placeholder='Chọn một mô hình đồng hạng',format_func=lambda r:f"{rank.loc[rank['Mã']==r,'Tên'].iloc[0]} · {r}",key='m7_winner_'+cid)
    if len(winners)>1:st.warning('Đồng hạng: chọn rõ một ứng viên. Không dùng tập Testing để phân định các mô hình đồng hạng.')
    if rid is None:return
    trusted=st.checkbox('Tôi tin cậy các file Joblib trong kho mô hình nội bộ',key='m7_trusted_'+rid)
    if st.button('Nạp Pipeline và kiểm chứng mô hình',disabled=not trusted,key='m7_verify_'+rid):
        for k in ('m7_candidate','m7_importance','m7_df'):st.session_state.pop(k,None)
        try:
            with st.spinner('Kiểm chứng Pipeline, hash và dự đoán mẫu...'):
                ctx=verified_comparison(cid);st.session_state['m7_context']=ctx
                run=read_run(rid);df=candidates(run);examples=None if df is None else df.loc[run['ids']['test'][:10],run['metadata']['features']].copy()
                candidate=verify_candidate(ctx,rid,recovered_examples=examples);st.session_state['m7_candidate']=(cid,rid,candidate);st.session_state['m7_df']=df
        except Exception as ex:st.error(str(ex))
    item=st.session_state.get('m7_candidate')
    if not trusted or not item or item[:2]!=(cid,rid):return
    c=item[2];run=c['run'];m=run['metadata'];key='m7_'+rid;df=st.session_state.get('m7_df');check=c['verification'];st.success(f"Pipeline đã nạp đúng phiên bản; {check['sample_count']} mẫu Testing có dự đoán khớp kết quả đã lưu.")
    st.caption(check['limitations']);st.caption('SHA-256 Pipeline: '+check['sha256']['pipeline.joblib'])
    if check['risky_features']:st.warning('Cần xác minh có sẵn tại thời điểm dự đoán: '+', '.join(check['risky_features']))
    if check['warnings']:st.warning('Cảnh báo huấn luyện: '+ '; '.join(check['warnings']))
    section=st.radio('Nội dung',['Xác nhận','Đánh giá & Baseline','Điểm mạnh và hạn chế','Giải thích mô hình','Ứng dụng'],horizontal=True,key=key+'_section')
    if section=='Đánh giá & Baseline':
        st.subheader('Đánh giá hiệu quả dự đoán');evaluate_view(run,key+'_eval')
        st.subheader('So sánh mô hình cơ sở (DummyClassifier)');part=st.selectbox('Tập đối chiếu',['Testing','Validation','Training'],key=key+'_baseline_part');b=c['baseline'][part];v=run['metrics'][part];f=pd.DataFrame([{'Mô hình':'Ứng viên',**{k:v[k] for k in METRICS}},{'Mô hình':'Baseline',**{k:b[k] for k in METRICS}}]);chart(px.bar(f.melt(id_vars='Mô hình',var_name='Chỉ số',value_name='Giá trị'),x='Chỉ số',y='Giá trị',color='Mô hình',barmode='group',range_y=[0,1],text_auto='.2%',title='Đối chiếu với Baseline — '+part),key+'_base');table(f,key+'_base_table');st.caption(f"DummyClassifier(most_frequent) fit từ {b['fit_n']:,} nhãn huấn luyện đã lưu, dự đoán lớp {b['predicted_class']}. Không cần đặc trưng gốc, không fit Testing.")
    elif section=='Điểm mạnh và hạn chế':
        st.subheader('Phân tích kết quả');r=rank.loc[rank['Mã']==rid].iloc[0];other=rank[rank['Mã']!=rid].iloc[0];metric=rec['criterion'];st.write(f"{metric} Validation = {r[metric]:.2%}; chênh lệch với đối thủ gần nhất {(r[metric]-other[metric])*100:.4f} điểm phần trăm.");v=run['metrics']['Testing'];(tn,fp),(fn,tp)=v['Confusion Matrix'];st.write(f'Testing: phát hiện {tp:,} đơn hủy, bỏ sót {fn:,}, cảnh báo nhầm {fp:,}, nhận diện đúng {tn:,} đơn không hủy.');gap=pd.DataFrame([{'Chỉ số':k,'Training':run['metrics']['Training'][k],'Testing':v[k],'Train − Test':run['metrics']['Training'][k]-v[k]} for k in METRICS]);table(gap,key+'_gaps');st.caption('Chênh lệch lớn chỉ gợi ý quá khớp. Validation dùng mô hình Fit, không phải mô hình cuối.');b=c['baseline']['Testing'];st.write(f"Chênh lệch F1 trên Testing so với mô hình cơ sở: {(v['F1-score']-b['F1-score'])*100:.2f} điểm phần trăm.");st.warning('Không bảo đảm hiệu quả trên khách sạn/thời gian mới; nếu đã dùng Testing nhiều lần để chỉnh mô hình, cần tập kiểm thử mới độc lập.')
    elif section=='Giải thích mô hình':
        st.subheader('Permutation Importance — Mức độ quan trọng thuộc tính')
        st.caption('Xáo trộn từng thuộc tính gốc, đo suy giảm F1 của Pipeline trên mẫu Testing. Chỉ phân tích sau lựa chọn; không dùng để chỉnh/xếp hạng mô hình.')
        st.latex(r'I_j=S_{original}-\frac{1}{K}\sum_{k=1}^K S_{j,k}')
        if df is None:st.warning('Không tìm được đúng Dataset Hash. Nạp lại nguồn đã dùng tại Menu 01/02 rồi kiểm chứng lại.');return
        n=st.number_input('Giới hạn số mẫu',10,5000,1000,10,key=key+'_n');reps=st.number_input('Số lần xáo trộn',2,10,3,key=key+'_reps')
        if st.button('Tính Permutation Importance',key=key+'_pi'):
            st.session_state.pop('m7_importance',None)
            try:
                with st.spinner('Đang tính trên mẫu Testing...'):st.session_state['m7_importance']=(cid,rid,importance(run,run['pipeline'],df,int(n),int(reps)))
            except Exception as ex:st.error(str(ex))
        pi=st.session_state.get('m7_importance')
        if pi and pi[:2]==(cid,rid):
            f,info=pi[2];st.json(info);chart(px.bar(f.sort_values('Mức giảm F1 trung bình'),x='Mức giảm F1 trung bình',y='Thuộc tính',orientation='h',error_x='Độ lệch chuẩn',title='Permutation Importance — F1',color='Mức giảm F1 trung bình',color_continuous_scale='RdBu_r'),key+'_pi_chart',max(420,len(f)*25+100));table(f,key+'_pi_table');st.caption('Giá trị âm là có thể xảy ra. Thuộc tính tương quan có thể chia sẻ độ quan trọng; không suy luận nhân quả.')
    elif section=='Ứng dụng':
        st.subheader('Phân tích nghiệp vụ')
        fp=st.number_input('Chi phí giả định mỗi FP (đ)',min_value=0.,value=0.,step=10000.,key=key+'_fp')
        fn=st.number_input('Chi phí giả định mỗi FN (đ)',min_value=0.,value=0.,step=10000.,key=key+'_fn')
        st.session_state[key+'_costs']=(fp,fn)
        b=business(run,fp,fn)
        st.metric('Tổng chi phí sai dự kiến (ngưỡng mặc định)',f"{b['estimated_cost']:,.0f} đ")
        st.write(f"{b['FP']:,} cảnh báo nhầm × {fp:,.0f} + {b['FN']:,} bỏ sót × {fn:,.0f}")
        st.caption('Kịch bản giả định trên Testing; không phải doanh thu thực tế hoặc tiêu chí xếp hạng.')

        st.divider()
        st.subheader('Tối ưu ngưỡng quyết định theo chi phí nghiệp vụ')
        st.caption('Tìm ngưỡng tối ưu trên tập Validation, sau đó đối chiếu với ngưỡng mặc định trên tập Testing độc lập.')
        obj=st.radio('Mục tiêu tối ưu',['cost','f1'],format_func=lambda v:'Giảm chi phí nghiệp vụ' if v=='cost' else 'Tối đa F1-score',horizontal=True,key=key+'_th_obj')
        if obj=='cost' and fp==0 and fn==0:
            st.info('Nhập ít nhất một chi phí FP hoặc FN lớn hơn 0 ở trên để tối ưu theo chi phí nghiệp vụ.')
        else:
            try:
                th=optimize_threshold(run,cost_fp=fp,cost_fn=fn,objective=obj)
                m1,m2,m3,m4=st.columns(4)
                m1.metric('Ngưỡng mặc định',f"{th['default_threshold']:.2f}")
                m2.metric('Ngưỡng tối ưu (Validation)',f"{th['best_threshold']:.4f}")
                m3.metric('Chi phí Testing (Tối ưu)',f"{th['testing']['optimized']['Cost']:,.0f} đ",delta=f"{-th['testing_cost_saved']:+,.0f} đ",delta_color='inverse')
                m4.metric('Tiết kiệm chi phí Testing',f"{th['testing_cost_saved_pct']:.2f}%")

                y_col='Validation Cost' if obj=='cost' else 'Validation F1'
                fig_th=px.line(th['curve'],x='Ngưỡng',y=y_col,title=f'Đường cong {y_col} theo ngưỡng (Tập Validation)')
                fig_th.add_vline(x=th['default_threshold'],line_dash='dash',line_color='gray',annotation_text='Mặc định')
                fig_th.add_vline(x=th['best_threshold'],line_dash='solid',line_color='red',annotation_text='Tối ưu')
                chart(fig_th,key+'_th_curve_'+obj)

                td,to=th['testing']['default'],th['testing']['optimized']
                cmp_df=pd.DataFrame([
                    {'Cấu hình (Testing)':f"Mặc định ({th['default_threshold']:.2f})",'Accuracy':td['Accuracy'],'Precision':td['Precision'],'Recall':td['Recall'],'F1-score':td['F1-score'],'FP':td['FP'],'FN':td['FN'],'Tổng chi phí (đ)':td['Cost']},
                    {'Cấu hình (Testing)':f"Tối ưu ({th['best_threshold']:.4f})",'Accuracy':to['Accuracy'],'Precision':to['Precision'],'Recall':to['Recall'],'F1-score':to['F1-score'],'FP':to['FP'],'FN':to['FN'],'Tổng chi phí (đ)':to['Cost']},
                ])
                table(cmp_df,key+'_th_table_'+obj)
            except Exception as ex:
                st.warning(f'Không thể tối ưu ngưỡng: {ex}')

        st.divider()
        st.dataframe(pd.DataFrame(c['schema']['features'])[['column','label','type','requires_time_review']],hide_index=True,use_container_width=True)
        st.caption('Các thuộc tính phải có sẵn tại thời điểm sử dụng.')
    else:
        st.subheader('Xác nhận mô hình chính thức');
        with st.expander('Cấu trúc dữ liệu đầu vào (Schema)'):st.json(c['schema'])
        st.caption('Lưu cấu trúc dữ liệu đầu vào và tham chiếu đến Pipeline đã huấn luyện. Không tạo mới hoặc thay đổi mô hình.')
        confirm_key=key+'_'+cid
        st.markdown('**Lý do lựa chọn (tự động)**');st.write(selection_reason(ctx,m))
        reason=st.text_area('Ghi chú bổ sung (không bắt buộc)',key=confirm_key+'_reason')
        ack=st.checkbox('Tôi đã xem xét các hạn chế, xác minh thời điểm ghi nhận thuộc tính và đồng ý sử dụng mô hình này.',key=confirm_key+'_ack')
        if not ack:st.caption('Tích xác nhận điều kiện sử dụng để kích hoạt nút Best Model.')
        pi=st.session_state.get('m7_importance');imp=pi[2] if pi and pi[:2]==(cid,rid) else None
        if st.button('Xác nhận Best Model',type='primary',disabled=not ack,key=confirm_key+'_activate'):
            try:
                a=activate(ctx,c,reason,ack,importance_result=imp,costs=st.session_state.get(key+'_costs',(0,0)));st.success('Đã lưu '+a['selection_id']+'; mô hình chính thức: '+a['run_id']);st.session_state['m7_last_active']=a
            except Exception as ex:st.error(str(ex))
        st.caption('Menu 08 – Dự đoán và Menu 09 – Kết luận sử dụng mô hình chính thức này. Có thể thay thế mô hình chính thức bằng lần xác nhận mới; lịch sử xác nhận được giữ lại.')
