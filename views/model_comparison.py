"""Menu 06: compact comparison, Best Model and saved history."""
import pandas as pd
import streamlit as st
import plotly.express as px
from services.history_service import catalog,read_run,load_pipeline,integrity
from services.comparison_service import build_comparison,save_comparison,list_comparisons
from services.best_model_service import active_model,selection_history
from core.comparison.metrics_comparison import METRICS
from core.comparison.ranking import rank_models
from core.comparison.diagnostics import latency,learning_curve_saved
from components.evaluation_results import render_roc,render_importance
from components.model_visualization import chart,table
from components.comparison_charts import score_chart,matrix_chart,generalization_chart,gap_chart,performance_chart,disagreement_chart
from views.training_history import paged
from views.best_model import render_selection,candidates

MODES={'performance':'So sánh hiệu quả và chọn Best Model','controlled_algorithm':'Ảnh hưởng thuật toán','cleaning':'Ảnh hưởng làm sạch','leakage':'Ảnh hưởng Data Leakage','features':'Ảnh hưởng lựa chọn thuộc tính'}
RANK_MODES=('performance','controlled_algorithm')
PARTS=['Validation','Testing','Training']

def advance(step):
    st.session_state['m6_show_result']=bool(step);st.rerun()

def clear_result():
    for k in ('m6_result','m6_saved','m6_benchmark','m6_learning','m6_pi_result','m7_context','m7_candidate','m7_df','m7_importance'):st.session_state.pop(k,None)

def part_widget(key):
    return st.radio('Tập đánh giá',PARTS,horizontal=True,key=key)

def compact_scores(f,part):
    z=f[f['Tập']==part][['Mã','Tên','Thuật toán',*METRICS]].copy()
    st.dataframe(z,hide_index=True,use_container_width=True,column_config={k:st.column_config.NumberColumn(format='percent') for k in METRICS})
    return z

def setup(rows):
    st.subheader('Lựa chọn mô hình')
    valid=[r for r in rows if r['status']=='OK'];byid={r['run_id']:r for r in valid}
    pending_ids=st.session_state.get('m6_pending',[])
    if pending_ids:
        incoming=[byid[x] for x in pending_ids if x in byid]
        desired='performance'
        st.session_state['m6_type']='Thực nghiệm có đối chứng' if desired=='leakage' else 'Hiệu quả mô hình'
        if desired=='leakage':st.session_state['m6_research_mode']=desired
    kind=st.radio('Mục tiêu so sánh',['Hiệu quả mô hình','Thực nghiệm có đối chứng'],horizontal=True,key='m6_type')
    if kind=='Hiệu quả mô hình':
        mode='performance';st.caption('Chọn mọi mô hình hợp lệ đã lưu, kể cả khác CSV, bộ chia, thuật toán, thuộc tính và cấu hình. Khác tập đánh giá hoặc có Leakage vẫn xem được chỉ số và ROC tham khảo; chỉ xếp hạng chính thức khi đủ căn cứ.')
    else:
        mode=st.selectbox('Yếu tố nghiên cứu',list(MODES)[1:],format_func=MODES.get,key='m6_research_mode')
        st.caption('Giữ các điều kiện còn lại đồng nhất để nghiên cứu ảnh hưởng riêng của yếu tố đã chọn.')
    st.session_state['m6_mode']=mode
    if mode=='performance':pool=valid
    elif mode in ('controlled_algorithm','features'):pool=[r for r in valid if not r.get('leakage')]
    elif mode=='cleaning':pool=[r for r in valid if r.get('experiment_mode') in ('cleaning_raw','cleaning_clean','official','leakage_b')]
    else:pool=[r for r in valid if r.get('experiment_mode') in ('leakage_a','official','leakage_b','cleaning_clean')]
    poolids=[r['run_id'] for r in pool];q=st.text_input('Tìm tên, mã, thuật toán, CSV',key='m6_search_v4');matching=[r for r in poolids if q.casefold() in (r+' '+str(byid[r]['name'])+' '+str(byid[r]['algorithm'])+' '+str(byid[r].get('source',''))).casefold()]
    old=st.session_state.get('m6_ids',[]);pending=st.session_state.pop('m6_pending',[]);prior=[r for r in dict.fromkeys([*old,*pending]) if r in poolids];key='m6_select_v4'
    # Keep previously selected entries even when the search narrows.
    opts=list(dict.fromkeys(matching+prior));current=st.session_state.get(key,prior)
    st.session_state[key]=[r for r in dict.fromkeys([*current,*pending]) if r in opts]
    a,b,_=st.columns([1,1,2])
    if a.button('Chọn tất cả kết quả',disabled=mode not in RANK_MODES,key='m6_all_v4'):st.session_state[key]=matching
    if b.button('Bỏ chọn',key='m6_none_v4'):st.session_state[key]=[]
    ids=st.multiselect('Chọn lần huấn luyện',opts,key=key,format_func=lambda r:f"{byid[r]['name']} · {byid[r]['algorithm']} · {byid[r].get('source','')} · {byid[r].get('dataset_type','')} · {r}")
    st.session_state['m6_ids']=list(ids);st.caption(f'Đã chọn {len(ids)} lần. '+('Cần tối thiểu hai lần.' if mode in RANK_MODES else ('Chọn hai lần cùng thuật toán, một tập thuộc tính lớn và một tập con.' if mode=='features' else 'Chọn đúng hai lần cùng thuật toán, một A và một B.')))
    criterion=st.selectbox('Tiêu chí lựa chọn (Validation)',METRICS,index=METRICS.index(st.session_state.get('m6_criterion_v4','F1-score')),key='m6_criterion_setup',disabled=mode not in RANK_MODES);st.session_state['m6_criterion_v4']=criterion
    if ids:
        with st.expander('Chi tiết các lần huấn luyện đã chọn'):
            st.dataframe(pd.DataFrame([byid[r] for r in ids]).reindex(columns=['run_id','name','algorithm','source','dataset_type','input_columns','experiment_mode','shared_split_id','features']),hide_index=True,use_container_width=True)
    if st.button('Kiểm tra và so sánh',type='primary',disabled=(len(ids)<2 if mode in RANK_MODES else len(ids)!=2),key='m6_build_v4'):
        clear_result()
        try:
            with st.spinner('Đang kiểm chứng dữ liệu, STT và chỉ số đã lưu...'):result=build_comparison(ids,mode=mode)
            research=result.get('research')
            if mode not in RANK_MODES and result['status']!='invalid' and (not research or research['kind']!=mode):st.error('Cần chọn đúng cặp thực nghiệm A/B tương ứng.');return
            if mode in RANK_MODES and research:st.error('Cặp này thuộc thực nghiệm A/B. Chọn đúng loại so sánh.');return
            st.session_state['m6_result']=result
            if result['status']=='comparable' or (mode=='performance' and result['status']=='reference') or (research and research['valid']):advance(1)
        except Exception as ex:st.error(str(ex))
    r=st.session_state.get('m6_result')
    if r and r['ids']==list(ids) and r.get('mode')==mode:
        if r['status']=='invalid':st.error('Kết quả đã lưu không nhất quán; không thể so sánh.')
        elif r.get('research') and not r['research']['valid']:st.warning('Cặp A/B chưa hợp lệ: '+'; '.join(r['research']['errors']))
        elif r['status']=='reference':st.warning('Chỉ đủ điều kiện tham khảo; không xếp hạng Best Model.')
        checks(r)
        if r['status']=='reference' and not r.get('research'): 
            if st.button('Xem số liệu tham khảo',key='m6_ref'):advance(1)

def checks(r):
    f=r['checks'];bad=f[~f['Đạt']];blocking=bad[bad['Mức độ'].isin(['error','fairness'])];warnings=bad[bad['Mức độ']=='warning']
    research=r.get('research')
    if research:
        st.caption('Kiểm tra chung của mô hình chính thức không thay thế điều kiện A/B; xem kết quả kiểm chứng riêng của thực nghiệm.')
    elif len(blocking):
        st.warning('Chỉ tham khảo: chưa đủ điều kiện xếp hạng Best Model.')
        st.caption('Xem chi tiết điều kiện bên dưới.')
    else:st.success('Đủ điều kiện đối chiếu và xếp hạng trên Validation.')
    st.caption(f'{len(blocking)} điều kiện bắt buộc chưa đạt · {len(warnings)} khác biệt/cảnh báo không chặn xếp hạng.')
    with st.expander('Chi tiết điều kiện và cấu hình'):
        table(f,'m6_check_v4')
        if 'configuration' in r:
            table(r['configuration'],'m6_config_v4')
            st.caption('Khác thuật toán, thuộc tính, tham số hoặc Pipeline được phép trong so sánh hiệu quả. Không quy kết chênh lệch chỉ do thuật toán. Chỉ số Training chỉ mô tả nếu tập học khác nhau.')

def scores(r,labels):
    part=part_widget('m6_score_part');f=r['metrics']
    section=st.radio('Nội dung',['Bảng kết quả','Biểu đồ','ROC Curve','Feature Importance','Tổng quát hóa & Learning Curve'],horizontal=True,key='m6_score_section')
    if section=='Bảng kết quả':
        compact_scores(f,part);return
    if section=='Biểu đồ':
        metric=st.selectbox('Chỉ số biểu đồ',['Tất cả',*METRICS],key='m6_metric_v4');chart(score_chart(f,labels,part,metric),'m6_scores_v4',max(350,len(labels)*(85 if metric=='Tất cả' else 35)+100))
        st.caption('Validation để lựa chọn, Testing để báo cáo cuối. Training và Testing dùng mô hình cuối; Validation dùng mô hình Fit.')
        return
    # Even a valid A/B study needs the identical evaluation cohort for direct ROC comparison.
    from core.comparison.compatibility import same_row_origin
    p={'Validation':'validation','Testing':'test','Training':'train'}[part]
    def actual(run):
        z=run['predictions'];return z.loc[z.partition.eq(p)].set_index('row_id').y_true.sort_index()
    base=r['runs'][0]
    common=all(same_row_origin(base['metadata'],x['metadata']) and actual(base).equals(actual(x)) for x in r['runs'][1:])
    reference=not common or (r['status']!='comparable' and not (r.get('research') or {}).get('valid'))
    if section=='ROC Curve':
        render_roc([(labels[x['metadata']['run_id']],x) for x in r['runs']],part,'m6_roc',reference=reference);return
    if section=='Feature Importance':
        rid=st.selectbox('Mô hình cần phân tích',r['ids'],format_func=labels.get,key='m6_pi_model')
        selected=next(x for x in r['runs'] if x['metadata']['run_id']==rid)
        trust=st.checkbox('Tin cậy Pipeline Joblib nội bộ đã lưu',key='m6_pi_trust')
        def inputs():
            run=read_run(rid)
            if not integrity(run)['Đạt'].all():raise ValueError('Kết quả lưu không nhất quán.')
            if run['metadata']!=selected['metadata'] or not run['predictions'].equals(selected['predictions']):raise ValueError('Kết quả đã thay đổi; hãy so sánh lại.')
            df=candidates(run)
            if df is None:raise ValueError('Nạp đúng CSV nguồn của mô hình này.')
            return load_pipeline(rid),df
        if not common or part!='Testing':st.caption('Importance luôn tính trên Testing của từng mô hình; không đối chiếu trực tiếp nếu mẫu đánh giá khác nhau.')
        render_importance(selected,labels[rid],inputs,'m6_pi',(r['created_at'],rid),enabled=trust)
    if section=='Tổng quát hóa & Learning Curve':
        m=st.selectbox('Chỉ số tổng quát hóa',METRICS,index=3,key='m6_gap_metric');chart(generalization_chart(f,labels,m),'m6_generalization');chart(gap_chart(r['gaps'],labels,m),'m6_gaps');table(r['gaps'],'m6_gap_table');st.caption('Chênh lệch lớn chỉ là dấu hiệu, không đủ kết luận overfitting.')
        rid=st.selectbox('Mô hình cần Learning Curve',r['ids'],format_func=labels.get,key='m6_lc_model');trust=st.checkbox('Tin cậy Joblib nội bộ; đồng ý huấn luyện bản sao trên các phần Fit',key='m6_lc_trust')
        if st.button('Tính Learning Curve',disabled=not trust,key='m6_lc_compute'):
            st.session_state.pop('m6_learning',None)
            try:
                run=read_run(rid);df=candidates(run)
                with st.spinner('Đang huấn luyện các bản sao trên Fit, đánh giá Validation...'):st.session_state['m6_learning']=(rid,learning_curve_saved(run,load_pipeline(rid),df))
            except Exception as ex:st.error(str(ex))
        item=st.session_state.get('m6_learning')
        if item and item[0]==rid:
            z=item[1];chart(px.line(z.melt(id_vars='Số mẫu Fit',var_name='Tập',value_name='F1'),x='Số mẫu Fit',y='F1',color='Tập',markers=True,range_y=[0,1]),'m6_learning_chart');table(z,'m6_learning_table')
        st.caption('Tùy chọn; không sửa mô hình đã lưu, không dùng Testing. Cần đúng CSV; có thể tốn thời gian.')

def errors(r,labels):
    st.subheader('Phân tích lỗi và đánh đổi');part=part_widget('m6_error_part');z=r['metrics'][r['metrics']['Tập']==part];rid=st.selectbox('Mô hình xem chi tiết',r['ids'],format_func=labels.get,key='m6_error_model');row=z[z['Mã']==rid].iloc[0]
    norm=st.checkbox('Tỷ lệ theo lớp thực tế',key='m6_cm_norm');chart(matrix_chart(row,norm,int(z[['TN','FP','FN','TP']].max().max()),labels[rid]),'m6_cm_v4',340)
    a,b=st.columns(2);a.metric('FP · Cảnh báo nhầm',int(row.FP));b.metric('FN · Bỏ sót đơn hủy',int(row.FN));st.write(f"{labels[rid]}: Precision {row.Precision:.2%}, Recall {row.Recall:.2%}; phát hiện đúng {int(row.TP):,} đơn hủy, bỏ sót {int(row.FN):,} đơn.")
    t=z[['Mã','Tên','FP','FN','TN','TP']].copy();t['Tổng sai']=t.FP+t.FN;table(t,'m6_error_table');st.caption('FP thấp giảm cảnh báo nhầm; FN thấp giảm bỏ sót; F1 cân bằng Precision và Recall.')
    with st.expander('Biểu đồ đối chiếu lỗi và từng bản ghi'):
        e=t.melt(id_vars=['Mã'],value_vars=['FP','FN'],var_name='Loại lỗi',value_name='Số mẫu');e['Lần chạy']=e['Mã'].map(labels);chart(px.bar(e,x='Lần chạy',y='Số mẫu',color='Loại lỗi',barmode='group'),'m6_error_bars')
        paired=r.get('paired') or (r.get('research') or {}).get('paired')
        if paired:
            p=st.radio('Tập đối chiếu',['test','validation'],format_func=lambda x:x.title(),key='m6_pair_part');paged(paired[p],'m6_paired_'+p)
            if 'disagreement' in r:chart(disagreement_chart(r['disagreement'],labels),'m6_disagreement');table(r['pairwise'],'m6_pairwise')
        else:st.caption('Không ghép STT khi chưa đủ điều kiện.')

def performance(r,labels):
    st.subheader('Hiệu năng và khả năng ứng dụng');pf=r['performance'].copy();st.dataframe(pf,hide_index=True,use_container_width=True);st.caption('Test (ms/mẫu) là thời gian batch chia số mẫu, không phải latency một dòng. Thời gian lưu từ các lần chạy có thể khác môi trường.')
    for k,title in [('Fit cuối (s)','Fit nhanh nhất (đã lưu)'),('Joblib (MB)','Tệp nhỏ nhất')]:
        f=pf.dropna(subset=[k]);
        if len(f):
            row=f.loc[f[k].idxmin()];st.write(f"**{title}:** {row['Tên']} · {row[k]:.4g}")
    trust=st.checkbox('Tin cậy tất cả Joblib đã chọn để đo độ trễ',key='m6_latency_trust')
    if st.button('Đo dự đoán một dòng',disabled=not trust,key='m6_latency_compute'):
        rows=[];ready={}
        with st.spinner('Đo 15 lượt dự đoán từng dòng trên mỗi Pipeline...'):
            for rid in r['ids']:
                try:
                    run=read_run(rid)
                    if not integrity(run)['Đạt'].all():raise ValueError('Kết quả lưu không nhất quán')
                    examples=run.get('test_examples')
                    if examples is None or examples.empty:raise ValueError('Thiếu mẫu Testing đã lưu')
                    ready[rid]=(load_pipeline(rid),examples)
                except Exception as ex:rows.append({'Mã':rid,'Trạng thái':str(ex)})
            common=sorted(set.intersection(*(set(x[1].index) for x in ready.values()))) if ready else []
            for rid,(pipe,examples) in ready.items():
                try:
                    if not common:raise ValueError('Không có STT mẫu chung để đo công bằng')
                    med,p95=latency(pipe,examples.loc[common]);rows.append({'Mã':rid,'Median (ms)':med,'P95 (ms)':p95,'Số mẫu chung':len(common),'Trạng thái':'OK'})
                except Exception as ex:rows.append({'Mã':rid,'Trạng thái':str(ex)})
        st.session_state['m6_benchmark']=(tuple(r['ids']),pd.DataFrame(rows))
    bm=st.session_state.get('m6_benchmark')
    if bm and bm[0]==tuple(r['ids']):
        z=bm[1];table(z,'m6_latency_table');good=z[z['Trạng thái']=='OK'];
        if len(good)==len(r['ids']):st.write('**Độ trễ median thấp nhất:** '+labels[good.loc[good['Median (ms)'].idxmin(),'Mã']])
        st.caption('15 lần, warm-up một lượt, toàn bộ Pipeline, không gồm nạp file; cùng STT mẫu Testing lưu sẵn. Không khẳng định tốc độ tuyệt đối.')
    with st.expander('Biểu đồ hiệu năng'):
        metric=st.selectbox('Đại lượng',[c for c in pf if c not in ('Mã','Tên')],key='m6_perf_metric');chart(performance_chart(pf,labels,metric),'m6_perf_v4')

def conclusion(r,labels):
    st.subheader('Kết luận và lựa chọn mô hình');f=r['metrics'];research=r.get('research');official=r['status']=='comparable' and not research
    criterion=st.session_state.get('m6_criterion_v4','F1-score')
    if official:
        leaders=[]
        for k in METRICS:
            rank,rec=rank_models(f,'comparable',k);leaders.append({'Tiêu chí':k,'Mô hình':', '.join(labels[x] for x in rec['recommended_run_ids']),'Validation':rank.iloc[0][k]})
        st.dataframe(pd.DataFrame(leaders),hide_index=True,use_container_width=True,column_config={'Validation':st.column_config.NumberColumn(format='percent')});rank,rec=rank_models(f,'comparable',criterion);st.write(f"**Đề xuất theo {criterion} Validation:** "+', '.join(labels[x] for x in rec['recommended_run_ids']));st.caption('Không dùng Testing để phá hòa. Kết luận về cấu hình mô hình trong nhóm đã chọn; không quy kết riêng cho thuật toán khi các yếu tố khác cũng thay đổi.')
        compact_scores(f[f['Mã'].isin(rec['recommended_run_ids'])],'Testing')
        for rid in rec['recommended_run_ids']:
            t=f[(f['Mã']==rid)&(f['Tập']=='Testing')].iloc[0];st.write(f"{labels[rid]}: {int(t.FP)} cảnh báo nhầm, {int(t.FN)} đơn hủy bị bỏ sót trên Testing.")
        with st.expander('Xếp hạng đầy đủ'):table(rank,'m6_rank_v4')
    elif research and research['valid']:
        st.write('**Kết luận thực nghiệm A/B**');st.caption('A: '+research['a']+' · B: '+research['b']);table(research['delta'],'m6_research_delta');table(research['counts'],'m6_research_counts');st.caption('Delta = A − B (điểm phần trăm). '+('Chỉ số cao do Leakage không chứng minh năng lực thực tế.' if research['kind']=='leakage' else 'A: nhiều thuộc tính; B: tập con. Cùng dữ liệu, thuật toán, cấu hình và bộ chia. Không dùng để tự động xác nhận Best Model.' if research['kind']=='features' else 'Chỉ đại diện cho tập đánh giá chung còn tồn tại sau làm sạch.'))
        if research['kind']=='features':
            st.write(f"A: {research['feature_counts'][0]} thuộc tính · B: {research['feature_counts'][1]} thuộc tính");st.caption('Thuộc tính bỏ ở B: '+', '.join(research['removed_features']))
    else:st.warning('Chỉ tham khảo, không đủ điều kiện chọn Best Model.')
    pf=r['performance'];small=pf.dropna(subset=['Joblib (MB)']);fast=pf.dropna(subset=['Fit cuối (s)']);
    if len(small):st.write('Tệp nhỏ nhất: '+small.loc[small['Joblib (MB)'].idxmin(),'Tên'])
    if len(fast):st.write('Fit nhanh nhất (đã lưu): '+fast.loc[fast['Fit cuối (s)'].idxmin(),'Tên'])
    bm=st.session_state.get('m6_benchmark')
    if bm and bm[0]==tuple(r['ids']):
        good=bm[1][bm[1]['Trạng thái']=='OK']
        if len(good)==len(r['ids']):st.write('Dự đoán một dòng nhanh nhất (median đo thực tế): '+labels[good.loc[good['Median (ms)'].idxmin(),'Mã']])
    st.caption('Hướng cải thiện: tinh chỉnh siêu tham số và ngưỡng trên Validation, kiểm tra mất cân bằng và kiểm thử độc lập. Không tối ưu trên Testing.')

def save_panel(r):
    criterion=st.session_state.get('m6_criterion_v4','F1-score')
    bm=st.session_state.get('m6_benchmark')
    name=st.text_input('Tên lần so sánh',value='So sánh mô hình',key='m6_name_v4');notes=st.text_area('Ghi chú (không bắt buộc)',key='m6_notes_v4')
    if st.button('Lưu kết quả so sánh',type='primary',disabled=not name.strip(),key='m6_save_v4'):
        try:
            fresh=build_comparison(r['ids'],mode=r.get('mode','auto'));
            # A new comparison must match the displayed evidence before saving.
            if fresh['status']!=r['status'] or not fresh['metrics'].equals(r['metrics']) or not fresh['configuration'].equals(r['configuration']) or not fresh['checks'].equals(r['checks']):raise ValueError('Kết quả đã thay đổi; quay lại thiết lập và so sánh lại.')
            diagnostics={}
            if bm and bm[0]==tuple(r['ids']):diagnostics['latency']=bm[1]
            lc=st.session_state.get('m6_learning')
            if lc and lc[0] in r['ids']:diagnostics['learning']=lc[1].assign(Mã=lc[0])
            pi=st.session_state.get('m6_pi_result')
            if pi and pi[0][0][0]==r['created_at'] and pi[0][0][1] in r['ids']:
                diagnostics['importance']=pi[1][0];diagnostics['importance_info']={'run_id':pi[0][0][1],**pi[1][1]}
            cid=save_comparison(fresh,name,criterion,notes,diagnostics=diagnostics);st.session_state['m6_saved']=(tuple(r['ids']),criterion,cid);st.success('Đã lưu '+cid)
        except Exception as ex:st.error(str(ex))
    saved=st.session_state.get('m6_saved')
    if saved and saved[:2]==(tuple(r['ids']),criterion):
        st.caption('Báo cáo đã lưu: '+saved[2]+' · Mở tab Lịch sử để xem lại, hoặc Best Model để xác nhận nếu đủ điều kiện.')


def render():
    st.title('06. So sánh và lựa chọn mô hình')
    if st.session_state.get('m6_pending'):
        st.session_state['m6_area_new']='So sánh';st.session_state['m6_show_result']=False;clear_result()
    area=st.radio('Khu vực',['So sánh','Best Model','Lịch sử'],horizontal=True,key='m6_area_new',label_visibility='collapsed')
    if area=='Lịch sử':
        from views.comparison_history import render_history
        render_history();return
    if area=='Best Model':
        try:
            a=active_model();st.caption(f"Best Model đang hoạt động: {a['algorithm']} · {a['run_id']}" if a else 'Chưa có Best Model chính thức.')
            records=[x for x in list_comparisons() if x.get('status')=='comparable']
            if records:
                byid={x['comparison_id']:x for x in records}
                cid=st.selectbox('Chọn báo cáo so sánh đã lưu',list(byid),format_func=lambda x:f"{byid[x]['name']} · {byid[x]['criterion']} · {x}",key='m6_best_pick')
                render_selection(cid)
            else:st.info('Lưu một kết quả so sánh đủ điều kiện ở tab So sánh trước khi xác nhận Best Model.')
            with st.expander('Lịch sử xác nhận Best Model'):st.dataframe(pd.DataFrame(selection_history()),hide_index=True,use_container_width=True)
        except Exception as ex:st.error(str(ex))
        return
    rows=catalog();validids={x['run_id'] for x in rows if x['status']=='OK'};r=st.session_state.get('m6_result')
    if not r or not set(r['ids'])<=validids:
        clear_result();st.session_state['m6_show_result']=False
    if not st.session_state.get('m6_show_result',False):
        setup(rows);return
    labels={x['metadata']['run_id']:f"{i+1}. {x['metadata']['algorithm']} · {x['metadata']['name']}" for i,x in enumerate(r['runs'])}
    if st.button('← Thay đổi lựa chọn',key='m6_change_selection'):
        clear_result();advance(0)
    st.caption(f"{len(r['ids'])} mô hình · {MODES.get(r.get('mode'),r.get('mode'))}")
    checks(r)
    section=st.radio('Kết quả',['Chỉ số & biểu đồ','Phân tích lỗi','Hiệu năng','Kết luận'],horizontal=True,key='m6_result_section')
    {'Chỉ số & biểu đồ':scores,'Phân tích lỗi':errors,'Hiệu năng':performance,'Kết luận':conclusion}[section](r,labels)
    with st.expander('Lưu kết quả so sánh'):
        save_panel(r)
