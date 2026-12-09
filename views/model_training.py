"""Menu 04: configure, fit, evaluate, save experiments."""
import copy,json,math,uuid
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from config.settings import ROOT
from core.data.data_dictionary import FIELDS,REVIEW,describe_field
from core.training.pipeline import ALGORITHMS,effective_config
from core.training.engine import BLOCKED,TARGET,train_experiment,frame_hash
from services.model_storage import save_run,list_runs
from components.charts import show
from components.evaluation_results import render_roc,render_importance,render_learning

@st.cache_data(show_spinner=False)
def read_saved(folder,signature):
    folder=Path(folder); meta=json.loads((folder/'preprocessing_config.json').read_text(encoding='utf-8'));files=[p for p in folder.glob('*.csv') if p.name not in ['row_ids.csv','preprocessing_log.csv']]
    if len(files)!=1:raise ValueError('Phiên bản phải chứa đúng một CSV sạch.')
    df=pd.read_csv(files[0],low_memory=False);ids=pd.read_csv(folder/'row_ids.csv')['STT gốc'];
    if len(ids)!=len(df) or ids.isna().any() or not ids.is_unique:raise ValueError('STT gốc không khớp với CSV.')
    df.index=ids.astype(int).to_numpy()-1
    return df,meta,files[0].name

def source_selector(key="m4_source_v2",analysis=False):
    from services.dataset_service import load_pair,versions,FILES,digest,csv_catalog,verify_export
    from services.transform_export_service import VARIANTS,LABELS
    from config.settings import DATA_FILE
    d=st.session_state.get('dataset');root=ROOT/'data'/'processed';pairs=versions();options={}
    for f in reversed(pairs):
        try:entries=csv_catalog(f);live={x['kind'] for x in entries}
        except (OSError,ValueError,KeyError) as ex:
            st.warning(f'Phiên bản {f.name} không đọc được: {ex}');continue
        if 'single' in live:
            entry=next(e for e in entries if e['kind']=='single');mode='official' if len(entry['leak_selection'])==2 else 'standard'
            options[entry['filename']+' · '+f.name]=(mode,'single',f)
            if not entry['leak_selection']:options['Leakage A · '+entry['filename']+' · '+f.name]=('leakage_a','single',f)
            # Matched raw control remains available for the same evaluation cohort.
            options['Làm sạch A · Raw · '+f.name]=('cleaning_raw','raw',f)
            continue
        for mode,kind,label in [('official','clean34','Chính thức · Clean 34'),('cleaning_clean','clean34','Làm sạch B · Clean 34'),('cleaning_raw','raw','Làm sạch A · Raw'),('leakage_a','clean36','Leakage A · Clean 36 (chỉ nghiên cứu)'),('leakage_b','clean34','Leakage B · Clean 34')]:
            if kind in live or (kind=='raw' and 'clean34' in live):options[label+' · '+f.name]=(mode,kind,f)
        if 'clean36' in live:options['Clean 36 · không dùng Leakage · '+f.name]=('standard','clean36',f)
        for kind in VARIANTS:
            if kind in live:options[LABELS[kind]+' · '+f.name]=('official',kind,f)
    if d:options['CSV gốc đang nạp · nghiên cứu thông thường']=('standard','raw',None)
    elif DATA_FILE.is_file():options['CSV gốc đi kèm · nghiên cứu thông thường']=('standard','raw',None)
    for f in sorted(root.glob('*')):
        if f.is_dir() and (f/'preprocessing_config.json').is_file() and (f/'row_ids.csv').is_file() and not (f/'dataset_metadata.json').is_file():options['CSV cũ đã lưu: '+f.name]=('standard','legacy',f)
    if analysis:options={label:v for label,v in options.items() if v[0] not in ('leakage_a','leakage_b','cleaning_clean') and v[1]!='legacy'}
    if not options:st.warning('Nạp CSV hoặc lưu phiên bản ở Menu 02.');return None
    if not analysis and st.session_state.get('m3_pending'):
        wanted=st.session_state['m3_pending']['source_label']
        if wanted in options:st.session_state[key]=wanted
        else:st.warning('Nguồn của cấu hình Menu 03 không còn khả dụng.');st.session_state.pop('m3_pending',None)
    if st.session_state.get(key) not in options:st.session_state.pop(key,None)
    label=st.selectbox('Nguồn dữ liệu và chế độ huấn luyện',list(options),key=key);mode,kind,folder=options[label]
    try:
        if folder and kind!='legacy':
            a,b,m,cfg=load_pair(folder);raw=None
            if d and d['sha']==m['source_sha256'] and frame_hash(d['df'])==m['raw_hash']:raw=d['df']
            elif DATA_FILE.is_file():
                candidate=pd.read_csv(DATA_FILE,low_memory=False)
                if digest(DATA_FILE)==m['source_sha256'] and frame_hash(candidate)==m['raw_hash']:raw=candidate
            if raw is None:raise ValueError('Nạp đúng CSV gốc của phiên bản tại Menu 01 để tạo/kiểm chứng Shared Split.')
            if kind=='single':
                from services.single_csv_service import direct_source
                entry,_=verify_export(folder,kind);src=direct_source(folder,m,mode);df=a.drop(columns=cfg['leak_selection'])
                st.caption(f"CSV thực tế: {entry['filename']} · {entry['rows']:,} dòng × {entry['columns']:,} cột · sử dụng trực tiếp khi huấn luyện.")
                return df,cfg['config'],cfg.get('cleaning_actions',[]),src,folder.name+'_'+mode+'_single',(raw,b,m)
            df={'raw':raw,'clean36':a,'clean34':b}.get(kind,b);src={'name':m['source_name'] if kind=='raw' else VARIANTS[kind][0] if kind in VARIANTS else FILES[kind],'kind':kind,'folder':folder.name,'version_id':m['version_id'],'source_sha256':m['source_sha256'],'raw_hash':m['raw_hash'],'common_hash':m['common_hash'],'pair_hashes':m['hashes'],'experiment_mode':mode}
            if kind in FILES:
                entry,_=verify_export(folder,kind)
                if m.get('published_cleaning'):
                    src.update(export_sha256=m['files'][entry['filename']],export_fit_hash=m['published_cleaning']['fit_hash'],representation='refit_recipe')
                    st.caption('CSV sạch định dạng cũ có các phép xử lý học tham số từ tập Fit. Hệ thống giữ dữ liệu trước biến đổi để tái tạo phép xử lý theo tập học tương ứng.')
            if kind in VARIANTS:
                entry,_=verify_export(folder,kind);src.update(variant=kind,export_sha256=entry['sha256'],export_fit_hash=entry['fit_hash'],export_columns=entry['columns'],export_rows=entry['rows'],parent_kind='clean34',representation='refit_recipe')
                st.caption(f"CSV định dạng cũ: {entry['rows']:,} dòng × {entry['columns']:,} cột. Hệ thống phân tích thuộc tính gốc và tái tạo phép biến đổi trên tập học tương ứng. Tạo CSV mới tại Menu 02 để huấn luyện trực tiếp.")
            return df,({'features':cfg['config'].get('features')} if kind=='raw' else cfg['config']),([] if kind=='raw' else cfg.get('cleaning_actions',[])),src,folder.name+'_'+mode+('_'+kind if kind in VARIANTS else ''),(raw,b,m)
        if kind=='raw':
            df=d['df'] if d else pd.read_csv(DATA_FILE,low_memory=False);src={'name':d['name'] if d else DATA_FILE.name,'kind':'raw','experiment_mode':mode};return df,{},[],src,frame_hash(df)[:24]+'_raw',None
        df,meta,name=read_saved(str(folder),tuple((f.name,f.stat().st_mtime_ns,f.stat().st_size) for f in sorted(folder.iterdir()) if f.is_file()));return df,meta['config'],meta.get('cleaning_actions',[]),{'name':name,'kind':'saved','folder':folder.name,'source_sha256':meta.get('source_sha256'),'experiment_mode':mode},folder.name,None
    except Exception as ex:st.error(f'Không đọc được phiên bản: {ex}');return None

def params_ui(alg,k):
    a,b=st.columns(2); p={}
    cw=lambda: b.selectbox('class_weight — trọng số lớp',[None,'balanced'],format_func=lambda v:'Không' if v is None else v,key=k+'cw')
    if alg=='Logistic Regression':
        p['C']=a.number_input('C — nghịch đảo regularization',.0001,1000.,1.,key=k+'C');p['solver']=b.selectbox('solver',['lbfgs','liblinear','saga'],key=k+'solver');p['max_iter']=a.number_input('max_iter',100,10000,1000,100,key=k+'iter');p['class_weight']=cw();st.caption('Regularization L2 mặc định của scikit-learn; C càng nhỏ thì regularization càng mạnh.')
    elif alg=='KNN':
        p['n_neighbors']=a.number_input('n_neighbors — K',1,501,15,1,key=k+'n');p['weights']=b.selectbox('weights',['uniform','distance'],key=k+'weight');p['metric']=a.selectbox('metric',['minkowski','euclidean','manhattan','cosine'],key=k+'metric');p['p']=b.selectbox('p (chỉ dùng cho Minkowski)',[1,2],index=1,key=k+'p');p['algorithm']='brute';st.caption('Tìm láng giềng bằng brute force; dữ liệu lớn có thể dự đoán chậm.')
    elif alg in ['Decision Tree','Random Forest']:
        p['criterion']=a.selectbox('criterion',['gini','entropy','log_loss'],key=k+'crit');depth=b.number_input('max_depth (0 = không giới hạn)',0,100,15,1,key=k+'dep');p['max_depth']=int(depth) or None;p['min_samples_split']=a.number_input('min_samples_split',2,1000,2,1,key=k+'split');p['min_samples_leaf']=b.number_input('min_samples_leaf',1,1000,2,1,key=k+'leaf');p['class_weight']=cw()
        if alg=='Random Forest':p['n_estimators']=a.number_input('n_estimators — số cây',10,1000,100,10,key=k+'trees');p['max_features']=b.selectbox('max_features',['sqrt','log2',None],format_func=lambda v:'Tất cả' if v is None else v,key=k+'mf');p['bootstrap']=a.checkbox('bootstrap — lấy mẫu có hoàn lại',True,key=k+'boot')
    else:
        p['variant']=a.selectbox('Biến thể SVM',['LinearSVC','SVC'],format_func=lambda x:'LinearSVC — tuyến tính, phù hợp dữ liệu lớn' if x=='LinearSVC' else 'SVC — hỗ trợ kernel',key=k+'variant');p['C']=b.number_input('C',.0001,1000.,1.,key=k+'C');p['class_weight']=cw()
        if p['variant']=='SVC':
            p['kernel']=a.selectbox('kernel',['rbf','linear','poly','sigmoid'],key=k+'kernel');p['gamma']=b.selectbox('gamma',['scale','auto'],key=k+'gamma');p['degree']=a.number_input('degree (poly)',2,5,3,key=k+'degree');p['cache_size']=256;p['max_iter']=b.number_input('max_iter (-1 = không giới hạn)',-1,1000000,-1,1,key=k+'max')
        else:p['max_iter']=a.number_input('max_iter',1000,50000,5000,1000,key=k+'maxlinear')
    return p

def display_metrics(run):
    st.subheader('04.7. Kết quả đánh giá (Model Evaluation)');metrics=run['metrics'];m=run['metadata'];st.caption(f"{m['algorithm']} · {m['source'].get('name','')} · {len(m['features'])} thuộc tính gốc")
    st.info('Validation: mô hình fit trên phần Fit của Training. Training và Testing: mô hình cuối fit trên toàn bộ Training. Dùng Validation để chọn cấu hình; Testing chỉ để kiểm chứng, không tối ưu lặp lại.')
    if m.get('direct_training'):
        detail=m['direct_training'];st.caption('Huấn luyện trực tiếp CSV đã xác minh; bộ biến đổi cố định học từ Fit.')
        for col,(label,value) in zip(st.columns(4),[('Cột nguồn',m['source']['source_columns']),('Cột CSV',m['source']['export_columns']),('Thuộc tính chọn',len(m['features'])),('Cột vào thuật toán',detail['input_columns'])]):col.metric(label,value)
        with st.expander('Các cột thực tế và bước xử lý còn thiếu'):st.json(detail,expanded=False)
    elif m.get('input_columns'):st.caption(f"Số cột thực tế vào thuật toán: {m['input_columns']:,}")
    kind=st.radio('Tập đánh giá',['Testing','Validation','Training'],horizontal=True,key='m4_eval_kind');r=metrics[kind]
    for col,k in zip(st.columns(4),['Accuracy','Precision','Recall','F1-score']):col.metric(k,f'{r[k]:.2%}')
    st.caption('Precision, Recall, F1-score: lớp dương 1 (Hủy), average=binary, zero_division=0.')
    cm=np.asarray(r['Confusion Matrix']);tn,fp,fn,tp=cm.ravel();left,right=st.columns([1,1])
    with left:
        fig=px.imshow(cm,text_auto=True,x=['Không hủy (0)','Hủy (1)'],y=['Không hủy (0)','Hủy (1)'],labels={'x':'Dự đoán','y':'Thực tế','color':'Số mẫu'},color_continuous_scale='Blues',title=f'Ma trận nhầm lẫn — {kind}');show(fig,'m4_matrix_'+kind)
        st.dataframe(pd.DataFrame({'TN':[tn],'FP':[fp],'FN':[fn],'TP':[tp]}),hide_index=True,use_container_width=True)
    with right:
        st.markdown('**Đối chiếu công thức với kết quả**');st.latex(r'Accuracy=\frac{TP+TN}{TP+TN+FP+FN}');st.write(f'({tp}+{tn}) / {cm.sum()} = {r["Accuracy"]:.6f}');st.latex(r'Precision=\frac{TP}{TP+FP},\quad Recall=\frac{TP}{TP+FN}');st.write(f'Precision = {tp}/{tp+fp} = {r["Precision"]:.6f}; Recall = {tp}/{tp+fn} = {r["Recall"]:.6f}');st.latex(r'F_1=\frac{2TP}{2TP+FP+FN}');st.write(f'{2*tp}/{2*tp+fp+fn} = {r["F1-score"]:.6f}');st.caption('Mẫu số 0 được quy ước trả về 0 theo zero_division=0.')
    report=pd.DataFrame(r['classification_report']).T.drop(index='accuracy',errors='ignore');st.dataframe(report,use_container_width=True)
    comparison=pd.DataFrame([{ 'Tập':k,**{x:v[x] for x in ['Accuracy','Precision','Recall','F1-score']}} for k,v in metrics.items()]);st.dataframe(comparison,hide_index=True,use_container_width=True);show(px.bar(comparison.melt(id_vars='Tập',var_name='Chỉ số',value_name='Giá trị'),x='Chỉ số',y='Giá trị',color='Tập',barmode='group',range_y=[0,1],title='So sánh các tập đánh giá'),'m4_scores')
    st.markdown('### ROC Curve và ROC-AUC')
    render_roc([(m['algorithm'],run)],kind,'m4_roc')
    token=st.session_state.get('m4_eval_token','legacy_session')
    def inputs():
        from core.selection.analysis import exact_frame
        df=exact_frame(run,[st.session_state.get('m4_eval_df')])
        if df is None:
            from views.best_model import candidates
            df=candidates(run)
        if df is None:raise ValueError('Không tìm được đúng CSV của lần huấn luyện.')
        return run['pipeline'],df
    with st.expander('Feature Importance — Mức độ quan trọng thuộc tính',expanded=True):
        render_importance(run,m['algorithm'],inputs,'m4_pi',token)
    with st.expander('Learning Curve (tùy chọn)'):
        render_learning(run,inputs,'m4_lc',token)
    with st.expander('Tối ưu ngưỡng quyết định theo chi phí nghiệp vụ (Threshold Tuning)'):
        st.caption('Chọn ngưỡng tối ưu hoàn toàn trên tập Validation, sau đó đối chiếu hiệu quả trên tập Testing độc lập.')
        c1, c2, c3 = st.columns(3)
        obj = c1.radio('Mục tiêu tối ưu', ['cost', 'f1'], format_func=lambda v: 'Giảm chi phí nghiệp vụ' if v == 'cost' else 'Tối đa F1-score', horizontal=True, key='m4_th_obj')
        cost_fp = c2.number_input('Chi phí báo nhầm (FP)', min_value=0.0, value=1.0, step=0.5, key='m4_th_fp', help='Ví dụ: chi phí gọi điện/email xác nhận khách không hủy.')
        cost_fn = c3.number_input('Chi phí bỏ sót đơn hủy (FN)', min_value=0.0, value=5.0, step=0.5, key='m4_th_fn', help='Ví dụ: thiệt hại phòng trống do khách hủy đột xuất.')
        try:
            from core.selection.analysis import optimize_threshold
            th = optimize_threshold(run, cost_fp=cost_fp, cost_fn=cost_fn, objective=obj)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric('Ngưỡng mặc định', f"{th['default_threshold']:.2f}")
            m2.metric('Ngưỡng tối ưu (Validation)', f"{th['best_threshold']:.4f}")
            m3.metric('Chi phí Testing (Tối ưu)', f"{th['testing']['optimized']['Cost']:,.1f}", delta=f"{-th['testing_cost_saved']:+,.1f}", delta_color='inverse')
            m4.metric('Tiết kiệm chi phí Testing', f"{th['testing_cost_saved_pct']:.2f}%")

            y_col = 'Validation Cost' if obj == 'cost' else 'Validation F1'
            fig_th = px.line(th['curve'], x='Ngưỡng', y=y_col, title=f'Đường cong {y_col} theo ngưỡng (Tập Validation)')
            fig_th.add_vline(x=th['default_threshold'], line_dash='dash', line_color='gray', annotation_text='Mặc định')
            fig_th.add_vline(x=th['best_threshold'], line_dash='solid', line_color='red', annotation_text='Tối ưu')
            show(fig_th, 'm4_th_curve_' + obj)

            td, to = th['testing']['default'], th['testing']['optimized']
            cmp_df = pd.DataFrame([
                {'Cấu hình (Testing)': f"Mặc định ({th['default_threshold']:.2f})", 'Accuracy': td['Accuracy'], 'Precision': td['Precision'], 'Recall': td['Recall'], 'F1-score': td['F1-score'], 'FP': td['FP'], 'FN': td['FN'], 'Tổng chi phí': td['Cost']},
                {'Cấu hình (Testing)': f"Tối ưu ({th['best_threshold']:.4f})", 'Accuracy': to['Accuracy'], 'Precision': to['Precision'], 'Recall': to['Recall'], 'F1-score': to['F1-score'], 'FP': to['FP'], 'FN': to['FN'], 'Tổng chi phí': to['Cost']},
            ])
            st.dataframe(cmp_df, hide_index=True, use_container_width=True)
        except Exception as ex:
            st.warning(f'Không thể tối ưu ngưỡng: {ex}')       
    st.write('Thời gian đo thực tế (giây)',m['timing_seconds']);st.write('Số mẫu và phân chia',m['split']['counts']);st.caption('Số nhóm nghiệp vụ trùng giữa Training và Testing: '+str(m['split']['group_overlap_train_test']))
    if m['warnings']:st.warning('Cảnh báo thư viện (kiểm tra hội tụ và chất lượng trước khi so sánh):\n'+'\n'.join(m['warnings']))
    with st.expander('Toàn bộ kết quả dự đoán theo từng tập'):
        p=run['predictions'];p=p[p.partition=={'Testing':'test','Training':'train','Validation':'validation'}[kind]];filter_mode=st.radio('Lọc',['Tất cả','Đúng','Sai'],horizontal=True,key='m4_pred_filter');
        if filter_mode!='Tất cả':p=p[(p.y_true==p.y_pred)==(filter_mode=='Đúng')]
        st.caption(f'{len(p):,} bản ghi. row_id là STT gốc 1-based.');size=st.selectbox('Dòng/trang',[100,500,1000],key='m4_ps');pages=max(1,math.ceil(len(p)/size));page=st.number_input('Trang',1,pages,1,key=f'm4_page_{kind}_{filter_mode}_{size}');st.dataframe(p.iloc[(page-1)*size:page*size],hide_index=True,use_container_width=True);st.download_button('Tải toàn bộ kết quả đang lọc',p.to_csv(index=False).encode('utf-8-sig'),file_name=f'predictions_{kind}.csv',key='m4_download_preds')

def apply_copy(df,k,mode="standard",source=None):
    m=st.session_state.get('m4_copy_pending')
    if not m:return
    if frame_hash(df)!=m.get('dataset_hash') or mode!=m.get('experiment_mode','standard') or (source and m.get('source',{}).get('kind')!=source.get('kind')):
        st.warning('Chọn đúng nguồn dữ liệu của lần chạy để sao chép cấu hình (Dataset Hash).')
        if st.button('Hủy sao chép',key='m4_cancel_copy'):st.session_state.pop('m4_copy_pending',None);st.rerun()
        return
    cfg={};features=m['features'];alg=m['algorithm'];sp=m['split'];p=m['parameters']
    from core.training.experiment_policy import allowed_features
    if not set(features)<=set(df) or not set(features)<=allowed_features(mode):st.error('Thuộc tính không tương thích.');st.session_state.pop('m4_copy_pending',None);return
    for r in m['preprocessing']:
        for section in ['missing','encoding','scaling']:cfg.setdefault(section,{})[r['column']]={'method':r[section]}
        if r.get('outlier'):cfg.setdefault('outliers',{})[r['column']]=r['outlier']
    for suffix,value in {'test':int(round(sp['test_ratio']*100)),'val':int(round(sp['validation_ratio_of_train']*100)),'seed':sp['seed'],'group':'Theo nhóm nghiệp vụ (khuyến nghị)' if sp['grouped'] else 'Ngẫu nhiên phân tầng theo nhãn','sample':bool(sp.get('sample_limit')),'alg':alg,'usecfg':True}.items():st.session_state[k+suffix]=value
    from core.features.analysis import training_candidates,METHODS
    eligible=training_candidates(df,mode);sel=m.get('feature_selection',{})
    if features==eligible:
        st.session_state[k+'feature_mode']='Toàn bộ thuộc tính'
    elif sel.get('mode')=='top' and sel.get('method') in METHODS and mode!='leakage_a':
        st.session_state[k+'feature_mode']='Top K thuộc tính';st.session_state[k+'rank_method']=sel['method'];st.session_state[k+'top_k']=len(features)
    else:
        st.session_state[k+'feature_mode']='Toàn bộ thuộc tính'
        st.warning('Lần chạy cũ chọn tập X thủ công. Menu 04 nay chỉ hỗ trợ Toàn bộ hoặc Top K; danh sách X cũ không được sao chép. Hãy kiểm tra lại trước khi huấn luyện.')
    st.session_state[k+'copy_expected']=list(features)
    if sp.get('sample_limit'):st.session_state[k+'limit']=sp['sample_limit']
    mapping={'C':'C','solver':'solver','class_weight':'cw','n_neighbors':'n','weights':'weight','metric':'metric','p':'p','criterion':'crit','max_depth':'dep','min_samples_split':'split','min_samples_leaf':'leaf','n_estimators':'trees','max_features':'mf','bootstrap':'boot','variant':'variant','kernel':'kernel','gamma':'gamma','degree':'degree','max_iter':'max' if alg=='SVM' and p.get('variant')=='SVC' else 'maxlinear' if alg=='SVM' else 'iter'}
    for name,value in p.items():
        if name in mapping:st.session_state[k+alg+mapping[name]]=0 if name=='max_depth' and value is None else value
    st.session_state['m4_copied']={'token':k,'config':cfg,'actions':m.get('fixed_actions',[]),'run_id':m['run_id']};st.session_state[k+'copy_override']=True
    st.session_state.pop('m4_copy_pending',None);st.success('Đã nạp cấu hình '+m['run_id']+'. Kiểm tra trước khi huấn luyện; Mã hóa và chuẩn hóa theo nguồn CSV đã chọn.')

def render():
    st.title('04. Huấn luyện mô hình');st.caption('Model Training')
    tabs=st.tabs(['01–05. Cấu hình','06–07. Huấn luyện & đánh giá','08. Lưu lần huấn luyện'])
    with tabs[0]:
        st.subheader('04.1. Lựa chọn dữ liệu');src=source_selector()
        if src:
            df,cfg,actions,source,token,pair=src;mode=source.get("experiment_mode","standard");k='m4_'+token[:100];st.write(f'{len(df):,} bản ghi · {len(df.columns)} thuộc tính');st.caption('CSV gốc được giữ nguyên. CSV mới sử dụng bộ chia đã lưu tại Menu 02. Với dữ liệu cũ, chọn cùng phiên bản nguồn, tỷ lệ, seed và phương pháp chia để tái sử dụng bộ chia chung.')
            if TARGET not in df:st.error('Thiếu is_canceled.');return
            apply_copy(df,k,mode,source)
            from core.features.analysis import (METHODS,candidates,training_candidates,partitions,resolve_ranking,ranked_eligible,top_k_features)
            from core.data.data_dictionary import LEAK
            from core.training.engine import id_hash
            pending=st.session_state.pop('m3_pending',None)
            if pending:
                if pending['token']!=token or pending['dataset_hash']!=frame_hash(df) or pending['source']!=source:
                    st.error('Nguồn dữ liệu Menu 03 đã thay đổi; không áp dụng.')
                else:
                    sp=pending['settings'];eligible=training_candidates(df,mode)
                    for suffix,value in {'test':sp['test'],'val':sp['val'],'seed':sp['seed'],'group':'Theo nhóm nghiệp vụ (khuyến nghị)' if sp['grouped'] else 'Ngẫu nhiên phân tầng theo nhãn','sample':sp['limit'] is not None}.items():st.session_state[k+suffix]=value
                    if sp['limit'] is not None:st.session_state[k+'limit']=sp['limit']
                    st.session_state[k+'feature_mode']='Toàn bộ thuộc tính' if set(pending['features'])==set(eligible) else 'Top K thuộc tính'
                    st.session_state[k+'rank_method']=pending['method'];st.session_state[k+'top_k']=len(pending['features'])
                    st.session_state[k+'transfer_expected']=list(pending['features']);st.session_state.pop(k+'copy_expected',None)
            direct=source.get('representation')=='direct_csv'
            if direct:
                sp=source['split_settings']
                for suffix,value in {'test':sp['test'],'val':sp['val'],'seed':sp['seed'],'group':'Theo nhóm nghiệp vụ (khuyến nghị)' if sp['grouped'] else 'Ngẫu nhiên phân tầng theo nhãn','sample':sp['limit'] is not None,'limit':sp['limit']}.items():
                    if value is not None:st.session_state[k+suffix]=value
                st.info('CSV đã lưu có bộ chia cố định. Muốn đổi số dòng hoặc tỷ lệ, xuất CSV mới với cấu hình tương ứng tại Menu 02.')
            st.subheader('04.2. Phân chia Training / Validation / Testing');a,b,c=st.columns(3);test=a.slider('Testing (%)',10,40,20,5,key=k+'test',disabled=direct);val=b.slider('Validation trong Training (%)',10,40,20,5,key=k+'val',disabled=direct);seed=c.number_input('Random State',0,2147483647,42,1,key=k+'seed',disabled=direct);grouped=st.radio('Phương pháp chia',['Theo nhóm nghiệp vụ (khuyến nghị)','Ngẫu nhiên phân tầng theo nhãn'],key=k+'group',disabled=direct).startswith('Theo nhóm');st.caption('Chia nhóm theo các cột nghiệp vụ ít nguy cơ, không dùng nhãn. Tỷ lệ thực tế có thể lệch tỷ lệ đặt; giảm trùng nhóm giữa các tập nhưng chưa đảm bảo tránh mọi dạng rò rỉ hoặc đánh giá theo thời gian.')
            limit=None
            scope_col,limit_col=st.columns([2,1])
            if scope_col.radio('Phạm vi số dòng',[False,True],format_func=lambda v:'Nhập số dòng' if v else 'Toàn bộ dữ liệu',horizontal=True,key=k+'sample',disabled=direct):
                limit=limit_col.number_input('Số dòng mẫu',min_value=min(100,len(df)),max_value=len(df),value=min(10000,len(df)),step=1,key=k+'limit',disabled=direct);st.warning('Chỉ so sánh trực tiếp với thực nghiệm có cùng dữ liệu và chỉ số phân chia.')
            settings={'test':test,'val':val,'seed':int(seed),'grouped':grouped,'limit':limit}
            st.subheader('04.3. Lựa chọn thuộc tính');eligible=training_candidates(df,mode)
            choices=['Top K thuộc tính','Toàn bộ thuộc tính']
            if mode=='leakage_a':
                st.warning('Chỉ nghiên cứu Data Leakage; cần cả hai cột trạng thái cuối. Top K không áp dụng trong chế độ này.')
                if st.session_state.get(k+'feature_mode')=='Top K thuộc tính':st.session_state[k+'feature_mode']=choices[1]
            feature_mode=st.radio('Phạm vi thuộc tính',choices,index=1,horizontal=True,disabled=mode=='leakage_a',key=k+'feature_mode',format_func=lambda v:('1. ' if v==choices[0] else '2. ')+v)
            features=eligible if feature_mode==choices[1] else [];selection=None;rank_context=None
            st.caption('Không dùng nhãn, định danh và thuộc tính chưa xác minh thời điểm ghi nhận. Chỉ Leakage A được dùng hai cột rò rỉ trực tiếp.')
            if feature_mode==choices[0]:
                method_col,count_col=st.columns([2,1])
                method=method_col.selectbox('Phương pháp xếp hạng',METHODS,key=k+'rank_method')
                rank_fields=candidates(df,mode)
                try:
                    with st.spinner('Đang kiểm tra hoặc tính xếp hạng trên Fit...'):
                        rank_context,origin=resolve_ranking(df,source,token,pair,settings,method,rank_fields,st.session_state.get('m3_analyses'),st.session_state.get('m4_ranking'))
                    st.session_state['m4_ranking']=rank_context
                except Exception as ex:st.error('Không thể xếp hạng: '+str(ex))
                if rank_context is not None:
                    z=ranked_eligible(rank_context['ranking'],eligible);n=len(z)
                    st.caption('Tái sử dụng kết quả Menu 03.' if origin=='menu03' else 'Xếp hạng bằng cùng hàm Menu 03 trên Fit của cấu hình hiện tại.')
                    if n:
                        topkey=k+'top_k'
                        if topkey in st.session_state:st.session_state[topkey]=max(1,min(n,int(st.session_state[topkey])))
                        count=count_col.number_input('Số lượng thuộc tính (K)',min_value=1,max_value=n,value=min(5,n),step=1,key=topkey)
                        features=top_k_features(rank_context['ranking'],eligible,int(count))
                        st.dataframe(z.iloc[:int(count)][['Thuộc tính','Điểm','Độ lớn']].reset_index(drop=True),hide_index=True,use_container_width=True)
                        selection={'mode':'top','method':method,'k':int(count),'selection_id':'TOPK_'+rank_context['sig'][:16]+'_'+str(count),'fit_hash':id_hash(rank_context['ids']['fit'])}
                    else:st.warning('Không có thuộc tính đủ điều kiện có điểm xếp hạng. Chọn Toàn bộ hoặc phương pháp khác.')
            st.caption(f'{len(features)} thuộc tính được sử dụng.')
            with st.expander('Danh sách thuộc tính đầu vào'):
                st.dataframe(pd.DataFrame({'Thuộc tính':features,'Ý nghĩa':[describe_field(c)[0] for c in features]}),hide_index=True,use_container_width=True)
            for expected_key in (k+'transfer_expected',k+'copy_expected'):
                expected=st.session_state.get(expected_key)
                if expected is not None and features:
                    if list(features)!=expected:
                        st.warning('Danh sách hiện tại khác danh sách chuyển/sao chép trước đó. Chỉ Toàn bộ hoặc Top K được dùng; kiểm tra danh sách trên trước khi bắt đầu.')
                    else:st.caption('Danh sách thuộc tính khớp cấu hình chuyển/sao chép.')
            confirmed=True
            st.subheader('04.4–04.5. Thuật toán và siêu tham số');alg=st.selectbox('Thuật toán',ALGORITHMS,key=k+'alg');params=params_ui(alg,k+alg);st.subheader('Pipeline tiền xử lý tự động');actual_cfg={a:b for a,b in copy.deepcopy(cfg).items() if a not in ('encoding','scaling')};copied=st.session_state.get('m4_copied');active_actions=actions
            if not direct and mode=='standard' and copied and copied['token']==k and st.checkbox('Dùng Pipeline sao chép từ '+copied['run_id'],value=True,key=k+'copy_override'):
                actual_cfg=copy.deepcopy(copied['config']);active_actions=copied['actions']
            from services.transform_export_service import recipe_config,VARIANTS
            actual_cfg,scale_default=recipe_config(actual_cfg,source['kind'])
            if direct:
                scale_default=('Standard' if source['scaling'] else 'None') if source['encoding'] or source['scaling'] else None
                st.info('Dùng trực tiếp '+source['name']+'; chỉ bổ sung các bước chưa thực hiện (nếu cần). Không fit lại bộ biến đổi đã xuất.')
            if source['kind'] in VARIANTS:st.info('CSV '+source['name']+' · '+('One-Hot + StandardScaler' if VARIANTS[source['kind']][2] else 'One-Hot, không chuẩn hóa')+'. Tái tạo từ Clean 34 trên tập học hiện tại; không biến đổi hai lần. Scaled được mã hóa danh mục còn lại.')
            try:effective=effective_config(features,alg,actual_cfg,scale_default);st.dataframe(pd.DataFrame([{**r,'outlier':r['outlier'].get('method','Giữ nguyên')} for r in effective]),hide_index=True,use_container_width=True)
            except Exception as ex:st.error(str(ex));return
            st.caption('Các tham số chỉ học trên tập Fit. CSV mới dùng bộ biến đổi đã lưu; CSV cũ hoặc gốc dùng Pipeline theo cấu hình hiện có.' if direct else 'Pipeline chuẩn hóa kiểu dữ liệu, xử lý giá trị thiếu, mã hóa biến danh mục hoặc xử lý ngoại lai và chuẩn hóa biến số khi cần. Cấu hình đã lưu được ưu tiên. Các bước cần học tham số chỉ sử dụng tập học tương ứng, không học từ Testing.')
            if alg in ['KNN','SVM'] and (limit or len(df))>20000:st.warning('KNN hoặc SVC dùng hàm kernel có thể tốn nhiều bộ nhớ và thời gian với dữ liệu lớn. Có thể chọn mẫu phân tầng hoặc LinearSVC (đối với SVM); hệ thống không tự giảm số dòng.')
            if st.button('Bắt đầu huấn luyện',type='primary',disabled=not features or not confirmed or (mode=='leakage_a' and not LEAK<=set(features)),key=k+'go'):
                bar=st.progress(0,text='Bắt đầu');
                try:
                    sid=None;shared=None
                    if pair:
                        from core.training.split_manager import shared_split,PARTS
                        sid,parts=shared_split(*pair,test/100,val/100,int(seed),grouped,limit);prefix='raw' if source['kind']=='raw' else 'clean';shared={k:parts[prefix+'_'+k] for k in PARTS}
                    if selection:
                        psid,pids=partitions(df,source,pair,settings)
                        if psid!=rank_context['sid'] or any(id_hash(pids[p])!=id_hash(rank_context['ids'][p]) for p in pids):raise ValueError('Bộ chia không khớp bảng xếp hạng. Tính lại Top K.')
                        if features!=top_k_features(rank_context['ranking'],eligible,selection['k']):raise ValueError('Danh sách Top K không khớp bảng xếp hạng.')
                    result=train_experiment(df,features,alg,params,actual_cfg,active_actions,source,test/100,val/100,int(seed),grouped,limit,scale_default,lambda pct,msg:bar.progress(pct,text=msg),experiment_mode=mode,shared_ids=shared,shared_split_id=sid)
                    if selection and any(result['metadata']['split_hashes'][p]!=id_hash(rank_context['ids'][p]) for p in rank_context['ids']):raise ValueError('Bộ chia huấn luyện không khớp bảng xếp hạng.')
                    result['metadata']['feature_selection']=selection or {'mode':'all','k':len(features),'fit_hash':result['metadata']['split_hashes']['fit']}
                    st.session_state['m4_result']=result;st.session_state['m4_eval_df']=df;st.session_state['m4_eval_token']=uuid.uuid4().hex;st.session_state.pop('m4_pi_result',None);st.session_state.pop('m4_lc_result',None);st.session_state.pop('m4_saved_id',None);st.success('Huấn luyện hoàn thành. Mở tab kết quả. Các lần đã lưu không bị ghi đè.')
                except Exception as ex:bar.empty();st.error(f'Huấn luyện thất bại: {ex}. Kết quả thành công trước đó (nếu có) vẫn được giữ.')
        run=st.session_state.get('m4_result')
    with tabs[1]:
        if run:display_metrics(run)
        else:st.info('Chưa có lần huấn luyện thành công.')
    with tabs[2]:
        st.subheader('04.8. Lưu lần huấn luyện');
        if run:
            st.write(run['metadata']['algorithm'],run['metadata']['source']);st.caption('Lưu Pipeline, tham số, thuộc tính, chỉ số, ma trận, STT phân chia và dự đoán. Không lưu họ tên, email, điện thoại hay số thẻ.')
            a,b=st.columns([1,2]);name=a.text_input('Tên lần huấn luyện',value=run['metadata']['algorithm'],key='m4_save_name');notes=b.text_area('Ghi chú',key='m4_notes');already=st.session_state.get('m4_saved_id')
            if already:st.success('Đã lưu: '+already)
            if st.button('Lưu lần huấn luyện',disabled=bool(already),type='primary',key='m4_save'):
                try:rid=save_run(run,name,notes);st.session_state['m4_saved_id']=rid;st.success('Đã lưu: '+rid);st.rerun()
                except Exception as ex:st.error(f'Không lưu được: {ex}')
        else:st.info('Chưa có mô hình để lưu.')
        rows=list_runs();st.markdown('**Các lần đã lưu trên máy**');
        if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        else:st.caption('Kho mô hình chưa có dữ liệu.')
        st.caption('Menu 05 và 06 đọc trực tiếp các lần đã lưu.')
