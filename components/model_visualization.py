"""Shared visualizers for Menu 04 and Menu 05; no refit."""
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.special import expit
from sklearn.tree import export_text
from core.visualization.inspection import (fitted,linear_table,tree_path,forest_probabilities,neighbors,neighbor_projection,tree_dot,tree_figure,dense,decision_slice)

COLORS={'0':'#4F46E5','1':'#EA580C'}
def chart(fig,key,height=390):
    fig.update_layout(template='plotly_white',height=height,margin=dict(l=30,r=30,t=65,b=45),font=dict(size=13),legend_title_text='')
    fig.update_xaxes(automargin=True);fig.update_yaxes(automargin=True)
    st.plotly_chart(fig,use_container_width=True,key=key,config={'displaylogo':False,'scrollZoom':True,'toImageButtonOptions':{'format':'png','filename':key,'scale':2}})

def table(f,key):
    st.dataframe(f,hide_index=True,use_container_width=True,height=min(480,38+35*len(f)))
    st.download_button('Tải bảng CSV',f.to_csv(index=False).encode('utf-8-sig'),file_name=key+'.csv',key=key+'_csv')

def bars(f,col,key,title):
    top=f.iloc[f[col].abs().sort_values(ascending=False).index[:25]].sort_values(col)
    fig=px.bar(top,x=col,y='Thuộc tính',orientation='h',title=title,color=col,color_continuous_scale='RdBu_r' if (top[col]<0).any() else 'Blues')
    chart(fig,key,max(420,len(top)*23+100));table(f,key+'_all')

def sample(run,key):
    ex=run.get('test_examples');
    if ex is None or ex.empty:
        st.info('Lần chạy cũ chưa lưu mẫu Testing. Vẫn xem được cấu trúc toàn cục; phần giải thích từng mẫu cần dữ liệu đúng phiên bản. Không tự huấn luyện lại.');return None
    i=st.selectbox('Mẫu Testing (STT gốc)',list(range(len(ex))),format_func=lambda j:str(int(ex.index[j])+1),key=key+'_sample')
    x=ex.iloc[[i]];st.dataframe(x,hide_index=True,use_container_width=True);p=run['predictions'];row=p[(p.partition=='test')&(p.row_id==int(x.index[0])+1)]
    if not row.empty:st.caption(f"Nhãn thực tế: {row.iloc[0].y_true} · Dự đoán đã lưu: {row.iloc[0].y_pred}")
    return x

def tree_view(tree,names,z,key):
    st.write(f'Độ sâu thật: {tree.get_depth()} · Số nút: {tree.tree_.node_count} · Số lá: {tree.get_n_leaves()} · Tiêu chí: {tree.criterion}')
    depth=st.slider('Độ sâu hiển thị (không thay đổi mô hình)',1,5,3,key=key+'_depth')
    mode=st.radio('Kiểu hiển thị',['Sơ đồ tương tác','Ảnh khoa học PNG/SVG','Quy tắc văn bản'],horizontal=True,key=key+'_mode')
    if mode=='Sơ đồ tương tác':
        dot=tree_dot(tree,names,depth);st.graphviz_chart(dot,use_container_width=True);st.download_button('Tải Graphviz DOT',dot,file_name=key+'.dot',key=key+'_dot')
    elif mode=='Ảnh khoa học PNG/SVG':
        fig=tree_figure(tree,names,depth);st.pyplot(fig,use_container_width=True); buf=io.BytesIO();fig.savefig(buf,format='svg',bbox_inches='tight');st.download_button('Tải cây SVG',buf.getvalue(),file_name=key+'.svg',mime='image/svg+xml',key=key+'_svg')
        buf=io.BytesIO();fig.savefig(buf,format='png',dpi=160,bbox_inches='tight');st.download_button('Tải cây PNG',buf.getvalue(),file_name=key+'.png',mime='image/png',key=key+'_png')
    else:st.code(export_text(tree,feature_names=names,max_depth=depth),language='text')
    st.caption('Các nút bị cắt bởi giới hạn hiển thị không phải nút lá thực. Tên và ngưỡng thuộc không gian sau biến đổi.')
    if z is not None:
        st.markdown('**Đường đi thực tế từ gốc đến lá**');f=tree_path(tree,z,names);table(f,key+'_path');st.write('Nút lá:',int(tree.apply(z)[0]),'· Xác suất tại lá:',tree.predict_proba(z)[0].tolist())

def render_model(run,key='viz',prediction_input=None):
    pipe,pre,m,names=fitted(run);alg=run['metadata']['algorithm'];st.subheader('Cấu trúc mô hình — '+alg);st.caption(f'{len(names):,} cột sau biến đổi. Mọi hệ số/cây/khoảng cách đều từ mô hình đã fit; không huấn luyện lại.')
    # Choose one subsection, avoid producing all heavy charts at every rerun.
    if prediction_input is not None:
        x=prediction_input;st.caption('Giải thích đơn đặt phòng vừa nhập; không sử dụng mẫu Testing.')
    else:
        scope=st.radio('Nội dung',['Cấu trúc & biểu đồ','Giải thích một mẫu Testing'],horizontal=True,key=key+'_scope');x=sample(run,key) if scope.startswith('Giải thích') else None
        if scope.startswith('Giải thích') and x is None:return
    z=pre.transform(x) if x is not None else None
    if x is not None:
        prediction=int(pipe.predict(x)[0]);st.metric('Nhãn mô hình hiện tại',str(prediction)+' — '+('Hủy' if prediction else 'Không hủy'))
        if hasattr(m,'predict_proba'):st.metric('P(hủy) từ mô hình',f'{m.predict_proba(z)[0,list(m.classes_).index(1)]:.2%}')
        if prediction_input is None:
            saved=run['predictions'];r=saved[(saved.partition=='test')&(saved.row_id==int(x.index[0])+1)]
            if not r.empty and int(r.iloc[0].y_pred)!=prediction:st.warning('Dự đoán từ mẫu đọc lại khác kết quả lưu. Không coi đây là bản giải thích của lần chạy gốc.');return
    if alg=='Logistic Regression':
        st.latex(r'z=b+\sum_i w_i x_i,\quad P(y=1|x)=\frac{1}{1+e^{-z}}')
        f=linear_table(m,names,z);b=float(m.intercept_[0]);st.write('Intercept:',b)
        if z is None:bars(f,'Hệ số',key+'_coef','Hệ số Logistic — 25 lớn nhất theo trị tuyệt đối')
        else:
            v=float(m.decision_function(z)[0]);st.write(f'Logit = {b:.8g} + {f["Đóng góp"].sum():.8g} = {v:.8g}');bars(f,'Đóng góp',key+'_contrib','Đóng góp wᵢxᵢ (không gian đã biến đổi)')
        u=np.linspace(min(-8,v-1) if z is not None else -8,max(8,v+1) if z is not None else 8,301);fig=go.Figure(go.Scatter(x=u,y=expit(u),name='Sigmoid'));fig.add_hline(y=.5,line_dash='dash');fig.add_vline(x=0,line_dash='dash');
        if z is not None:fig.add_scatter(x=[v],y=[expit(v)],mode='markers',marker=dict(size=13,color='#EA580C'),name='Đơn mới' if prediction_input is not None else 'Mẫu Testing')
        fig.update_layout(title='Hàm Sigmoid và ngưỡng 0,5',xaxis_title='Logit z',yaxis_title='P(hủy)');chart(fig,key+'_sig');st.caption('Hệ số/đóng góp phụ thuộc mã hóa và chuẩn hóa; không chứng minh nhân quả.')
    elif alg=='KNN':
        st.write({'K':m.n_neighbors,'metric':m.effective_metric_,'weights':m.weights,'Số mẫu fit':m.n_samples_fit_})
        if z is None:st.info('Chọn Giải thích một mẫu Testing để xem láng giềng thực, khoảng cách và biểu quyết.');return
        f=neighbors(run,z);f['Lớp']=f['Nhãn'].astype(str);chart(px.bar(f,x='Hạng',y='Khoảng cách',color='Lớp',color_discrete_map=COLORS,hover_data=['STT gốc','Trọng số'],title='Khoảng cách K láng giềng thực'),key+'_dist');table(f,key+'_neighbors');vote=f.groupby('Lớp',as_index=False)['Tỷ phần'].sum();chart(px.bar(vote,x='Lớp',y='Tỷ phần',color='Lớp',color_discrete_map=COLORS,title='Tỷ phần biểu quyết có trọng số'),key+'_vote');st.caption('Trọng số distance: 1/d; nếu có d=0, chỉ các điểm trùng có trọng số. Khoảng cách lấy trực tiếp từ kneighbors().')
        if st.checkbox('Chiếu PCA 2D các láng giềng (minh họa)',key=key+'_pca'):
            a=neighbor_projection(run,z);p=pd.DataFrame({'PC1':a[1:,0],'PC2':a[1:,1],'Lớp':f['Lớp'],'STT gốc':f['STT gốc']});fig=px.scatter(p,x='PC1',y='PC2',color='Lớp',color_discrete_map=COLORS,hover_data=['STT gốc'],title='PCA 2D: mẫu và các láng giềng đã chọn trong không gian đầy đủ');fig.add_scatter(x=[a[0,0]],y=[a[0,1]],mode='markers',marker=dict(symbol='diamond',size=15,color='#111827'),name='Đơn mới' if prediction_input is not None else 'Mẫu Testing');chart(fig,key+'_projection');st.caption('PCA chỉ chiếu K láng giềng đã tìm và mẫu; không thể dùng vị trí 2D để thay thế khoảng cách thật.')
    elif alg in ['Decision Tree','Random Forest']:
        if z is None:
            f=pd.DataFrame({'Thuộc tính':names,'Importance':m.feature_importances_});bars(f,'Importance',key+'_imp','Độ quan trọng theo giảm impurity');st.caption('Importance có thể thiên lệch với biến nhiều mức; không phải tác động nhân quả.')
        tree=m
        if alg=='Random Forest':
            trees=m.estimators_;st.write(f'{len(trees)} cây đã fit');f=pd.DataFrame({'Cây':np.arange(1,len(trees)+1),'Độ sâu':[t.get_depth() for t in trees],'Số lá':[t.get_n_leaves() for t in trees]});chart(px.histogram(f,x='Độ sâu',title='Phân bố độ sâu cây thành phần'),key+'_depth_hist');table(f,key+'_forest_stats')
            if z is not None:
                p=forest_probabilities(m,z);st.latex(r'P(y=1|x)=\frac{1}{T}\sum_{t=1}^{T}P_t(y=1|x)');st.write(f'Trung bình {len(p)} cây: {p["P(hủy)"].mean():.8f}');chart(px.bar(p,x='Cây',y='P(hủy)',range_y=[0,1],title='Xác suất hủy của từng cây').add_hline(y=p['P(hủy)'].mean(),line_dash='dash'),key+'_tree_prob');table(p,key+'_tree_scores')
            i=st.number_input('Cây thành phần',1,len(trees),1,key=key+'_tree');tree=trees[i-1]
        tree_view(tree,names,z,key+'_treeview')
    elif alg=='SVM':
        st.write({'Biến thể':type(m).__name__,'Kernel':getattr(m,'kernel','linear'),'C':m.C})
        if hasattr(m,'n_support_'):
            f=pd.DataFrame({'Lớp':m.classes_.astype(str),'Số vector hỗ trợ':m.n_support_});chart(px.bar(f,x='Lớp',y='Số vector hỗ trợ',color='Lớp',text_auto=True,title='Vector hỗ trợ theo lớp'),key+'_support');table(f,key+'_support_table')
        else:st.caption('LinearSVC không cung cấp danh sách vector hỗ trợ.')
        if hasattr(m,'coef_'):
            st.latex(r'f(x)=w^Tx+b');f=linear_table(m,names,z);bars(f,'Hệ số' if z is None else 'Đóng góp',key+'_svmcoef','Hệ số / đóng góp trên không gian biến đổi');st.write('Intercept:',float(m.intercept_[0]));
            if z is not None:
                norm=np.linalg.norm(dense(m.coef_)[0]);score=float(m.decision_function(z)[0]);st.write('Khoảng cách có dấu tới siêu phẳng:',score/norm if norm else 'Không xác định')
        if z is not None:
            score=float(m.decision_function(z)[0]);fig=go.Figure(go.Scatter(x=[score],y=[0],mode='markers',marker=dict(size=14),name='Đơn mới' if prediction_input is not None else 'Mẫu Testing'));fig.add_vline(x=0,line_dash='dash');fig.update_layout(title='Decision function thực tế (0 = biên quyết định)',xaxis_title='Điểm quyết định',yaxis=dict(visible=False));chart(fig,key+'_score');st.write('Decision score:',score)
        if z is not None:
            choices={r['column']:pre.output_indices_[f'f{i}'].start for i,r in enumerate(run['metadata']['preprocessing']) if r['type']=='numeric' and r['column'] not in ['arrival_date_year','arrival_date_week_number','arrival_date_day_of_month']}
            if len(choices)>=2 and st.checkbox('Vẽ lát cắt 2D của decision function thực tế',key=key+'_slice'):
                c1,c2=st.columns(2);a=c1.selectbox('Trục X',list(choices),key=key+'_sx');b=c2.selectbox('Trục Y',[c for c in choices if c!=a],key=key+'_sy');di=c1.number_input('Nửa khoảng X (đơn vị đã biến đổi)',min_value=.001,value=2.,key=key+'_dx');dj=c2.number_input('Nửa khoảng Y (đơn vị đã biến đổi)',min_value=.001,value=2.,key=key+'_dy');i,j=choices[a],choices[b]
                if st.button('Tính 625 điểm lát cắt',key=key+'_slice_calc'):
                    with st.spinner('Tính decision_function trên lưới...'):
                        ax,ay,scores=decision_slice(m,z,i,j,di,dj);fig=go.Figure(go.Contour(x=ax,y=ay,z=scores,colorscale='RdBu_r',zmid=0,colorbar=dict(title='Score'),contours=dict(showlabels=True)));fig.add_trace(go.Contour(x=ax,y=ay,z=scores,contours=dict(start=0,end=0,size=1,coloring='lines'),line=dict(color='#111827',width=3),showscale=False,name='Biên f=0'));d=dense(z)[0];fig.add_scatter(x=[d[i]],y=[d[j]],mode='markers',marker=dict(color='black',size=12,symbol='diamond'),name='Đơn mới' if prediction_input is not None else 'Mẫu Testing');fig.update_layout(title='Lát cắt có điều kiện của mô hình đã fit',xaxis_title=names[i],yaxis_title=names[j]);chart(fig,key+'_slice_chart',500)
                st.caption('Giữ mọi chiều còn lại tại giá trị mẫu, thay đổi hai chiều sau biến đổi. Điểm lưới có thể không phải đơn đặt phòng hợp lệ; đây không phải toàn bộ biên phân lớp hoặc PCA của SVM.')
        st.caption('Decision score không phải xác suất. Không vẽ biên phân lớp 2D giả của mô hình nhiều chiều.')
    with st.expander('Pipeline đã fit và tên cột'):
        st.json(run['metadata']['preprocessing']);table(pd.DataFrame({'Thuộc tính':names}),key+'_features');st.text(str(pipe))
