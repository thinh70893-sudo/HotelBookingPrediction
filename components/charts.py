import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
COLORS=['#4f46e5','#f97316','#94a3b8','#dc2626']

def show(fig,key,height=340):
    fig.update_layout(template='plotly_white',height=height, margin=dict(l=35,r=25,t=65,b=45),font=dict(family='Arial',size=13,color='#334155'),title_font_size=16,legend_title_text='')
    st.plotly_chart(fig,use_container_width=True,key=key,config={'displaylogo':False,'scrollZoom':True,'toImageButtonOptions':{'format':'png','filename':key,'scale':2}})
    with st.expander('Mở rộng biểu đồ / xem riêng'):
        # Streamlit's plotly element also offers native fullscreen where supported.
        st.caption('Dùng nút toàn màn hình của biểu đồ (nếu có) hoặc mở tệp HTML trong trình duyệt để xem toàn bộ.')
        st.download_button('Tải biểu đồ HTML tương tác',fig.to_html(full_html=True,include_plotlyjs=True),file_name=f'{key}.html',mime='text/html',key=f'html_{key}')
