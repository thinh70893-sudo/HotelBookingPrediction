import streamlit as st
from config.settings import MENU
ICONS=['▤','⚙','▥','◈','◷','⇄','★','▣','✓']

def navigation():
    if st.session_state.get('menu_index')==6:st.session_state['menu_index']=5
    with st.sidebar:
        compact=st.session_state.get('compact_nav',False)
        if st.button('↔' if compact else '↔  Thu gọn menu',key='nav_toggle',help='Đóng/mở chế độ menu biểu tượng',use_container_width=True):
            st.session_state['compact_nav']=not compact
            st.rerun()
        if not compact:
            st.markdown('### HOTEL BOOKING')
            st.caption('Dự đoán hủy đặt phòng · V6')
        if compact:
            st.markdown('<style>section[data-testid="stSidebar"][aria-expanded="true"]{width:84px!important;min-width:84px!important;max-width:84px!important;} section[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-left:6px;padding-right:6px;} section[data-testid="stSidebar"] [data-testid="stButton"] button{justify-content:center;padding:.25rem;}</style>',unsafe_allow_html=True)
            # Native sidebar collapse remains available; individual icon buttons expose labels on hover.
            for i,label in enumerate(MENU):
                if i==6:continue
                if st.button(ICONS[i],key=f'nav_icon_{i}',help=f'{i+1:02d}. {label}',use_container_width=True,type='primary' if st.session_state.get('menu_index',0)==i else 'secondary'):
                    st.session_state['menu_index']=i; st.rerun()
        else:
            for i,label in enumerate(MENU):
                if i==6:continue
                if st.button(f'{i+1:02d}  {ICONS[i]}  {label}',key=f'nav_full_{i}',use_container_width=True,type='primary' if st.session_state.get('menu_index',0)==i else 'secondary'):
                    st.session_state['menu_index']=i; st.rerun()
    return st.session_state.get('menu_index',0)
