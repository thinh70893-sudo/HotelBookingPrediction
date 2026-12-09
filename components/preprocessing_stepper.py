import streamlit as st
from core.preprocessing.workflow import STEPS

def render_stepper(state):
    step=state['step'];done=bool(state['saved']);phase=2 if done else 0 if step<6 else 1
    st.progress(1.0 if done else min(step/8,0.95),text='Đã xuất CSV' if done else f'Bước {step+1}/6 · {STEPS[step]}' if step<6 else 'Chọn biến đổi' if step<8 else 'Kiểm tra và xác nhận xuất CSV')
    for i,(col,label) in enumerate(zip(st.columns(3),['01. Làm sạch toàn bộ','02. Biến đổi & xuất CSV','03. Quản lý CSV'])):
        col.markdown(('✅ ' if i<phase or done else '● ' if i==phase else '○ ')+label)
