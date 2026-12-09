import streamlit as st
from config.settings import ROOT, MENU
from components.sidebar import navigation
from views.data_overview import render
from views.preprocessing import render as render_preprocessing

st.set_page_config(page_title='Hotel Booking Prediction',page_icon='🏨',layout='wide',initial_sidebar_state='expanded')
st.markdown(f'<style>{(ROOT / "assets/css/style.css").read_text(encoding="utf-8")}</style>',unsafe_allow_html=True)
index=navigation()
if index==0:
    render()
elif index==1:
    render_preprocessing()
elif index==3:
    from views.model_training import render as render_training
    render_training()
elif index==4:
    from views.training_history import render as render_history
    render_history()
elif index==5:
    from views.model_comparison import render as render_comparison
    render_comparison()
elif index==7:
    from views.prediction import render as render_prediction
    render_prediction()
elif index==2:
    from views.feature_analysis import render as render_features
    render_features()
elif index==8:
    from views.conclusion import render as render_conclusion
    render_conclusion()
