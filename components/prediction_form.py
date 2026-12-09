"""Form uses schema, never guesses unknown booking values."""
import streamlit as st
import pandas as pd

GROUPS={'Đặt phòng':['hotel','lead_time','arrival_date_year','arrival_date_month','arrival_date_week_number','arrival_date_day_of_month','reserved_room_type','assigned_room_type','booking_changes','days_in_waiting_list'], 'Khách hàng và lưu trú':['adults','children','babies','country','is_repeated_guest','stays_in_week_nights','stays_in_weekend_nights','meal','required_car_parking_spaces','total_of_special_requests'], 'Lịch sử khách hàng':['previous_cancellations','previous_bookings_not_canceled'], 'Thông tin kinh doanh':['market_segment','distribution_channel','deposit_type','agent','company','customer_type','adr']}

def combined_schema(runs):
    fields={}
    for run in runs:
        for row in run['schema']['features']:
            c=row['column']
            if c not in fields:fields[c]=dict(row);continue
            prev=fields[c]
            if prev['type']!=row['type']:raise ValueError('Kiểu dữ liệu không thống nhất giữa mô hình: '+c)
            prev['categories_after_normalization']=sorted(set(prev.get('categories_after_normalization') or [])|set(row.get('categories_after_normalization') or []));prev['fixed_actions']=prev.get('fixed_actions',[])+row.get('fixed_actions',[])
    return fields

def manual_form(fields,key):
    data={};remaining=list(fields)
    st.caption('Điền dữ liệu gốc, chưa mã hóa/chuẩn hóa. Để trống chỉ khi thật sự không có giá trị; cần xác nhận cảnh báo trước khi dự đoán.')
    for group,cols in [*GROUPS.items(),('Thuộc tính khác',remaining.copy())]:
        chosen=[c for c in cols if c in remaining]
        if not chosen:continue
        st.markdown('**'+group+'**'); columns=st.columns(3)
        for j,c in enumerate(chosen):
            r=fields[c];remaining.remove(c);label=f"{r['label']} ({c})";help=r['description'];cats=r.get('categories_after_normalization') or []
            with columns[j%3]:
                if r['type']=='category' and cats and not r.get('fixed_actions'):
                    options=['','__CUSTOM__']+cats;value=st.selectbox(label,options,format_func=lambda v:'— Chưa nhập / thiếu —' if v=='' else 'Nhập danh mục khác' if v=='__CUSTOM__' else v,key=key+c,help=help)
                    if value=='__CUSTOM__':value=st.text_input('Danh mục gốc',key=key+c+'_custom')
                else:
                    value=st.text_input(label,key=key+c,help=help+(' · Nhập giá trị gốc trước ánh xạ.' if r.get('fixed_actions') else ' · Nhập số nếu là thuộc tính định lượng.'))
                data[c]=value
    return pd.DataFrame([data])
