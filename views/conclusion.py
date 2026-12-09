"""Menu 09: four concise, read-only sections from the saved Best Model."""
import streamlit as st
from services.conclusion_service import load_conclusion,FEATURE
from core.comparison.evaluation_charts import importance_figure
from core.data.data_dictionary import describe_field
from components.evaluation_results import display_figure


def render():
    st.title('09. Kết luận và khuyến nghị')
    st.caption('Conclusion & Recommendations · Kết quả đã xác nhận tại Menu 06.')
    try:
        result=load_conclusion()
    except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError) as ex:
        st.error('Không thể xác minh kết quả đã lưu: '+str(ex));st.info('Quay lại Menu 06 để kiểm tra và xác nhận lại Best Model.');return
    if result is None:
        st.info('Chưa có Best Model. Hãy so sánh, kiểm chứng và xác nhận mô hình tại Menu 06 trước khi xem kết luận.');return
    m=result['metadata'];v=result['metrics'];a=result['active'];c=result['configuration']
    st.subheader('09.1. Kết luận nghiên cứu (Best Model)')
    st.markdown('**'+m['algorithm']+'**')
    st.caption(m.get('name',m['algorithm'])+' · '+a['run_id'])
    left,right=st.columns(2)
    with left:
        st.markdown('**Nguồn CSV:** '+c['source_label'])
        st.text(c['source_name'])
        st.markdown('**Mã hóa:** '+c['encoding'])
        st.markdown('**Chuẩn hóa:** '+c['scaling'])
    with right:
        st.markdown('**Thuộc tính:** '+c['scope'])
        st.markdown(f"**Training:** {c['training_n']:,} mẫu · **Testing:** {c['testing_n']:,} mẫu")
        st.markdown(f"**Validation:** {c['validation_n']:,} mẫu (nằm trong Training)")
        st.caption(f"Tổng số mẫu thực nghiệm: {c['total_n']:,} (Training + Testing).")
    if c['refit_recipe']:
        st.caption('CSV biến đổi định dạng cũ được tái tạo từ Clean 34; Pipeline học tham số trên tập học tương ứng. Với CSV mới, hệ thống sử dụng trực tiếp các cột đã biến đổi khi bộ chia tương thích.')
    cols=st.columns(5)
    for col,k in zip(cols[:4],('Accuracy','Precision','Recall','F1-score')):col.metric(k,f'{v[k]:.2%}')
    cols[4].metric('ROC-AUC','Chưa có' if result['auc'] is None else f"{result['auc']:.4f}")
    st.write(f"Trong {result['candidate_count']} cấu hình đã đối chiếu, mô hình được xác nhận theo {result['criterion']} trên Validation ({result['validation_score']:.2%}). Các chỉ số phía trên là kết quả Testing, không dùng để chọn lại mô hình.")
    if result['tied']:st.caption('Có đồng hạng Validation; đây là mô hình người dùng đã xác nhận. Không dùng Testing để phá hòa.')
    if result['auc'] is None:st.caption('Lần chạy chưa lưu điểm dự đoán liên tục hợp lệ; không suy ra AUC từ nhãn 0/1.')
    if c['sample_limit']:st.caption('Lần chạy có cấu hình giới hạn mẫu; xem số bản ghi thực tế phía trên.')
    st.markdown('**Khả năng ứng dụng:** Đáp ứng chính sách thuộc tính đầu vào của hệ thống; dùng Pipeline đã lưu tại Menu 08 – Dự đoán.')
    replay=result['testing_replay']
    if replay:
        st.caption(f"Đã có lịch sử tái kiểm chứng Testing khớp mô hình và nhãn/dự đoán đã lưu ({replay['n']:,} mẫu · {replay['prediction_id']}). Không phải tập kiểm thử mới.")
    else:
        st.caption('Chưa có lịch sử tái kiểm chứng Testing khớp mô hình này. Có thể thực hiện và lưu tại Menu 08 – Dự đoán.')
    st.divider();st.subheader('09.2. Thuộc tính quan trọng nhất (Top Features)')
    status=result['importance_status'];top=result['top'];info=result['importance_info']
    if status=='missing':
        st.info('Chưa lưu Feature Importance cho Best Model này. Tại Menu 06, vào phần xác nhận Best Model → Giải thích mô hình → Tính Permutation Importance, sau đó quay lại Xác nhận và lưu Best Model.')
    elif status=='invalid':st.warning('Feature Importance đã lưu thiếu hoặc không khớp hồ sơ mô hình. Hãy tính và xác nhận lại tại Menu 06.')
    elif status=='no_positive':st.info('Không có thuộc tính có mức giảm F1 trung bình dương trong kết quả đã lưu; không tự tạo Top 5.')
    else:
        f=top.copy();f[FEATURE]=f[FEATURE].map(lambda c:f'{describe_field(c)[0]} ({c})')
        display_figure(importance_figure(f,m['algorithm']+' · Top '+str(len(f))),'m9_importance')
    if info:
        st.caption(f"Permutation Importance trên {info['sample_n']:,} mẫu Testing · {info['repeats']} lần hoán vị · F1 cơ sở {info['original_f1']:.4f}. Chỉ hiển thị tối đa 5 điểm dương cao nhất; không thể suy ra chiều tác động hoặc nhân quả.")
    st.divider();st.subheader('09.3. Khuyến nghị (Recommendations)')
    if result['advice']:
        for r in result['advice']:st.markdown(f"- **{r['label']} ({r['feature']}):** {r['text']}")
    else:
        st.info('Chưa đủ kết quả thuộc tính quan trọng hợp lệ để đưa ra khuyến nghị riêng theo thuộc tính.')
    st.caption('Đề xuất hỗ trợ nghiệp vụ, không phải quy tắc tự động hủy, từ chối hoặc thay đổi giá của một đơn.')
    st.divider();st.subheader('09.4. Hạn chế và hướng phát triển (Limitations)')
    st.markdown('- Kết quả chỉ phản ánh dữ liệu và cấu hình đã thực nghiệm; kiểm thử nội bộ không chứng minh hiệu quả trên khách sạn hay giai đoạn mới.\n- Dữ liệu lịch sử chưa bảo đảm mọi thông tin đã có tại thời điểm đặt phòng. Cần xác minh thời điểm ghi nhận và đánh giá trên dữ liệu độc lập theo thời gian.\n- Dự đoán có thể bỏ sót hoặc cảnh báo nhầm; Importance không chứng minh nhân quả. Không dùng kết quả hậu kiểm Testing để chọn lại mô hình.')
