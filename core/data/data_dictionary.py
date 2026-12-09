"""Từ điển nghiệp vụ; không phụ thuộc vào UI."""
FIELDS = {
 'hotel': ('Loại khách sạn','Danh mục','City Hotel / Resort Hotel'),
 'is_canceled': ('Trạng thái hủy đặt phòng','Nhãn mục tiêu','0: không hủy; 1: hủy (gồm No-Show theo dữ liệu).'),
 'lead_time': ('Thời gian đặt trước','Định lượng','Số ngày từ khi đặt đến ngày dự kiến đến.'),
 'arrival_date_year': ('Năm đến','Thời gian','Năm dự kiến đến khách sạn.'),
 'arrival_date_month': ('Tháng đến','Danh mục thời gian','Tháng dự kiến đến, tên tháng tiếng Anh.'),
 'arrival_date_week_number': ('Tuần đến','Thời gian','Số tuần trong năm.'),
 'arrival_date_day_of_month': ('Ngày đến trong tháng','Thời gian','Ngày dự kiến đến trong tháng.'),
 'stays_in_weekend_nights': ('Số đêm cuối tuần','Định lượng','Số đêm thứ Bảy/Chủ nhật.'),
 'stays_in_week_nights': ('Số đêm trong tuần','Định lượng','Số đêm từ thứ Hai đến thứ Sáu.'),
 'adults': ('Số người lớn','Định lượng','Số người lớn trong đơn.'),
 'children': ('Số trẻ em','Định lượng','Số trẻ em; có giá trị thiếu.'),
 'babies': ('Số trẻ sơ sinh','Định lượng','Số trẻ sơ sinh.'),
 'meal': ('Gói ăn uống','Danh mục','BB, HB, FB, SC, Undefined; không tự gộp ở menu này.'),
 'country': ('Quốc gia','Danh mục','Mã quốc gia của khách.'),
 'market_segment': ('Phân khúc thị trường','Danh mục','Phân khúc của đơn đặt phòng.'),
 'distribution_channel': ('Kênh phân phối','Danh mục','Kênh qua đó khách đặt phòng.'),
 'is_repeated_guest': ('Khách quay lại','Nhị phân','0: không; 1: có.'),
 'previous_cancellations': ('Số lần hủy trước đó','Định lượng','Số lượt đặt trước đây đã hủy.'),
 'previous_bookings_not_canceled': ('Số lần đặt không hủy trước đó','Định lượng','Số lượt đặt trước đây không hủy.'),
 'reserved_room_type': ('Loại phòng đã đặt','Danh mục','Mã loại phòng khách đặt.'),
 'assigned_room_type': ('Loại phòng được phân','Danh mục','Mã phòng thực tế được phân; cần kiểm tra thời điểm ghi nhận.'),
 'booking_changes': ('Số lần thay đổi đặt phòng','Định lượng','Số lần thay đổi đơn; cần kiểm tra thời điểm ghi nhận.'),
 'deposit_type': ('Loại đặt cọc','Danh mục','No Deposit, Non Refund, Refundable.'),
 'agent': ('Mã đại lý','Mã danh mục','Mã đại lý du lịch, không phải đại lượng; trống có thể là không áp dụng.'),
 'company': ('Mã công ty','Mã danh mục','Mã công ty liên quan; trống có thể là không áp dụng.'),
 'days_in_waiting_list': ('Số ngày chờ','Định lượng','Số ngày đơn nằm trong danh sách chờ.'),
 'customer_type': ('Loại khách hàng','Danh mục','Contract, Group, Transient, Transient-Party.'),
 'adr': ('Giá phòng trung bình ngày','Định lượng','Average Daily Rate; không tự suy đoán đơn vị tiền tệ từ CSV.'),
 'required_car_parking_spaces': ('Số chỗ đỗ xe yêu cầu','Định lượng','Số chỗ đỗ xe khách yêu cầu.'),
 'total_of_special_requests': ('Số yêu cầu đặc biệt','Định lượng','Tổng số yêu cầu đặc biệt.'),
 'reservation_status': ('Trạng thái cuối cùng','Danh mục','Check-Out, Canceled, No-Show. Rủi ro rò rỉ trực tiếp.'),
 'reservation_status_date': ('Ngày trạng thái cuối','Ngày','Ngày trạng thái cuối được ghi nhận; không dùng làm đầu vào dự đoán tại lúc đặt.'),
 'name': ('Họ tên','Định danh cá nhân','Không đề xuất làm biến đầu vào.'),
 'email': ('Email','Định danh cá nhân','Không đề xuất làm biến đầu vào.'),
 'phone-number': ('Số điện thoại','Định danh cá nhân','Không đề xuất làm biến đầu vào.'),
 'credit_card': ('Thông tin thẻ','Định danh tài chính','Thông tin định danh; không đề xuất làm biến đầu vào.'),
}
PRIVATE = {'name','email','phone-number','credit_card'}
LEAK = {'reservation_status','reservation_status_date'}
REVIEW = {'assigned_room_type','booking_changes','days_in_waiting_list','required_car_parking_spaces','total_of_special_requests','deposit_type','adr','country'}

def describe_field(col):
    return FIELDS.get(col, (col,'Chưa xác định','Không có trong từ điển Hotel Booking; cần xác minh.'))

def role(col):
    if col == 'is_canceled': return 'Nhãn mục tiêu'
    if col in PRIVATE: return 'Định danh – không dùng huấn luyện'
    if col in LEAK: return 'Rủi ro rò rỉ trực tiếp'
    if col in REVIEW: return 'Cần xác minh thời điểm ghi nhận'
    if col in FIELDS: return 'Ứng viên đầu vào'
    return 'Chưa xác định'
