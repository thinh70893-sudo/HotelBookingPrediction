# Hotel Booking Prediction

**Đồ án học phần Học máy – Nhóm 8**  
Trường Đại học Công Thương TP. Hồ Chí Minh (HUIT)

## 1. Giới thiệu đề tài

Hotel Booking Prediction là ứng dụng học máy hỗ trợ dự đoán khả năng hủy đặt phòng khách sạn dựa trên dữ liệu lịch sử. Hệ thống thực hiện bài toán phân loại nhị phân có giám sát với biến mục tiêu `is_canceled`:

- `0`: Không hủy đặt phòng.
- `1`: Hủy đặt phòng.

Mục tiêu của đề tài là xây dựng quy trình từ tiền xử lý dữ liệu, lựa chọn thuộc tính, huấn luyện, đánh giá và so sánh mô hình đến dự đoán đơn đặt phòng mới. Kết quả dự đoán hỗ trợ khách sạn nhận diện các đơn có nguy cơ hủy và chủ động xác nhận nhu cầu lưu trú.

## 2. Dữ liệu và công nghệ sử dụng

Bộ dữ liệu **Hotel Booking Demand** được lưu tại `data/hotel_booking.csv`, gồm 119.390 bản ghi và 36 cột, bao gồm thông tin đặt phòng của City Hotel và Resort Hotel.

| Trạng thái | Số bản ghi | Tỷ lệ |
|---|---:|---:|
| Không hủy | 75.166 | 62,96% |
| Hủy | 44.224 | 37,04% |
| Tổng cộng | 119.390 | 100% |

Ứng dụng được xây dựng bằng Python và Streamlit. Pandas, NumPy và SciPy hỗ trợ xử lý dữ liệu; Scikit-learn cung cấp các thuật toán học máy và phương pháp đánh giá; Plotly và Matplotlib hỗ trợ trực quan hóa; Joblib dùng để lưu và tái sử dụng Pipeline đã huấn luyện.

## 3. Các chức năng của hệ thống

| Menu | Chức năng | Nội dung |
|---|---|---|
| 01 | Tổng quan dữ liệu | Nạp CSV, thống kê mô tả, từ điển dữ liệu và phân bố nhãn. |
| 02 | Tiền xử lý dữ liệu | Kiểm tra Missing Values, Duplicate, Outlier, Data Leakage; mã hóa, chuẩn hóa và quản lý CSV kết quả. |
| 03 | Phân tích thuộc tính | Pearson, Spearman, Mutual Information và lựa chọn Top-K thuộc tính. |
| 04 | Huấn luyện mô hình | Chọn dữ liệu, thuộc tính, thuật toán và siêu tham số; huấn luyện và đánh giá mô hình. |
| 05 | Lịch sử huấn luyện | Lưu, xem lại và quản lý cấu hình, mô hình và kết quả huấn luyện. |
| 06 | So sánh và lựa chọn mô hình | So sánh các lần huấn luyện, xác nhận Best Model và quản lý lịch sử so sánh. |
| 08 | Dự đoán đặt phòng | Kiểm chứng mô hình, dự đoán một đơn hoặc nhiều đơn từ CSV và lưu kết quả. |
| 09 | Kết luận và khuyến nghị | Tổng hợp kết quả mô hình, thuộc tính quan trọng, hạn chế và đề xuất nghiệp vụ. |

Chức năng Best Model (Menu 07) được tích hợp vào Menu 06.

## 4. Phương pháp thực hiện

### Tiền xử lý và lựa chọn thuộc tính

- Xử lý dữ liệu thiếu theo đặc điểm từng thuộc tính; kiểm tra bản ghi nghi trùng và các giá trị bất thường trước khi quyết định loại bỏ.
- Kiểm soát rò rỉ dữ liệu (Data Leakage), đặc biệt đối với `reservation_status` và `reservation_status_date`. Các trường định danh cá nhân không được dùng làm đặc trưng huấn luyện.
- Sử dụng One-Hot Encoding cho dữ liệu danh mục và StandardScaler cho dữ liệu số khi phù hợp. Mỗi lần xử lý lưu một CSV kết quả riêng, không ghi đè dữ liệu gốc.
- Phân tích thuộc tính bằng Pearson, Spearman và Mutual Information trên tập Fit. Hỗ trợ sử dụng toàn bộ thuộc tính đủ điều kiện hoặc Top-K thuộc tính gốc.

### Huấn luyện và đánh giá

Hệ thống sử dụng năm thuật toán: Logistic Regression, K-Nearest Neighbors (KNN), Decision Tree, Random Forest và Support Vector Machine (SVM).

Cấu hình chia dữ liệu mặc định là Testing 20%, Training 80%, trong đó Validation chiếm 20% của Training. Random State mặc định là 42. Hệ thống hỗ trợ chia theo nhóm nghiệp vụ để hạn chế các bản ghi có đầu vào tương tự xuất hiện ở nhiều tập. Tỷ lệ thực tế có thể chênh lệch so với tỷ lệ cấu hình.

Các tham số tiền xử lý được học trên dữ liệu huấn luyện phù hợp, không sử dụng Testing để lựa chọn thuộc tính hoặc mô hình. Các chỉ số đánh giá gồm Accuracy, Precision, Recall, F1-score, Confusion Matrix và ROC–AUC. Hệ thống hỗ trợ Permutation Importance và Learning Curve để phân tích mô hình.

### So sánh và dự đoán

Các lần huấn luyện được đối chiếu trực tiếp khi sử dụng nguồn dữ liệu và tập đánh giá tương thích. Mô hình tốt nhất được lựa chọn dựa trên kết quả Validation, mặc định theo F1-score. Testing được sử dụng để đánh giá mô hình cuối.

Pipeline đã lưu được tái sử dụng để dự đoán từ dữ liệu đầu vào gốc mà không cần huấn luyện lại. Kết quả gồm nhãn dự đoán và xác suất ước tính hoặc điểm quyết định tùy thuật toán. Kết quả dự đoán chỉ mang tính hỗ trợ, không khẳng định khách hàng chắc chắn hủy phòng.

## 5. Cấu trúc mã nguồn

```text
HotelBookingPrediction/
├── app.py              # Khởi chạy ứng dụng
├── config/             # Cấu hình hệ thống
├── views/              # Giao diện các chức năng
├── components/         # Thành phần giao diện và biểu đồ
├── core/               # Xử lý dữ liệu và thuật toán học máy
├── services/           # Điều phối nghiệp vụ và lưu trữ kết quả
├── assets/             # Tài nguyên giao diện
├── data/
│   └── hotel_booking.csv
├── tests/              # Kiểm thử tự động
├── requirements.txt    # Danh sách thư viện
├── run.bat             # Khởi chạy trên Windows
└── README.md
```

Các CSV đã xử lý, bộ chia dữ liệu, mô hình và lịch sử thực nghiệm được tạo và lưu trong quá trình sử dụng ứng dụng.

## 6. Cài đặt và khởi chạy

**Yêu cầu:** Windows, Python 64-bit phiên bản 3.14 hoặc 3.15 tương ứng với cấu hình của bản mã nguồn.

Mở PowerShell tại thư mục chứa `app.py`, sau đó chạy:

```powershell
.\run.bat
```

Hoặc tạo môi trường ảo và khởi chạy thủ công, ví dụ với Python 3.14:

```powershell
py -3.14 -m venv .venv314
.\.venv314\Scripts\python.exe -m pip install --upgrade pip
.\.venv314\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv314\Scripts\python.exe -m streamlit run app.py
```

Nếu sử dụng bản cấu hình Python 3.15, thay `3.14` bằng `3.15` và `.venv314` bằng `.venv315`.

Truy cập ứng dụng tại `http://localhost:8501` (địa chỉ mặc định của Streamlit).

**Cấu hình thực nghiệm nhanh:** Tại Menu 02, chọn mẫu 10.000 dòng khi thiết lập bộ chia để giảm thời gian huấn luyện và so sánh năm thuật toán. Menu 03 và Menu 04 sử dụng bộ chia đã lưu. Việc giới hạn số dòng mẫu không làm thay đổi số dòng của CSV kết quả được xuất sau tiền xử lý.

## 7. Kiểm thử và phạm vi ứng dụng

Chạy bộ kiểm thử tự động bằng Python trong môi trường đã cài đặt thư viện:

```powershell
python -m unittest discover -s tests -v
```

Đề tài tập trung vào nghiên cứu và thực nghiệm học máy trên dữ liệu lịch sử. Hệ thống chưa được kiểm chứng trên dữ liệu của khách sạn khác hoặc theo thứ tự thời gian. Ngưỡng tối ưu hiện phục vụ phân tích, chưa được tự động áp dụng vào dự đoán đơn mới. Môi trường kiểm thử mã nguồn được ghi nhận là Python 3.13.5; khả năng tương thích đầy đủ với các bản cấu hình Python 3.14/3.15 trên Windows cần được kiểm tra khi cài đặt.

## 8. Tài liệu tham khảo

1. Vũ Hữu Tiệp (2018), *Machine Learning cơ bản*, NXB Khoa học và Kỹ thuật.  
   https://machinelearningcoban.com

2. Vũ Hữu Tiệp (2017), “Bài 33: Các phương pháp đánh giá một hệ thống phân lớp”, *Machine Learning cơ bản*.  
   https://machinelearningcoban.com/2017/08/31/evaluation/

3. N. António, A. de Almeida, L. Nunes (2019), “Hotel booking demand datasets”, *Data in Brief*, vol. 22, pp. 41–49.  
   DOI: https://doi.org/10.1016/j.dib.2018.11.126

4. L. Breiman (2001), “Random Forests”, *Machine Learning*, vol. 45, pp. 5–32.  
   DOI: https://doi.org/10.1023/A:1010933404324

5. Kaggle, *Hotel Booking Demand*.  
   https://www.kaggle.com/competitions/hotel-booking-demand/data

6. Scikit-learn Developers, *Scikit-learn User Guide: Supervised learning, Preprocessing, Model evaluation and Common pitfalls*.  
   https://scikit-learn.org/stable/user_guide.html

7. Pandas Development Team, *Pandas Documentation*.  
   https://pandas.pydata.org/docs/

8. Streamlit Inc., *Streamlit Documentation*.  
   https://docs.streamlit.io/

