# Hotel Booking Prediction V6

Streamlit · Tiếng Việt · Logistic Regression, KNN, Decision Tree, Random Forest, SVM.
Phiên bản V6 Compact UI Direct CSV, đã cập nhật xác nhận Best Model. CSV gốc `data/hotel_booking.csv` không đổi tên hoặc nội dung. Không đóng gói mô hình hay kết quả giả.

## Chạy trên Windows

Dùng CPython x64 thông thường, Python 3.14 hoặc 3.15 (không dùng free-threaded). Hai ZIP có cùng mã nghiệp vụ, khác cấu hình phiên bản chạy. Chạy `run.bat` đúng phiên bản, hoặc từ PowerShell (Python 3.14):

```powershell
py -3.14 -m venv .venv314
.\.venv314\Scripts\python.exe -m pip install --upgrade pip
.\.venv314\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv314\Scripts\python.exe -m pip check
.\.venv314\Scripts\python.exe -m streamlit run app.py
```

Python 3.15: thay `3.14` bằng `3.15` và `.venv314` bằng `.venv315`. Không sao chép venv từ máy khác. Khi nâng cấp, sao lưu project cũ và các thư mục `data/processed/`, `data/splits/`, `data/feature_selections/`, `saved_models/`, `saved_comparisons/`, `best_models/`, `saved_predictions/`. Joblib chỉ nạp từ nguồn nội bộ tin cậy và đúng phiên bản scikit-learn. Các ràng buộc phiên bản thư viện được giữ nguyên từ bản nền tảng; môi trường kiểm thử thực tế Python 3.13.5, pandas 2.2.3, scikit-learn 1.8.0; chưa chạy Windows Python 3.14/3.15 hoặc giao diện Streamlit tại máy đóng gói.

## Luồng chính V6

1. **Menu 01** nạp CSV gốc. Không sửa dữ liệu gốc.
2. **Menu 02** làm sạch toàn bộ CSV: kiểm tra chất lượng → Missing → Duplicate → Outlier → Leakage → kiểm tra lại. Mặc định gợi ý Unknown/No Agent/No Company; giữ nghi trùng và ngoại lai thống kê nếu chưa xác minh. Loại dòng bất hợp lệ phải xác nhận. Sau đó có hai ô tích One-Hot Encoding và StandardScaler. Không chọn, chọn một hoặc chọn cả hai. Xác nhận lựa chọn, đặt tên CSV kết quả, chọn bộ chia, chuẩn bị và xem hai CSV (gốc và kết quả), rồi nhấn **Xác nhận và lưu CSV kết quả**. Mỗi lần tạo đúng một CSV mới; xuất toàn bộ dòng còn lại sau làm sạch. Số dòng mẫu trong cấu hình bộ chia chỉ giới hạn tập học/đánh giá, không giới hạn số dòng xuất.
3. **Quản lý CSV** hiển thị mọi file đã xuất, từng phiên bản riêng. Mỗi file có Xem toàn bộ (phân trang mọi dòng/cột, che định danh), Lưu toàn bộ về máy (xác nhận nội bộ, nút tải đầy đủ) và Xóa (xác nhận, chuyển CSV vào `.trash`, loại khỏi danh sách nhưng giữ dữ liệu nguồn để kiểm chứng các mô hình cũ; không phải xóa vĩnh viễn). Bản gốc được bảo vệ. CSV rất rộng có thể vài trăm MB; cần dung lượng đĩa và RAM phù hợp.
4. **Menu 03** phân tích thuộc tính gốc (Pearson/Spearman `DataFrame.corr`, MI `mutual_info_classif`) trên Fit, bao gồm lựa chọn nguồn biến thể đã xuất. Không xếp hạng từng cột One-Hot; không dùng Target/PII/Leakage làm X.
5. **Menu 04** chọn một CSV thực sự có trong kho; Toàn bộ dòng hoặc Nhập số dòng (mẫu phân tầng; với CSV mới dùng bộ chia đã lưu ở Menu 02); Toàn bộ thuộc tính hoặc Top K theo bảng xếp hạng Fit; chọn một trong 5 thuật toán, cấu hình và huấn luyện. Hiển thị đầy đủ chỉ số, Confusion Matrix, Classification Report, ROC/AUC, Permutation Importance theo nhóm thuộc tính gốc và tùy chọn chi tiết từng cột biến đổi, Learning Curve tùy chọn. CSV mới dùng trực tiếp các cột đã xuất; giữ bộ chia từ Menu 02, đổi số dòng hoặc tỷ lệ bằng phiên bản CSV mới. Không phục hồi biểu đồ cấu trúc thuật toán đã bỏ.
6. **Menu 05** lưu và đọc tên/loại CSV, hash nguồn, thuộc tính, bộ chia, Pipeline, kết quả. Có thể sao chép cấu hình sang Menu 04. **Menu 06** chế độ Hiệu quả mô hình chọn mọi lần chạy hợp lệ (khác CSV, thuật toán, Features, tham số, bộ chia, kể cả nghiên cứu Leakage); có chỉ số/ROC tổng hợp khi có điểm liên tục. Nếu khác tập đánh giá hoặc có Leakage thì báo cáo tham khảo, không xác nhận Best Model. So sánh thực nghiệm A/B cũ giữ nguyên kiểm tra đối chứng. Chọn Best Model trên Validation khi đủ điều kiện; Testing để đánh giá cuối.
7. **Menu 08** dự đoán trên dữ liệu đầu vào gốc bằng Pipeline đã lưu (không yêu cầu khách tự One-Hot/Scaling). **Menu 09** đọc Best Model và tối đa Top 5 Importance dương đã lưu, khuyến nghị và hạn chế. Mục Best Model (ID 07) được tích hợp vào Menu 06; thanh điều hướng có tám mục và giữ các ID 08, 09 cho Dự đoán, Kết luận.

## CSV tự đặt tên và huấn luyện trực tiếp

Mỗi lần chỉ xuất một CSV kết quả do người dùng đặt tên, theo các lựa chọn làm sạch, loại 0/1/2 cột Leakage, mã hóa và chuẩn hóa. Không ghi đè hoặc xuất thêm Clean36/Clean34/Encoded/Scaled ngoài lựa chọn. Bản gốc vẫn nằm tại `data/hotel_booking.csv`. Các tệp hồ sơ nội bộ không xuất hiện trong danh sách CSV.

| Cấu hình CSV mới | Biến đổi khi học |
|---|---|
| Gốc | Pipeline như trước |
| Làm sạch (có/không loại Leakage) | Dùng CSV đã làm sạch; bổ sung các bước cần cho thuật toán chưa được làm |
| Mã hóa | Dùng trực tiếp cột One-Hot; không scale tự động |
| Chuẩn hóa | Dùng trực tiếp giá trị số StandardScaler; mã hóa danh mục còn lại |
| Mã hóa và chuẩn hóa | Dùng trực tiếp cột biến đổi; không fit lại các bước đã xuất |

Giữ nhãn và định danh trong CSV nội bộ nhưng không cho vào X. Không chuẩn hóa nhãn/định danh/cột One-Hot. Các cột Leakage được giữ nguyên nếu người dùng không chọn loại, chỉ được dùng trong nghiên cứu Leakage A đúng điều kiện. CSV biến đổi có thể điền các giá trị thiếu bắt buộc để tạo đầu vào số; ở cấu hình chỉ làm sạch giữ lựa chọn không điền thiếu. Top K vẫn tính theo thuộc tính gốc, ánh xạ sang các cột mã hóa thực tế.

## Tính nhất quán và chống rò rỉ

- Chọn bộ chia tại bước xác nhận Menu 02 (mặc định 20% Test, 20% Validation trong Training, seed 42, nhóm nghiệp vụ), tùy chọn mẫu học. Học tham số biến đổi chỉ trên Fit; xuất toàn bộ dòng. Menu 03/04 dùng đúng bộ chia đó; nếu muốn đổi, tạo một CSV mới. Không âm thầm học lại các bước đã xuất.
- Huấn luyện mô hình Validation trên Fit, mô hình cuối trên Training; cả hai dùng chung bộ biến đổi đã fit trên Fit. CSV mới đọc theo cột thực tế đã xuất; chỉ fit các bước còn thiếu trên Fit. Lưu bộ biến đổi tương ứng để dự đoán từ thuộc tính gốc; xác minh replay trước khi huấn luyện. Learning Curve là thực nghiệm riêng, fit bản sao trên từng tập con, không tái sử dụng tham số đã fit trên tập lớn hơn.
- CSV V6 cũ và lịch sử cũ vẫn đọc được theo cơ chế cũ (recipe replay); chúng không có bộ biến đổi đầy đủ của định dạng mới. Muốn huấn luyện trực tiếp, tạo lại CSV mới bằng Menu 02. Không ghi đè kho cũ.
- So sánh mọi lần chạy hợp lệ; cùng nguồn đã xác minh và cùng nhãn, STT Validation/Testing mới đối chiếu trực tiếp. Khác tập đánh giá hoặc Leakage chỉ tham khảo. Không khẳng định tránh mọi dạng rò rỉ; chưa đánh giá theo thời gian hoặc khách sạn mới.
- Feature Importance của CSV mới tính F1 giảm trên ma trận đã biến đổi, hoán vị đồng thời nhóm cột One-Hot thuộc cùng thuộc tính gốc. Chi tiết mỗi cột là chẩn đoán tùy chọn vì có thể phá cấu trúc One-Hot. Không dùng Testing để chọn lại Top K.
- KNN và SVC kernel có thể chậm trên dữ liệu lớn. Chọn mẫu tại Menu 02 khi tạo CSV để demo. Không tự giảm mẫu.

## Lưu trữ

`data/processed/CLEAN_<id>/`: một CSV kết quả công khai trong kho ứng dụng, `row_ids.csv` (STT nội bộ), `_source_before_fit.dat` (dữ liệu trước fit phục vụ truy vết), `preprocessing_log.json`, `preprocessing_config.json`, `dataset_metadata.json`, `quality_validation.json`, `transform_metadata.json`, `transform_fit_ids.npz`, `transform_steps.joblib`. Chỉ nạp Joblib nội bộ tin cậy. `.trash/` giữ CSV đã xóa khỏi kho để kiểm chứng mô hình cũ. Định dạng cũ tiếp tục được hỗ trợ.

`data/splits/`, `data/feature_selections/`, `saved_models/`, `saved_comparisons/`, `best_models/`, `saved_predictions/`: giữ cấu trúc V6. Khi chuyển bản mới, sao lưu và giữ các thư mục này, không ghi đè lịch sử.

## Mã chuẩn và kiểm thử

- https://scikit-learn.org/stable/common_pitfalls.html
- https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
- https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
- https://scikit-learn.org/stable/modules/compose.html
- https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html
- https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html
- https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html
- https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html

`python -m unittest discover -s tests -v`. `tests/test_single_direct_csv.py` kiểm tra luồng mới, tên CSV, một đầu ra, bộ chia, Top K, 20 cấu hình huấn luyện, replay, Importance, so sánh và bảo vệ hash. Các test `test_v6_variants.py` và `test_preprocessing_review.py` giữ kiểm tra tương thích định dạng cũ. Các test trên mẫu thật không phải kết quả thực nghiệm chính thức. Không đóng gói kết quả test hoặc file đã biến đổi hàng trăm MB; tạo chúng từ Menu 02 sau khi chạy.


### Menu 06 – So sánh, Best Model và Lịch sử

- Chỉ hiển thị một khu vực đang chọn. Trong So sánh, nhấn **Kiểm tra và so sánh**, chọn nhóm kết quả rồi mở **Lưu kết quả so sánh**.
- Tab **Best Model** sử dụng báo cáo so sánh đủ điều kiện đã lưu. Lý do lựa chọn được sinh tự động từ xếp hạng Validation đã kiểm chứng; ghi chú bổ sung không bắt buộc. Người dùng vẫn phải xác nhận điều kiện sử dụng.
- Tab **Lịch sử** đọc báo cáo trong `saved_comparisons/`, không nạp hoặc huấn luyện Pipeline. Báo cáo mới lưu hình ROC, AUC và các phân tích tùy chọn đã tính (Feature Importance, Learning Curve, độ trễ). Báo cáo cũ vẫn đọc được bảng đã lưu; nếu không có hình ROC thì chỉ hiện dữ liệu AUC có sẵn.
- Xóa báo cáo chuyển vào `saved_comparisons/.trash/`; bảo vệ báo cáo làm căn cứ cho Best Model đã xác nhận. Không xóa mô hình huấn luyện.

### Menu 08 – Dự đoán (mục thứ 7 trên thanh điều hướng)
- **Kiểm chứng**: Training, Testing, All hoặc CSV mới có nhãn. Training/Testing khôi phục đúng Dataset Hash, STT và nhãn của lần chạy; không chia lại dữ liệu. All là toàn bộ nguồn tương ứng, kể cả các dòng không được chọn khi huấn luyện mẫu. Training/All chỉ khảo sát; Testing là tái kiểm chứng, không phải thử nghiệm độc lập mới.
- **Dự đoán mới**: nhập một đơn hoặc nạp CSV gốc theo thuộc tính đã lưu; Pipeline tự biến đổi, không fit lại. Các mô hình không đủ điều kiện ứng dụng vẫn bị chặn.
- **Lịch sử**: xem, tải CSV đầy đủ và xóa bản ghi dự đoán (chuyển vào `.trash`), không xóa mô hình. Chỉ lưu dữ liệu đầu vào và kết quả khi người dùng đồng ý.
- Nếu nguồn gốc hoặc phiên bản sạch đã mất/không khớp, nạp lại đúng dữ liệu tại Menu 01 hoặc khôi phục phiên bản tại Menu 02. Không dùng CSV đã biến đổi làm dữ liệu gốc lần nữa.
