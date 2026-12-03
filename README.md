# CS114 - Phân loại bệnh võng mạc do đái tháo đường trên APTOS 2019

Đồ án môn **Máy học - CS114** nghiên cứu phân loại ảnh đáy mắt bằng học chuyển giao.
Nội dung chính là so sánh **ResNet18 + Softmax** và **ResNet18 + ordinal** cho nhiệm vụ dự đoán mức độ bệnh từ 0 đến 4.
Thực nghiệm phát hiện **No DR/DR** được trình bày như một nhiệm vụ bổ sung trên cùng bộ dữ liệu.

Hai phương án phân độ đã được huấn luyện và đánh giá trên **733 ảnh test nội bộ**.
Softmax đạt **accuracy 71,08%, macro-F1 55,52%, QWK 0,8170**;
ordinal đạt **accuracy 65,76%, macro-F1 45,13%, QWK 0,8231**.
Mô hình dùng mặc định cho suy luận là **Softmax**, được chọn bằng QWK trên validation.

## Mục lục

1. [Giới thiệu đề tài](#chuong-1)
2. [Lựa chọn dữ liệu](#chuong-2)
3. [Phương pháp giải quyết bài toán](#chuong-3)
4. [Tiền xử lý dữ liệu và triển khai mô hình](#chuong-4)
5. [Kết luận](#chuong-5)
6. [Hướng dẫn chạy và cấu trúc repository](#huong-dan)
7. [Tài liệu tham khảo](#tai-lieu-tham-khao)

<a id="chuong-1"></a>

## Chương 1. Giới thiệu đề tài

### 1.1. Đặt vấn đề và thách thức

Bài toán đặt ra là sử dụng ảnh đáy mắt để nhận diện nhãn bệnh võng mạc do đái tháo đường
và dự đoán mức độ theo bộ nhãn APTOS 2019. So với phát hiện có/không bệnh, phân độ đòi hỏi
mô hình phân biệt các mức liền kề, đồng thời xử lý sự mất cân bằng giữa năm lớp.

Trong dữ liệu sử dụng, số ảnh mức 0 lớn hơn nhiều so với mức 3 và mức 4.
Một số ảnh trùng pixel còn có nhãn mức độ không thống nhất. Vì vậy, dự án cần kiểm tra dữ liệu,
chia tập có kiểm soát ảnh trùng và đọc kết quả theo từng lớp thay vì chỉ dựa vào accuracy tổng thể.

### 1.2. Hướng giải quyết

Dự án sử dụng **ResNet18 pretrained trên ImageNet** để học đặc trưng ảnh, sau đó xây dựng hai đầu ra phân độ:

- **Softmax năm lớp:** dự đoán trực tiếp một trong năm nhãn mức độ.
- **Ordinal cumulative:** khai thác thứ tự của các mức thông qua bốn ngưỡng tăng dần.

Hai phương án dùng cùng dữ liệu, manifest và quy trình tiền xử lý để đối chiếu kết quả.
Ngoài ra, một mô hình ResNet18 nhị phân được dùng để khảo sát nhiệm vụ phát hiện No DR/DR.

### 1.3. Mục tiêu và phạm vi

| Nội dung | Mô tả |
|---|---|
| Đầu vào | Một ảnh đáy mắt RGB |
| Đầu ra chính | Nhãn mức độ bệnh `diagnosis` từ 0 đến 4 |
| Đầu ra bổ sung | Nhãn No DR/DR và điểm dự đoán của mô hình nhị phân |
| Mục tiêu thực nghiệm | Xây dựng baseline, so sánh Softmax với ordinal và phân tích các trường hợp nhầm lẫn |
| Sản phẩm hiện có | Notebook huấn luyện, hàm suy luận ảnh đơn, checkpoint local và báo cáo thực nghiệm |

Các kết quả hiện tại thuộc một lần chia dữ liệu, một seed và hai epoch trên CPU.
Đây là thực nghiệm học tập, chưa có đánh giá ngoài hoặc kiểm định lâm sàng.
`No DR` biểu thị nhãn không có bệnh võng mạc do đái tháo đường trong bộ dữ liệu,
không xác nhận mắt hoàn toàn khỏe mạnh.

<a id="chuong-2"></a>

## Chương 2. Lựa chọn dữ liệu

### 2.1. Giới thiệu bộ dữ liệu

Nguồn gốc là [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
Dự án sử dụng bản phân phối [MariaHerreroT/APTOS2019](https://www.kaggle.com/datasets/mariaherrerot/aptos2019),
gồm ba phần có nhãn: 2.930 ảnh train, 366 ảnh validation và 366 ảnh test.
Nhóm gộp thành **3.662 ảnh có nhãn**, sau đó chia lại theo giao thức thực nghiệm riêng.

Tập test nội bộ của dự án khác tập test công khai 1.928 ảnh không có nhãn đi kèm của cuộc thi gốc.
Các chỉ số trong README là kết quả thực nghiệm của nhóm, không phải điểm Kaggle leaderboard.
Đơn vị mẫu được thống kê là **ảnh**, không phải số bệnh nhân.

### 2.2. Lý do lựa chọn

- Nhãn 0-4 phù hợp để nghiên cứu cả phân loại nhiều lớp và phân loại có thứ tự.
- Có thể ánh xạ cùng bộ nhãn sang No DR/DR để thực hiện thêm bài toán nhị phân.
- Quy mô dữ liệu cho phép xây dựng baseline học chuyển giao trong điều kiện tính toán hiện có.
- Các vấn đề về mất cân bằng lớp, ảnh trùng và nhãn mâu thuẫn tạo cơ sở phân tích chất lượng dữ liệu.

### 2.3. Phân bố nhãn và kiểm tra chất lượng

| `diagnosis` | Mức độ | Số ảnh |
|---:|---|---:|
| 0 | No DR | 1.805 |
| 1 | Mild - nhẹ | 370 |
| 2 | Moderate - trung bình | 999 |
| 3 | Severe - nặng | 193 |
| 4 | Proliferative DR - tăng sinh | 295 |
| **Tổng** | | **3.662** |

Năm lớp có phân bố mất cân bằng. Khi gộp nhãn, No DR có 1.805 ảnh và DR có 1.857 ảnh,
nên nhiệm vụ nhị phân gần cân bằng.

Ảnh được giải mã sang RGB và tính SHA-256 từ kích thước cùng nội dung pixel.
Kết quả kiểm tra ghi nhận **3.534 nhóm pixel duy nhất**, tương ứng **128 bản ảnh trùng thêm**.
Có 30 nhóm gồm 62 ảnh mâu thuẫn nhãn mức độ; trong đó bốn nhóm mâu thuẫn cả nhãn nhị phân.
Thực nghiệm giữ nguyên nhãn nguồn và giữ các ảnh cùng nhóm trùng pixel trong một tập.

<a id="chuong-3"></a>

## Chương 3. Phương pháp giải quyết bài toán

### 3.1. Tổng quan về phương pháp

Quy trình chung gồm đọc và kiểm tra dữ liệu, nạp manifest, tiền xử lý ảnh, huấn luyện,
chọn checkpoint trên validation, đánh giá test và suy luận ảnh đơn.
ResNet18 cung cấp vector đặc trưng được học tự động từ ảnh.

| Phương án | Đầu ra | Trạng thái |
|---|---|---|
| ResNet18 + Softmax | Một trong năm mức 0-4 | Đã có kết quả thực nghiệm |
| ResNet18 + ordinal | Mức 0-4 từ bốn ngưỡng có thứ tự | Đã có kết quả thực nghiệm |
| EfficientNet | Phương án dự kiến cho so sánh phân độ | Chưa triển khai trong phiên bản hiện tại |

Hai phương án Softmax và ordinal dùng chung backbone ResNet18 và khác nhau ở thiết kế đầu ra.

### 3.2. Các phương án phân độ

#### 3.2.1. ResNet18 + Softmax

Mô hình khởi tạo từ trọng số ImageNet và thay lớp fully connected cuối bằng lớp tuyến tính **512 -> 5**.
Trong huấn luyện, năm logit được đưa vào `CrossEntropyLoss` với trọng số lớp tính từ tần suất nhãn trong train.
Khi suy luận, mô hình chọn nhãn có logit lớn nhất, tương đương chọn điểm Softmax lớn nhất.

Phương án này tạo baseline phân loại nhiều lớp trực tiếp.
Quan hệ thứ tự giữa các mức không được mã hóa riêng trong cấu trúc đầu ra.

#### 3.2.2. ResNet18 + ordinal cumulative

Backbone ResNet18 trích xuất đặc trưng, một lớp tuyến tính sinh điểm mức độ và bốn ngưỡng được học.
Khoảng cách giữa các ngưỡng đi qua `softplus` để bảo đảm thứ tự tăng dần.
Mỗi đầu ra là logit cho một câu hỏi: mức bệnh có lớn hơn 0, 1, 2 hoặc 3 hay không.

Ví dụ, nhãn mức 3 được mã hóa thành `[1, 1, 1, 0]`.
Huấn luyện dùng `BCEWithLogitsLoss`, với `pos_weight` của từng ngưỡng chỉ tính từ train.
Grade dự đoán bằng **số logit >= 0**, tương đương đếm số điểm sigmoid >= 0,5.
Các điểm sigmoid này chưa được hiệu chỉnh xác suất.

#### 3.2.3. Hướng mở rộng với EfficientNet

EfficientNet là phương án dự kiến để mở rộng so sánh, có tham khảo
[mikelkl/APTOS2019](https://github.com/mikelkl/APTOS2019).
Repository hiện chưa có mã huấn luyện hoặc kết quả EfficientNet của nhóm.
Khi bổ sung, cần giữ cùng nhiệm vụ phân độ và manifest, đồng thời ghi rõ mọi thay đổi về dữ liệu,
tiền xử lý và ngân sách huấn luyện.

### 3.3. Thực nghiệm nhị phân bổ sung

Nhãn gốc được ánh xạ thành `0 -> No DR`, `1-4 -> DR`.
ResNet18 sử dụng lớp cuối **512 -> 1**, huấn luyện bằng `BCEWithLogitsLoss`.
Trong suy luận, logit đi qua sigmoid rồi so với ngưỡng đã chọn trên validation.

Baseline nhị phân đơn giản là luôn dự đoán lớp phổ biến nhất trong train, ở đây là DR.
Kết quả nhị phân và phân độ được báo cáo riêng vì yêu cầu đầu ra khác nhau.

<a id="chuong-4"></a>

## Chương 4. Tiền xử lý dữ liệu và triển khai mô hình

### 4.1. Tiền xử lý ảnh

Ảnh RGB được cắt viền đen theo ngưỡng cường độ 7, đệm thành hình vuông để giữ tỷ lệ,
sau đó resize về **224 x 224** và chuẩn hóa theo ImageNet.
Nếu vùng cắt có chiều rộng hoặc cao nhỏ hơn 30% ảnh gốc, ảnh được giữ lại để hạn chế cắt sai ảnh tối.

Train áp dụng lật ngang ngẫu nhiên và xoay trong khoảng **±15°**.
Validation, test và suy luận dùng tiền xử lý xác định, không tăng cường ngẫu nhiên.
Mean chuẩn hóa là `[0.485, 0.456, 0.406]`, std là `[0.229, 0.224, 0.225]`.

### 4.2. Chia tập và tái sử dụng manifest

Dùng `StratifiedGroupKFold`, stratify theo năm nhãn gốc và nhóm theo hash pixel, seed 42.
Một bước chia năm fold lấy khoảng 20% làm test; trên phần còn lại, bước chia bốn fold lấy validation.
Đây là **một cách chia xấp xỉ 60/20/20**, không phải đánh giá cross-validation trên toàn bộ các fold.

| Tập | Mức 0 | Mức 1 | Mức 2 | Mức 3 | Mức 4 | Tổng |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1.083 | 222 | 599 | 116 | 177 | **2.197** |
| Validation | 361 | 74 | 200 | 38 | 59 | **732** |
| Test | 361 | 74 | 200 | 39 | 59 | **733** |

Hai notebook đọc cùng [manifest](results/split_manifest.csv), kiểm tra ID, nhãn và nhóm pixel trước khi sử dụng.
Không có nhóm trùng pixel xuất hiện ở nhiều tập; cách nhóm này chưa bao phủ mọi ảnh gần trùng hoặc quan hệ bệnh nhân.

### 4.3. Thiết lập huấn luyện

Môi trường của lần chạy đã báo cáo: **Windows, Python 3.13.17, PyTorch CPU**.
Hai mô hình phân độ được khởi tạo riêng từ ImageNet và fine-tune toàn mạng.
Seed và generator của train được đặt lại cho từng mô hình để kiểm soát thứ tự batch và augmentation.

| Thiết lập | Softmax | Ordinal |
|---|---|---|
| Backbone | ResNet18 pretrained ImageNet | ResNet18 pretrained ImageNet |
| Batch size | 16 | 16 |
| Số epoch đã chạy | 2 | 2 |
| Optimizer | AdamW | AdamW |
| Learning rate | `1e-4` | `1e-4` |
| Weight decay | `1e-4` | `1e-4` |
| Loss | CrossEntropy có trọng số lớp | BCE có `pos_weight` theo ngưỡng |
| Tiêu chí checkpoint | QWK validation cao nhất | QWK validation cao nhất |
| Epoch được chọn | **1** | **2** |
| Thời gian theo log | Khoảng 26,3 phút | Khoảng 19,7 phút |

Thời gian trên chưa gồm toàn bộ bước kiểm tra dữ liệu.
Code có early stopping với patience 3, nhưng cơ chế này không dừng lần chạy hai epoch.
Xem [cấu hình](results/grading/run_config.json), [lịch sử Softmax](results/grading/softmax/history.csv)
và [lịch sử ordinal](results/grading/ordinal/history.csv).

Nhánh nhị phân cũng chạy hai epoch, nhưng epoch đầu chỉ học lớp cuối và epoch thứ hai fine-tune toàn mạng.
Learning rate backbone là `1e-4`, head là `1e-3`; checkpoint chọn theo validation ROC-AUC.

### 4.4. Đánh giá và lựa chọn mô hình

Phân độ được đánh giá bằng accuracy, balanced accuracy, macro-F1, quadratic weighted kappa (QWK),
MAE theo số grade, tỷ lệ sai lệch tối đa một grade và confusion matrix năm lớp.
Macro-F1 giúp đọc hiệu năng giữa các lớp có quy mô khác nhau; MAE thấp hơn thể hiện sai lệch grade trung bình nhỏ hơn.

Checkpoint của từng mô hình được chọn từ validation. **Softmax được chọn cho suy luận** vì
validation QWK **0,8398** cao hơn ordinal **0,8197**.
Test chỉ được dùng để đánh giá sau lựa chọn này; không dùng test QWK để đổi mô hình mặc định.
Xem [quyết định lựa chọn](results/grading/model_selection.json).

Với nhị phân, checkpoint được chọn theo validation ROC-AUC, sau đó chọn ngưỡng tối đa hóa F1 validation.
Ngưỡng **0,12279295921325684** được cố định trước khi đánh giá test.

### 4.5. Kết quả thực nghiệm

#### 4.5.1. Phân độ năm mức

| Phương pháp | Accuracy | Balanced accuracy | Macro-F1 | QWK | MAE | Lệch <= 1 grade |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 + Softmax | **71,08%** | **62,17%** | **55,52%** | 0,8170 | **0,3929** | **91,81%** |
| ResNet18 + ordinal | 65,76% | 47,88% | 45,13% | **0,8231** | 0,4707 | 88,27% |

Softmax phân loại đúng **521/733 ảnh**, ordinal đúng **482/733 ảnh**.
Ordinal có test QWK nhỉnh hơn, trong khi Softmax có accuracy, macro-F1 và tỷ lệ lệch tối đa một grade cao hơn,
đồng thời MAE thấp hơn trong lần chạy này. Chưa có đánh giá nhiều seed hoặc kiểm định ý nghĩa thống kê.

![Loss và validation QWK của Softmax và ordinal](results/grading/training_curves.png)

Train loss của cả hai giảm ở epoch 2, nhưng validation loss tăng.
Validation QWK của Softmax giảm từ 0,8398 xuống 0,8326, còn ordinal tăng từ 0,7769 lên 0,8197.
Do đó, hai mô hình được nạp từ hai epoch tốt nhất khác nhau.
Độ lớn loss CrossEntropy và BCE không được dùng để xếp hạng trực tiếp hai mô hình.

![Ma trận nhầm lẫn phân độ trên test nội bộ](results/grading/test_confusion_matrices.png)

| Mức thật | Số ảnh | Recall Softmax | Recall ordinal |
|---:|---:|---:|---:|
| 0 | 361 | 97,23% | 97,23% |
| 1 | 74 | 74,32% | 25,68% |
| 2 | 200 | 32,00% | 32,50% |
| 3 | 39 | 61,54% | 12,82% |
| 4 | 59 | 45,76% | 71,19% |

Phân biệt mức 2 còn hạn chế ở cả hai phương án.
Softmax nhầm 54/200 ảnh mức 2 thành mức 1 và 50/200 ảnh thành mức 3;
ordinal nhầm 31/39 ảnh mức 3 thành mức 4.
Các số liệu cho thấy loại nhầm lẫn, chưa xác định nguyên nhân cụ thể ở từng ảnh.

Minh chứng: [bảng chỉ số](results/grading/test_grade_metrics.csv),
[dự đoán từng ảnh](results/grading/test_grade_predictions.csv),
[báo cáo Softmax](results/grading/softmax/classification_report.csv)
và [báo cáo ordinal](results/grading/ordinal/classification_report.csv).

#### 4.5.2. Phát hiện No DR/DR

Test nhị phân gồm 361 ảnh No DR và 372 ảnh DR.

| Phương pháp | Accuracy | Recall DR | Specificity | F1 DR | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Luôn dự đoán DR | 50,75% | 100,00% | 0,00% | 67,33% | 0,5000 |
| ResNet18, ngưỡng 0,5 | 96,45% | 95,16% | 97,78% | 96,46% | 0,9941 |
| ResNet18, ngưỡng validation | **96,86%** | **98,39%** | **95,29%** | **96,95%** | **0,9941** |

Tại ngưỡng validation: **TN=344, FP=17, FN=6, TP=366**; precision DR là 95,56%, AP là 0,9942.
So với ngưỡng 0,5, số FN giảm từ 18 còn 6 và FP tăng từ 8 lên 17.
Sáu FN gồm một ảnh mức nhẹ và năm ảnh mức trung bình.

Xem [chỉ số nhị phân](results/test_metrics.csv), [dự đoán nhị phân](results/test_predictions.csv)
và [hình đánh giá](results/test_evaluation.png).
Đây là kết quả nhận diện No DR/DR, không phải accuracy phân loại đúng năm mức.

### 4.6. Suy luận ảnh đơn và demo

Notebook phân độ cung cấp `predict_grade_image` để chạy suy luận với mô hình đã nạp trong kernel:

```python
predict_grade_image(r"D:\Datasets\anh_day_mat.png", model_type="softmax")
predict_grade_image(r"D:\Datasets\anh_day_mat.png", model_type="ordinal")
```

Thay đường dẫn minh họa bằng một ảnh thực tế. Hàm trả tên ảnh, tên mô hình, `pred_grade` và `grade_name`.
Nếu bỏ `model_type`, hàm dùng mô hình được chọn bằng QWK validation.
Nhánh nhị phân có hàm `predict_image` trong notebook tương ứng.

Khi dùng kernel mới hoặc chuyển sang máy khác, cần nạp đúng kiến trúc và checkpoint đã lưu để suy luận.
Checkpoint không được đưa lên Git; không cần huấn luyện lại chỉ để trình diễn một mô hình đã có trọng số.
Giao diện chung cho phép tải ảnh và so sánh mô hình hiện là hướng phát triển, chưa nằm trong repository này.

<a id="chuong-5"></a>

## Chương 5. Kết luận

### 5.1. Tóm tắt kết quả

Dự án đã xây dựng quy trình kiểm tra ảnh, chia tập dùng chung và đánh giá hai phương án phân độ dựa trên ResNet18.
Softmax được chọn bằng validation, đạt accuracy 71,08%, macro-F1 55,52%, QWK 0,8170 trên test nội bộ.
Ordinal đạt QWK 0,8231 nhưng có accuracy và macro-F1 thấp hơn trong lần chạy hiện tại.
Thực nghiệm bổ sung No DR/DR đạt accuracy 96,86% và recall DR 98,39% tại ngưỡng đã chốt trên validation.

### 5.2. Ý nghĩa và đóng góp

- Tạo manifest dùng chung, kiểm soát các ảnh trùng pixel giữa train, validation và test.
- So sánh hai cách thiết kế đầu ra trên cùng backbone, cùng dữ liệu và độ đo.
- Lưu cấu hình, lịch sử huấn luyện, dự đoán từng ảnh, confusion matrix và báo cáo theo lớp để kiểm tra lại kết quả.
- Cung cấp hàm suy luận ảnh đơn và cơ sở để bổ sung mô hình so sánh hoặc giao diện demo.

### 5.3. Hạn chế

- Mỗi mô hình mới chạy hai epoch với một seed; chưa có khảo sát nhiều cấu hình hoặc đánh giá nhiều lần chia.
- Recall mức 2 còn thấp; ordinal phân biệt mức 3 chưa tốt trong lần chạy hiện tại.
- Dữ liệu có ảnh trùng mâu thuẫn nhãn; nhóm theo pixel chưa bao phủ ảnh gần trùng và quan hệ bệnh nhân.
- Các điểm sigmoid chưa được hiệu chỉnh xác suất; chưa có đánh giá trên bộ dữ liệu ngoài hoặc kiểm định lâm sàng.
- EfficientNet và giao diện demo chung chưa được triển khai trong phiên bản này.

### 5.4. Định hướng cải tiến

Ưu tiên khảo sát chiến lược học lớp cuối rồi fine-tune, learning rate và trọng số loss bằng validation.
Mọi thay đổi cần lưu thành thực nghiệm riêng để đối chiếu với baseline hiện tại.

Tiếp theo, bổ sung EfficientNet cho cùng nhiệm vụ phân độ, ghi rõ cấu hình và ngân sách huấn luyện,
đồng thời đánh giá nhiều seed khi điều kiện tính toán cho phép.
Hướng ứng dụng là một giao diện suy luận chung sử dụng checkpoint đã lưu, cho phép chọn mô hình và đối chiếu đầu ra.

<a id="huong-dan"></a>

## Hướng dẫn chạy và cấu trúc repository

### Cấu trúc chính

```text
CS114_APTOS2019/
├── APTOS2019_Ordinal_Classification.ipynb  # Softmax và ordinal cho phân độ 0-4
├── APTOS2019_Binary_Classification.ipynb   # Thực nghiệm No DR/DR bổ sung
├── README.md
├── requirements.txt
├── results/
│   ├── split_manifest.csv                 # Manifest chung cho 3.662 ảnh
│   ├── grading/                           # Kết quả phân độ đã công bố
│   └── ...                                # Kết quả nhị phân đã công bố
├── config.local.json                      # Cấu hình dữ liệu riêng, Git bỏ qua
├── artifacts/                             # Kết quả chạy và checkpoint local, Git bỏ qua
└── .venv/                                 # Môi trường Python, Git bỏ qua
```

### Cài đặt môi trường

Chạy tại thư mục gốc dự án. `requirements.txt` ghi lại môi trường Windows/Python 3.13.17 đã sử dụng:

```powershell
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

### Cấu hình dữ liệu

Tải và giải nén bộ ảnh từ nguồn Kaggle đã nêu, sau đó tạo `config.local.json` tại thư mục gốc:

```json
{
  "data_dir": "D:/Datasets/APTOS 2019"
}
```

Thay đường dẫn minh họa bằng thư mục dữ liệu trên máy. Dùng `/` trong JSON để hỗ trợ đường dẫn Windows có dấu cách.
Có thể đặt biến môi trường `APTOS_DATA_DIR` thay thế.

Bộ đọc hỗ trợ `train.csv` cùng `train_images/`, hoặc ba CSV `train_1.csv`, `valid.csv`, `test.csv`
cùng các thư mục `train_images/`, `val_images/`, `test_images/`.
Ảnh PNG có thể nằm trực tiếp trong thư mục ảnh hoặc lồng thêm một thư mục cùng tên.
Chỉ các phần có nhãn hợp lệ mới được sử dụng; manifest được xác minh với ID, nhãn và nhóm ảnh thực tế.

### Chạy notebook

Mở [notebook phân độ](APTOS2019_Ordinal_Classification.ipynb) trong Antigravity/Jupyter,
chọn kernel `.venv` và chạy các ô theo thứ tự. Lần đầu cần Internet để tải trọng số ImageNet.
Notebook phân độ chạy độc lập với [notebook nhị phân](APTOS2019_Binary_Classification.ipynb).

Mỗi lần chạy ô cấu hình phân độ tạo thư mục riêng dưới `artifacts/resnet18_grade_seed42_<thời gian>/`.
Các thư mục `softmax/` và `ordinal/` chứa checkpoint, lịch sử và báo cáo từng mô hình.
Thư mục `results/grading/` giữ bộ kết quả đã công bố; quá trình chạy mới không tự ghi đè bộ báo cáo này.

Nếu có `results/test_predictions.csv`, notebook phân độ xác minh và ghép kết quả hai nhiệm vụ theo `id_code`,
tạo `test_joint_predictions.csv`. Bảng này đối chiếu các đầu ra độc lập, chưa phải đánh giá một hệ thống hai bước.

Dataset ảnh, môi trường Python, cấu hình local và checkpoint được bỏ qua bằng `.gitignore`.

<a id="tai-lieu-tham-khao"></a>

## Tài liệu tham khảo

1. [APTOS 2019 Blindness Detection - dữ liệu cuộc thi gốc](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
2. [MariaHerreroT/APTOS2019 - bản phân phối dữ liệu đã sử dụng](https://www.kaggle.com/datasets/mariaherrerot/aptos2019).
3. [PyTorch - Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
4. [PyTorch - CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html).
5. [PyTorch - BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html).
6. [mikelkl/APTOS2019 - tham khảo cho hướng mở rộng EfficientNet](https://github.com/mikelkl/APTOS2019).
