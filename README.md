<p align="center">
  <img src="assets/uit-logo.png" alt="Đại học Quốc gia Thành phố Hồ Chí Minh — Trường Đại học Công nghệ Thông tin" width="720">
</p>

<h1 align="center">BÁO CÁO ĐỒ ÁN CUỐI KỲ<br>MÔN MÁY HỌC — CS114</h1>

<h2 align="center">DỰ ĐOÁN MỨC ĐỘ BỆNH VÕNG MẠC DO ĐÁI THÁO ĐƯỜNG<br>TRÊN BỘ DỮ LIỆU APTOS 2019</h2>

- Môn học: Máy học — CS114.
- Lớp: CS114.R11.
- Giảng viên hướng dẫn: Huỳnh Tân Bối.
- Nhóm: 41.

### Thành viên thực hiện

| STT | MSSV | Họ và tên | GitHub | Email |
|---:|---|---|---|---|
| 1 | 24520708 | Triệu Quang Huy | 1can5ez | 24520708@gm.uit.edu.vn |
| 2 | 24520723 | Nguyễn Tuấn Khải | nguyentuankhai120906 | 24520723@gm.uit.edu.vn |

## Mục lục

1. [Mở đầu](#mo-dau)
2. [Chương 1. Cơ sở lý thuyết](#co-so-ly-thuyet)
3. [Chương 2. Dữ liệu và phương pháp](#du-lieu)
4. [Chương 3. Kết quả thực nghiệm](#huan-luyen-danh-gia)
5. [Chương 4. Minh họa dự đoán](#ung-dung)
6. [Kết luận và hướng phát triển](#ket-luan)
7. [Tài liệu tham khảo](#tai-lieu-tham-khao)
8. [Phụ lục A. Hướng dẫn cài đặt và sử dụng](#huong-dan)

<a id="tong-quan"></a>
<a id="mo-dau"></a>

## Mở đầu

### 1. Lý do chọn đề tài

APTOS 2019 đặt ra bài toán dự đoán mức độ bệnh võng mạc do đái tháo đường từ ảnh đáy mắt.
Mỗi ảnh được gán một trong năm nhãn, từ mức 0 đến mức 4. Các nhãn có thứ tự về mức độ bệnh,
do đó dự đoán sai một mức và sai nhiều mức cần được xem xét khác nhau khi đánh giá.
[Mô tả cuộc thi](https://www.kaggle.com/competitions/aptos2019-blindness-detection/overview)
là cơ sở xác định đầu vào, đầu ra và phạm vi của đồ án.

Đề tài cho phép nhóm vận dụng kiến thức về mạng nơ-ron tích chập, học chuyển giao và hồi quy
vào một bài toán có dữ liệu ảnh thực tế. Ngoài việc huấn luyện mô hình, nhóm cần xử lý sự
chênh lệch số lượng giữa các lớp, chất lượng ảnh không đồng đều và những ảnh trùng có nhãn khác nhau.
Đây cũng là cơ sở để phân tích vì sao một chỉ số tổng hợp chưa phản ánh đầy đủ khả năng dự đoán.

### 2. Mục tiêu

Nhóm xây dựng mô hình dự đoán trực tiếp mức bệnh từ một ảnh đáy mắt, với đầu vào và đầu ra như sau.

| Thành phần | Mô tả |
|---|---|
| Đầu vào | Một ảnh đáy mắt RGB |
| Đầu ra của mạng | Điểm mức độ liên tục, được ký hiệu là severity_score |
| Kết quả cuối cùng | Nhãn pred_grade từ 0 đến 4 và tên mức bệnh grade_name |

Các mục tiêu cụ thể gồm:

1. Khảo sát phân bố nhãn, ảnh trùng và nhãn mâu thuẫn; chuẩn bị cách chia dữ liệu thống nhất.
2. Xây dựng mô hình EfficientNet-B2 hồi quy để khai thác thứ tự giữa năm mức bệnh.
3. Đánh giá kết quả tổng thể, phân tích sai sót theo lớp và thử nghiệm cách chuyển điểm thành nhãn.
4. Minh họa dự đoán ảnh đơn và nộp kết quả lên Kaggle để có thêm đánh giá trên dữ liệu ẩn nhãn.

### 3. Đối tượng và phạm vi thực hiện

Đối tượng của đồ án là ảnh đáy mắt có nhãn mức độ bệnh trong APTOS 2019. Nhóm sử dụng
3.662 ảnh có nhãn để chia train, validation và test nội bộ, đồng thời nộp dự đoán theo cơ chế
đánh giá của cuộc thi Kaggle. No DR được hiểu là nhãn mức 0 của bộ dữ liệu.

Thực nghiệm tập trung vào một kiến trúc EfficientNet-B2, một cách chia tập và seed 42.
Nhóm chưa kiểm chứng trên bộ dữ liệu từ nguồn khác và chưa xây dựng hệ thống chẩn đoán lâm sàng.

### 4. Phương pháp thực hiện

Nhóm tìm hiểu kiến trúc EfficientNet và học chuyển giao, khảo sát dữ liệu rồi xây dựng quy trình
tiền xử lý, huấn luyện và dự đoán. Trong thực nghiệm, checkpoint và ngưỡng được lựa chọn bằng
validation; test nội bộ dùng để đánh giá sau khi đã chốt hai thành phần này. Bên cạnh các chỉ số
tổng hợp, nhóm sử dụng ma trận nhầm lẫn và kết quả từng lớp để nhận xét khả năng của mô hình.

<a id="chuong-1"></a>
<a id="co-so-ly-thuyet"></a>

## Chương 1. Cơ sở lý thuyết

### 1.1. Mạng nơ-ron tích chập và học chuyển giao

Mạng nơ-ron tích chập (CNN) học các bộ lọc để trích xuất đặc trưng từ ảnh. Các lớp đầu thường
biểu diễn những đặc điểm cục bộ; các lớp sau kết hợp chúng thành biểu diễn phục vụ dự đoán.
Trong đồ án, phần trích xuất đặc trưng được gọi là backbone, còn lớp đưa ra điểm mức độ là lớp đầu ra.

Học chuyển giao sử dụng trọng số từ một nhiệm vụ đã được huấn luyện trước để khởi tạo mô hình
cho nhiệm vụ mới. Nhóm dùng trọng số ImageNet, huấn luyện lớp đầu ra trước rồi fine-tune backbone
trên ảnh APTOS. Cách tiếp cận này được triển khai theo nguyên tắc trong
[hướng dẫn học chuyển giao của PyTorch](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).

### 1.2. Kiến trúc EfficientNet-B2

[EfficientNet](https://proceedings.mlr.press/v97/tan19a.html) cân bằng việc mở rộng độ sâu,
độ rộng và độ phân giải đầu vào của mạng. Nhóm chọn phiên bản B2 để thực hiện học chuyển giao
trong điều kiện tài nguyên GPU hiện có.

Mô hình sử dụng EfficientNet-B2 của torchvision với trọng số IMAGENET1K_V1. Sau phần trích xuất
và gộp đặc trưng, mỗi ảnh được biểu diễn bằng vector 1.408 chiều. Nhóm thay lớp cuối bằng
Linear(1408, 1), giữ phần dropout của kiến trúc để đầu ra là một điểm liên tục.
Thông tin về mô hình gốc và trọng số được trình bày trong
[tài liệu EfficientNet-B2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b2.html).

### 1.3. Biểu diễn mức bệnh bằng hồi quy

Các nhãn 0, 1, 2, 3, 4 có thứ tự, vì vậy nhóm biểu diễn nhãn bằng một giá trị số và huấn luyện
mạng dự đoán điểm mức độ. Hàm mất mát MSE tính bình phương chênh lệch giữa điểm dự đoán và nhãn.
Theo biểu diễn này, dự đoán lệch nhiều mức chịu mức phạt lớn hơn dự đoán lệch một mức.
Đây là giả định mô hình hóa trên nhãn của bộ dữ liệu; khoảng cách số học giữa các nhãn không
được xem là thước đo lâm sàng của mức độ tổn thương.

Với nhãn thật y, điểm dự đoán s và trọng số ảnh w, loss của một nhóm tích lũy gradient là
L = Σ w × (s − y)² / Σ w. Trọng số tỷ lệ nghịch với căn bậc hai tần suất nhãn trong train.
Mục đích là tăng đóng góp của các lớp ít mẫu mà không để trọng số chênh lệch quá lớn.

Điểm đầu ra không phải xác suất và có thể nằm ngoài khoảng 0–4. Điểm này chỉ được chuyển
thành nhãn 0–4 khi tính chỉ số phân loại hoặc trả kết quả dự đoán. Bốn ngưỡng được sử dụng
trong thực nghiệm là [0.5, 1.5, 2.5, 3.5]; cách lựa chọn được trình bày ở mục 3.3.

### 1.4. Các độ đo đánh giá

Nhóm đánh giá cả điểm hồi quy và nhãn sau khi chuyển đổi theo ngưỡng.

| Độ đo | Ý nghĩa trong đồ án |
|---|---|
| Quadratic Weighted Kappa (QWK) | Mức đồng thuận giữa nhãn thật và nhãn dự đoán, có điều chỉnh đồng thuận ngẫu nhiên và trọng số bình phương theo khoảng cách giữa các nhãn |
| Accuracy | Tỷ lệ ảnh được dự đoán đúng hoàn toàn mức bệnh |
| Precision từng lớp | Trong các ảnh được dự đoán thuộc một mức, tỷ lệ ảnh thực sự thuộc mức đó |
| Recall từng lớp | Trong các ảnh thực sự thuộc một mức, tỷ lệ ảnh được dự đoán đúng |
| Macro-F1 | Trung bình F1 của năm lớp, mỗi lớp đóng góp như nhau |
| Balanced accuracy | Trung bình recall của năm lớp |
| RMSE và MAE | Sai số giữa điểm hồi quy liên tục và nhãn gốc |
| Tỷ lệ lệch tối đa một mức | Tỷ lệ ảnh có nhãn dự đoán cách nhãn thật không quá một mức |

Với từng lớp, precision = TP / (TP + FP), recall = TP / (TP + FN) và
F1 = 2 × precision × recall / (precision + recall). TP là số ảnh của lớp được dự đoán đúng;
FP là số ảnh lớp khác bị dự đoán vào lớp đó; FN là số ảnh của lớp bị dự đoán sang lớp khác.

QWK là độ đo của [cuộc thi APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/overview/evaluation).
Theo định nghĩa trong [tài liệu Cohen's kappa của scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html),
QWK bằng 1 khi hai tập nhãn trùng hoàn toàn, bằng 0 khi mức đồng thuận tương đương kỳ vọng
ngẫu nhiên theo phân bố nhãn, và có thể âm. QWK không phải accuracy và không được diễn giải
thành tỷ lệ phần trăm ảnh đúng. Ma trận nhầm lẫn được dùng để xem cụ thể các mức bệnh bị nhầm lẫn.

<a id="chuong-2"></a>
<a id="du-lieu"></a>

## Chương 2. Dữ liệu và phương pháp

### 2.1. Nguồn dữ liệu

Repository hiện sử dụng dữ liệu gốc từ cuộc thi
[APTOS 2019 Blindness Detection trên Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
Phần dữ liệu có nhãn gồm 3.662 ảnh trong thư mục train_images và tệp train.csv với hai cột
id_code, diagnosis. Mỗi id_code tương ứng với một ảnh PNG; diagnosis là nhãn mức độ bệnh.

Cuộc thi còn cung cấp 1.928 ảnh test công khai không kèm nhãn thật. Nhóm tách train,
validation và test nội bộ từ 3.662 ảnh có nhãn để tính các độ đo và phân tích lỗi.
Điểm Kaggle được báo cáo riêng ở mục 3.6, tránh nhầm với kết quả trên 733 ảnh test nội bộ.

Lần chạy đã lưu kết quả sử dụng bản phân phối lại của MariaHerreroT. Khi chuyển sang bản gốc,
nhóm đã đối chiếu toàn bộ 3.662 ảnh: ID, nhãn và pixel RGB đều khớp với dữ liệu của lần chạy đó.

### 2.2. Phân bố nhãn và đặc điểm dữ liệu

Bảng 2.1. Phân bố năm mức bệnh trong phần dữ liệu có nhãn.

| Nhãn | Tên mức bệnh | Số ảnh |
|---:|---|---:|
| 0 | No DR — Không có dấu hiệu DR theo nhãn dữ liệu | 1.805 |
| 1 | Mild — Nhẹ | 370 |
| 2 | Moderate — Trung bình | 999 |
| 3 | Severe — Nặng | 193 |
| 4 | Proliferative DR — Tăng sinh | 295 |
| Tổng | | 3.662 |

Số lượng ảnh giữa các lớp chênh lệch đáng kể. Mức 0 chiếm gần một nửa dữ liệu, trong khi
mức 3 chỉ có 193 ảnh. Nếu chỉ xét accuracy, kết quả tốt ở lớp đông mẫu có thể che khuất
sai sót ở các lớp ít mẫu. Do đó, nhóm theo dõi thêm balanced accuracy, macro-F1 và recall
của từng lớp trong phần đánh giá.

Ảnh cũng khác nhau về kích thước, ánh sáng và vùng nền tối. Nhóm thống nhất cách xử lý
ảnh trước khi đưa vào mạng để hạn chế sự khác biệt không liên quan đến nhãn.

### 2.3. Xử lý ảnh trùng và nhãn mâu thuẫn

Nhóm sử dụng mã băm SHA-256 từ kích thước và pixel RGB để xác định ảnh trùng hoàn toàn.
Kết quả ghi nhận 3.534 nhóm ảnh duy nhất, tương ứng với 128 bản ảnh trùng thêm.
Trong đó, có 30 nhóm gồm 62 ảnh mang nhãn mức độ không thống nhất.

Nhóm giữ nguyên nhãn do bộ dữ liệu cung cấp và đưa các ảnh có cùng mã băm vào cùng một tập.
Cách chia này tránh việc một ảnh trùng hoàn toàn xuất hiện ở cả train và test.
Tuy nhiên, nhóm theo pixel chưa loại trừ mọi ảnh gần trùng hoặc ảnh thuộc cùng một bệnh nhân.

### 2.4. Chia tập dữ liệu

Nhóm sử dụng StratifiedGroupKFold với seed 42, phân tầng theo năm nhãn và gom nhóm theo mã băm ảnh.
Lần chia đầu lấy một trong năm fold làm test; phần còn lại tiếp tục được chia thành bốn fold
để lấy validation. Kết quả là cách chia xấp xỉ 60% train, 20% validation và 20% test.

Bảng 2.2. Số lượng ảnh theo nhãn trong từng tập thực nghiệm.

| Tập | Mức 0 | Mức 1 | Mức 2 | Mức 3 | Mức 4 | Tổng |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1.083 | 222 | 599 | 116 | 177 | 2.197 |
| Validation | 361 | 74 | 200 | 38 | 59 | 732 |
| Test | 361 | 74 | 200 | 39 | 59 | 733 |

Danh sách ảnh và tập tương ứng được lưu trong [split_manifest.csv](results/split_manifest.csv).
Mọi lần chạy sử dụng cùng manifest để có thể đối chiếu kết quả trên cùng dữ liệu.
Đây là một lần chia cố định, chưa phải thí nghiệm huấn luyện trên toàn bộ các fold.

### 2.5. Tiền xử lý và tăng cường dữ liệu

Trước khi đưa ảnh vào mạng, nhóm thực hiện các bước sau:

1. Chuyển ảnh sang RGB và cắt vùng viền tối theo ngưỡng 7. Nếu vùng cắt có chiều rộng hoặc
   chiều cao nhỏ hơn 30% kích thước ban đầu, giữ nguyên ảnh để tránh cắt quá nhiều.
2. Đệm ảnh thành hình vuông, sau đó đổi kích thước về 288×288 bằng nội suy bilinear.
3. Chuẩn hóa theo mean [0.485, 0.456, 0.406] và std [0.229, 0.224, 0.225] của trọng số ImageNet.

Trong huấn luyện, nhóm bổ sung lật ngang, lật dọc, xoay ngẫu nhiên trong khoảng ±15° và
thay đổi nhẹ độ sáng, độ tương phản. Validation, test và dự đoán ảnh đơn sử dụng cùng quy trình
tiền xử lý nhưng không áp dụng các biến đổi ngẫu nhiên. Ảnh train và validation sau bước
xử lý cố định được lưu đệm để giảm thời gian đọc, xử lý ở các epoch sau.

### 2.6. Quy trình xây dựng mô hình

Quy trình dự đoán gồm: ảnh đáy mắt → cắt viền tối và đệm vuông → đổi kích thước và chuẩn hóa
→ EfficientNet-B2 → điểm hồi quy → chuyển đổi theo ngưỡng → mức bệnh 0–4.

Trong huấn luyện, nhóm tính trọng số lớp chỉ từ train và cập nhật tham số bằng MSE có trọng số.
Validation được sử dụng để theo dõi mô hình, chọn checkpoint và đánh giá các phương án ngưỡng.
Sau khi khóa lựa chọn, nhóm đánh giá trên test nội bộ và lưu dự đoán của từng ảnh để phân tích.

<a id="chuong-3"></a>
<a id="huan-luyen-danh-gia"></a>

## Chương 3. Kết quả thực nghiệm

### 3.1. Môi trường và thiết lập thực nghiệm

Nhóm thực hiện thí nghiệm bằng Python, PyTorch và torchvision trên GPU NVIDIA GeForce
RTX 3050 Laptop 4 GB. Thư viện pandas và NumPy được dùng để xử lý bảng dữ liệu;
scikit-learn và Matplotlib được dùng để tính độ đo và trực quan hóa kết quả.

Bảng 3.1. Thiết lập của lần huấn luyện được báo cáo.

| Thiết lập | Giá trị |
|---|---|
| Kiến trúc | EfficientNet-B2, trọng số ImageNet V1 |
| Kích thước ảnh | 288×288 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM |
| Batch size | 8 ảnh |
| Tích lũy gradient | 2 bước, tối đa 16 ảnh mỗi lần cập nhật |
| Hàm mất mát | MSE có trọng số theo nhãn trong train |
| Optimizer | AdamW, weight decay 1e-4 |
| Giai đoạn đầu | 2 epoch chỉ huấn luyện lớp đầu ra, learning rate 1e-3 |
| Fine-tune | Learning rate backbone 1e-4, lớp đầu ra 3e-4 |
| BatchNorm | Giữ running statistics; học tham số affine khi mở backbone |
| Mixed precision | FP16 autocast và GradScaler; tính MSE bằng FP32 |
| Điều chỉnh learning rate | ReduceLROnPlateau, factor 0,5, patience 2 |
| Early stopping | Patience 6 trong giai đoạn fine-tune |
| Giới hạn huấn luyện | 30 epoch hoặc khoảng 60 phút |
| Seed | 42 |

Trong hai epoch đầu, nhóm cố định backbone để lớp đầu ra thích nghi với nhiệm vụ hồi quy.
Sau đó, nhóm mở backbone và fine-tune với learning rate thấp hơn lớp đầu ra.
Tích lũy gradient và mixed precision giúp thực hiện quá trình này trong giới hạn bộ nhớ GPU.

Thiết lập cùng phiên bản thư viện được lưu trong [run_config.json](results/regression/run_config.json).

### 3.2. Diễn biến huấn luyện và lựa chọn checkpoint

Checkpoint được chọn theo accuracy trên validation với ngưỡng cố định; nếu bằng nhau thì
xét macro-F1, sau đó đến QWK. Lần chạy đã lưu kết thúc sau 20 epoch và chọn checkpoint ở epoch 14.

![Diễn biến huấn luyện EfficientNet-B2](results/regression/training_curves.png)

Hình 3.1. Loss trong huấn luyện và các chỉ số validation qua 20 epoch.

Lịch sử chi tiết nằm trong [history.csv](results/regression/history.csv).
Loss train có trọng số theo lớp, còn loss validation không có trọng số; vì vậy cần lưu ý
sự khác nhau này khi đọc và so sánh hai đường loss.

Loss train tiếp tục giảm ở những epoch cuối, trong khi các chỉ số validation dao động và
không cải thiện tương ứng. Kết quả này cho thấy giảm loss train chưa đủ để kết luận mô hình
tổng quát hóa tốt hơn; nhóm sử dụng checkpoint đã chọn bằng validation khi đánh giá test.

### 3.3. Thực nghiệm lựa chọn ngưỡng

Trong huấn luyện, nhóm dùng bốn ngưỡng [0.5, 1.5, 2.5, 3.5] để chuyển điểm liên tục thành
năm mức bệnh. Ví dụ, điểm 2,2 được gán mức 2; điểm 3,6 được gán mức 4.
Tại đúng một ngưỡng, kết quả thuộc mức cao hơn.

Sau huấn luyện, nhóm so sánh checkpoint tốt nhất và checkpoint cuối, đồng thời thử các cách
hiệu chỉnh ngưỡng trên validation. Riêng bước hiệu chỉnh được đánh giá bằng năm fold có
gom nhóm ảnh trùng, sử dụng dự đoán ngoài fold để hạn chế việc chọn ngưỡng quá khớp với validation.
Đây là đánh giá cho bước hiệu chỉnh ngưỡng, không phải huấn luyện lại mạng trên năm fold.

Bảng 3.2. Kết quả so sánh các phương án ngưỡng trên validation.

| Cách đặt ngưỡng | Accuracy validation ngoài fold | Macro-F1 | QWK |
|---|---:|---:|---:|
| Cố định | 79,64% | 0,6506 | 0,9156 |
| Dịch đồng loạt bốn ngưỡng | 78,83% | 0,6310 | 0,9093 |
| Khớp bốn ngưỡng có thứ tự | 80,60% | 0,5917 | 0,9068 |
| Khớp có trọng số căn bậc hai nghịch tần suất | 78,96% | 0,6421 | 0,9107 |
| Khớp có trọng số nghịch tần suất | 75,96% | 0,6404 | 0,8973 |

Phương án khớp bốn ngưỡng có thứ tự tăng accuracy nhưng làm giảm macro-F1 và recall mức 1.
Nhóm yêu cầu phương án thay thế tăng accuracy ít nhất 0,5 điểm phần trăm, không giảm macro-F1,
không giảm QWK quá 0,02 và không giảm recall mức 1 hoặc mức 4. Các phương án thử nghiệm
không thỏa mãn đồng thời những điều kiện này, nên kết quả cuối giữ ngưỡng [0.5, 1.5, 2.5, 3.5].
Chi tiết được lưu trong [selection.json](results/regression/selection.json).

Các hàng trong Bảng 3.2 là những cách giải mã cùng một mô hình hồi quy. Thực nghiệm này
chưa cho phép kết luận về ưu thế của EfficientNet-B2 so với kiến trúc hoặc hàm mất mát khác.

### 3.4. Kết quả trên tập test nội bộ

Checkpoint và ngưỡng được khóa bằng validation trước khi đánh giá test. Test nội bộ không
tham gia lựa chọn hai thành phần này.

Các chỉ số dưới đây lấy từ lần chạy đã lưu, đánh giá trên 733 ảnh test nội bộ của manifest.

Bảng 3.3. Kết quả tổng hợp trên tập test nội bộ.

| Chỉ số | EfficientNet-B2 hồi quy |
|---|---:|
| QWK | 0,9109 |
| Accuracy | 79,81% |
| Balanced accuracy | 65,03% |
| Macro-F1 | 0,6412 |
| RMSE điểm liên tục | 0,5175 |
| MAE điểm liên tục | 0,2801 |
| Tỷ lệ lệch tối đa một mức | 97,41% |

QWK 0,9109 cho thấy kết quả có mức đồng thuận cao khi xét thứ tự các nhãn.
Tuy nhiên, giá trị này không có nghĩa là mô hình đạt accuracy 91,09%.
Accuracy 79,81% tương ứng với 585 trong tổng số 733 ảnh được dự đoán đúng hoàn toàn.

### 3.5. Kết quả từng lớp và phân tích lỗi

Bảng 3.4. Kết quả phân loại theo từng mức bệnh trên test nội bộ.

| Mức bệnh | Số ảnh test | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| 0 — No DR | 361 | 1,0000 | 0,9889 | 0,9944 |
| 1 — Mild | 74 | 0,6406 | 0,5541 | 0,5942 |
| 2 — Moderate | 200 | 0,7165 | 0,6950 | 0,7056 |
| 3 — Severe | 39 | 0,2738 | 0,5897 | 0,3740 |
| 4 — Proliferative DR | 59 | 0,7353 | 0,4237 | 0,5376 |

![Đánh giá trên tập test EfficientNet-B2](results/regression/test_evaluation.png)

Hình 3.2. Ma trận nhầm lẫn và phân bố điểm hồi quy theo nhãn thật trên test nội bộ.

Các bảng số liệu đầy đủ gồm [chỉ số tổng hợp](results/regression/test_regression_metrics.csv),
[classification report](results/regression/classification_report.csv),
[ma trận nhầm lẫn](results/regression/confusion_matrix.csv) và
[dự đoán từng ảnh](results/regression/test_regression_predictions.csv).

Kết quả giữa các mức bệnh chưa đồng đều. Mức 0 có recall 98,89%, trong khi mức 4 chỉ đạt 42,37%.
Sự chênh lệch này cũng thể hiện qua balanced accuracy 65,03% và macro-F1 0,6412, dù accuracy
tổng thể đạt 79,81%. Vì vậy, việc cải thiện các mức bệnh ít mẫu vẫn là vấn đề cần ưu tiên.

Từ ma trận nhầm lẫn, 31 trong 74 ảnh mức 1 bị dự đoán thành mức 2. Với mức 4, có 19 ảnh
bị dự đoán thành mức 3 và 14 ảnh thành mức 2. Ngược lại, mô hình dự đoán mức 3 cho nhiều ảnh
thuộc mức 2 và mức 4, khiến precision mức 3 chỉ đạt 27,38%.
Những kết quả này cho thấy mô hình còn gặp khó khăn khi phân biệt ranh giới giữa các mức bệnh.

Tỷ lệ lệch tối đa một mức đạt 97,41% cho thấy phần lớn sai số nằm ở các mức lân cận.
Tuy nhiên, điều này không thay thế cho yêu cầu dự đoán đúng từng mức, đặc biệt với các trường hợp nặng.
Mất cân bằng lớp, nhãn mâu thuẫn và thông tin ảnh bị giảm sau khi đổi kích thước là những yếu tố
cần khảo sát thêm bằng thí nghiệm; kết quả hiện tại chưa đủ để xác định riêng ảnh hưởng của từng yếu tố.

### 3.6. Kết quả nộp trên Kaggle

Nhóm sử dụng mô hình và ngưỡng đã chọn để tạo dự đoán và nộp lên cuộc thi APTOS 2019.
Submission đã được Kaggle chấm thành công sau thời hạn cuộc thi. Hai điểm sau được lấy
từ trang kết quả submission.

Bảng 3.5. Điểm QWK do Kaggle trả về.

| Phần đánh giá | QWK |
|---|---:|
| Private Score | 0,891314 |
| Public Score | 0,752930 |

Theo [cơ chế đánh giá của Kaggle](https://www.kaggle.com/docs/competitions), Public Score và
Private Score phản ánh hai phần dữ liệu đánh giá khác nhau của cuộc thi.
Các điểm này cũng không được tính trên 733 ảnh test nội bộ, nên cần trình bày riêng với
QWK 0,9109 và accuracy 79,81% ở mục 3.4. Do nhãn test của cuộc thi không được công khai,
nhóm không có accuracy hoặc báo cáo từng lớp tương ứng cho phần đánh giá Kaggle.

Private Score cao hơn Public Score trong lần nộp này. Chênh lệch đó có thể liên quan đến
thành phần và độ khó của từng phần dữ liệu; khi không có nhãn thật, nhóm chưa xác định được
nguyên nhân cụ thể. Kết quả được dùng để bổ sung đánh giá mô hình, không quy đổi thành vị trí
xếp hạng chính thức trong cuộc thi năm 2019.

### 3.7. Độ tin cậy và giới hạn của thực nghiệm

Nhóm gom các ảnh trùng hoàn toàn vào cùng một tập, tính trọng số lớp từ train và dùng
validation để chọn checkpoint, ngưỡng. Cấu hình, manifest, lịch sử và dự đoán từng ảnh được
lưu lại để đối chiếu với số liệu báo cáo.

Việc chia năm fold trong bước hiệu chỉnh ngưỡng chỉ đánh giá cách chuyển điểm thành nhãn
trên dự đoán validation của mạng đã chọn. Validation này đã được dùng để chọn checkpoint,
vì vậy kết quả ngoài fold của bước hiệu chỉnh không phải ước lượng độc lập cho toàn bộ
quy trình huấn luyện và lựa chọn mô hình.

Thực nghiệm còn các giới hạn sau:

- Mới ghi nhận một cách chia tập và một seed, chưa có kết quả nhiều lần chạy để ước lượng độ dao động.
- Gom nhóm theo pixel chỉ xử lý ảnh trùng hoàn toàn; ảnh gần trùng hoặc ảnh cùng bệnh nhân vẫn cần khảo sát thêm.
- Chưa thực hiện thí nghiệm đối chứng để tách riêng ảnh hưởng của trọng số lớp, tăng cường dữ liệu và kích thước ảnh.
- Chưa có đánh giá trên bộ dữ liệu từ nguồn khác; điểm Kaggle vẫn thuộc phạm vi cuộc thi APTOS 2019.

Do đó, báo cáo phản ánh kết quả của cấu hình đã chạy, chưa chứng minh từng kỹ thuật riêng lẻ
làm tăng kết quả hoặc mô hình đạt mức tương tự trên dữ liệu ngoài APTOS.

<a id="chuong-4"></a>
<a id="ung-dung"></a>

## Chương 4. Minh họa dự đoán

### 4.1. Mục tiêu và quy trình

Phần minh họa cho phép đưa một ảnh đáy mắt vào mô hình đã huấn luyện và xem kết quả.
Luồng xử lý gồm chọn ảnh, tiền xử lý, dự đoán điểm hồi quy, chuyển điểm theo ngưỡng và
hiển thị mức bệnh. Các bước tiền xử lý giống với tập test và không có biến đổi ngẫu nhiên.

Notebook [APTOS2019_Demo.ipynb](APTOS2019_Demo.ipynb) tách riêng phần dự đoán để trình bày.
Chạy ô nạp mô hình một lần, sau đó chạy ô chọn ảnh để xem mức bệnh và điểm hồi quy.
Notebook chỉ đọc checkpoint và ảnh được chọn, không cần đọc toàn bộ dataset hay huấn luyện lại.

Sau khi nạp checkpoint và ngưỡng đã chọn, cũng có thể gọi trực tiếp hàm:

```python
predict_grade_image(r"D:\Datasets\anh_day_mat.png")
```

Hàm trả về tên ảnh, kiến trúc, severity_score, pred_grade và grade_name.
Điểm hồi quy không được diễn giải thành phần trăm độ tin cậy.

### 4.2. Ví dụ từ kết quả test đã lưu

Ảnh 000c1434d8d7 thuộc tập test nội bộ. Dòng dự đoán đã lưu cho ảnh này có kết quả như sau.

![Ảnh đáy mắt 000c1434d8d7 trong tập test nội bộ](assets/severity_example.png)

Hình 4.1. Ảnh dùng để minh họa kết quả dự đoán.

Bảng 4.1. Kết quả đã lưu của ảnh 000c1434d8d7.

| Thành phần | Giá trị |
|---|---|
| Nhãn thật | 2 — Moderate |
| Điểm hồi quy | 1,9420 |
| Ngưỡng áp dụng | [0.5, 1.5, 2.5, 3.5] |
| Mức dự đoán | 2 — Moderate |

Điểm 1,9420 nằm giữa 1,5 và 2,5 nên được chuyển thành mức 2, trùng với nhãn gốc.
Ví dụ lấy từ [bảng dự đoán từng ảnh](results/regression/test_regression_predictions.csv),
minh họa cách diễn giải đầu ra. Đánh giá tổng thể sử dụng toàn bộ test nội bộ ở Chương 3.

### 4.3. Phạm vi chức năng hiện tại

Chức năng dự đoán được thực hiện trong notebook. Repository chưa có giao diện web hoặc
ứng dụng di động. Việc mở rộng thành công cụ sử dụng thực tế cần bổ sung đánh giá trên
dữ liệu độc lập và quy trình kiểm tra chất lượng ảnh đầu vào.

<a id="chuong-5"></a>
<a id="ket-luan"></a>

## Kết luận và hướng phát triển

### 1. Kết quả đạt được

Nhóm đã xây dựng quy trình khảo sát dữ liệu, tiền xử lý ảnh, huấn luyện và đánh giá mô hình
EfficientNet-B2 hồi quy mức độ bệnh võng mạc. Trên test nội bộ gồm 733 ảnh, mô hình đạt
QWK 0,9109 và accuracy 79,81%. Lần nộp Kaggle đạt Private QWK 0,891314 và Public QWK 0,752930.
Notebook hỗ trợ dự đoán ảnh đơn; cấu hình, lịch sử huấn luyện và kết quả từng ảnh được lưu
để phục vụ đối chiếu.

### 2. Hạn chế

Khả năng phân biệt các mức bệnh chưa đồng đều. Recall mức 4 còn thấp và precision mức 3
chưa cao, dù QWK tổng thể đạt 0,9109 trên test nội bộ. Thực nghiệm mới sử dụng một cách
chia dữ liệu và một seed; chưa có so sánh đối chứng giữa các kiến trúc hoặc đánh giá trên
nguồn dữ liệu khác. Các giới hạn này cần được xem xét khi diễn giải kết quả.

### 3. Hướng phát triển

- Về dữ liệu: khảo sát các nhóm có nhãn mâu thuẫn, phát hiện ảnh gần trùng và mở rộng đánh giá
  sang dữ liệu từ nguồn khác; chia theo bệnh nhân khi có đủ thông tin định danh.
- Về tiền xử lý: so sánh kích thước 288×288 với 384×384 hoặc 512×512; thử tiền xử lý Ben Graham
  và đánh giá ảnh hưởng lên từng lớp thay vì chỉ quan sát accuracy tổng thể.
- Về huấn luyện: so sánh các cách cân bằng lớp, hàm mất mát và tiêu chí chọn checkpoint,
  trong đó có lựa chọn theo QWK phù hợp với độ đo của cuộc thi.
- Về thực nghiệm: chạy nhiều seed hoặc nhiều fold, giữ cùng nguyên tắc chia dữ liệu để
  đánh giá mức dao động và độ ổn định của kết quả.
- Về giải thích kết quả: thử trực quan hóa vùng ảnh ảnh hưởng đến dự đoán, kết hợp xem xét
  các ảnh sai điển hình ở mức 1, 3 và 4.
- Về ứng dụng: xây dựng giao diện chọn ảnh và hiển thị mức bệnh, hỗ trợ xem lại các trường hợp
  sai để phục vụ phân tích mô hình.

Các hướng trên là công việc dự kiến, chưa được tính vào kết quả đã hoàn thành.

<a id="tai-lieu-tham-khao"></a>

## Tài liệu tham khảo

1. [APTOS 2019 Blindness Detection — mô tả cuộc thi](https://www.kaggle.com/competitions/aptos2019-blindness-detection/overview).
2. [APTOS 2019 — dữ liệu gốc](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
3. [APTOS 2019 — độ đo đánh giá](https://www.kaggle.com/competitions/aptos2019-blindness-detection/overview/evaluation).
4. [MariaHerreroT/APTOS2019 — bản phân phối dùng trong lần chạy đã lưu](https://www.kaggle.com/datasets/mariaherrerot/aptos2019).
5. [Tan và Le, 2019 — EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://proceedings.mlr.press/v97/tan19a.html).
6. [Torchvision — EfficientNet-B2 và trọng số ImageNet](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b2.html).
7. [PyTorch — Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
8. [PyTorch — MSELoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.MSELoss.html).
9. [PyTorch — Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/notes/amp_examples.html).
10. [Trường Đại học Công nghệ Thông tin — thông tin và nhận diện trường](https://www.uit.edu.vn/gioi-thieu?page=1).
11. [Scikit-learn — Cohen's kappa và các dạng trọng số](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html).
12. [Kaggle — tài liệu cuộc thi và cơ chế đánh giá](https://www.kaggle.com/docs/competitions).

<a id="huong-dan"></a>

## Phụ lục A. Hướng dẫn cài đặt và sử dụng

### A.1. Cấu trúc repository

```text
CS114_APTOS2019/
├── APTOS2019_Severity_Regression.ipynb
├── APTOS2019_Demo.ipynb
├── README.md
├── requirements.txt
├── assets/
│   ├── uit-logo.png
│   └── severity_example.png
├── results/
│   ├── split_manifest.csv
│   └── regression/
├── config.local.json
└── artifacts/
```

Dữ liệu ảnh, môi trường Python, config.local.json và checkpoint trong artifacts được bỏ qua
bằng .gitignore. Khi chỉ tải mã nguồn từ GitHub, cần chuẩn bị dữ liệu và huấn luyện mô hình,
hoặc bổ sung checkpoint cùng các tệp cấu hình của một lần chạy đã có.
Riêng notebook demo chỉ cần best_model.pt chứa trọng số, cấu hình và ngưỡng đã lưu.

### A.2. Cài đặt môi trường

Notebook sử dụng Python và PyTorch có hỗ trợ GPU CUDA. Môi trường của lần chạy đã lưu là
PyTorch 2.14.1+cu130 và torchvision 0.29.1+cu130 trên RTX 3050 Laptop GPU.
Tại thư mục gốc của repository trên Windows, chạy:

```powershell
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& ".\.venv\Scripts\python.exe" -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name())"
```

### A.3. Chuẩn bị dữ liệu

Tải và giải nén [dữ liệu gốc trên Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
Đường dẫn dữ liệu cần trỏ đến thư mục chứa trực tiếp train.csv và train_images:

```text
APTOS2019/
├── train.csv
├── train_images/
├── test.csv
├── test_images/
└── sample_submission.csv
```

Tạo config.local.json ở thư mục gốc repository với nội dung phù hợp với máy đang dùng:

```json
{"data_dir": "D:/Datasets/APTOS2019"}
```

Có thể đặt biến môi trường APTOS_DATA_DIR thay cho tệp cấu hình. Notebook chỉ sử dụng
train.csv và train_images cho quá trình chia tập, huấn luyện và đánh giá nội bộ.
Nhãn trong sample_submission.csv là giá trị mẫu phục vụ nộp bài, không phải nhãn thật của test.

### A.4. Chạy notebook và dự đoán ảnh

1. Mở APTOS2019_Severity_Regression.ipynb và chọn kernel của môi trường .venv.
2. Trong ô cấu hình, đặt RUN_MODE = 'train' nếu muốn huấn luyện một lần chạy mới.
   Mặc định RUN_MODE = 'load' dùng để nạp lần chạy đã được chỉ định bằng COMPLETED_RUN.
3. Chạy lần lượt các ô để đọc dữ liệu, lấy manifest, chuẩn bị ảnh và huấn luyện hoặc nạp mô hình.
4. Xem kết quả đánh giá trong notebook và gọi predict_grade_image với đường dẫn ảnh cần dự đoán.

Mỗi lần huấn luyện được lưu trong artifacts/efficientnet_b2_regression_seed42_&lt;thời gian&gt;/.
Lần huấn luyện đầu cần kết nối Internet để tải trọng số ImageNet.
Với cấu hình mặc định, batch size là 8 và tích lũy gradient là 2 bước. Nếu thiếu VRAM,
có thể giảm batch size xuống 4 và tăng tích lũy lên 4. MAX_TRAIN_MINUTES giới hạn thời gian huấn luyện.

### A.5. Demo bằng notebook riêng

1. Mở [APTOS2019_Demo.ipynb](APTOS2019_Demo.ipynb) từ thư mục repository trên máy Windows
   và chọn kernel của môi trường .venv.
2. Trong ô đầu tiên, đặt CHECKPOINT_PATH trỏ đến best_model.pt của lần chạy muốn sử dụng.
   Đường dẫn mặc định dùng checkpoint của lần chạy đã báo cáo ở Chương 3.
3. Chạy ô đầu tiên để nạp mô hình. Kích thước ảnh và ngưỡng được đọc từ checkpoint;
   notebook tự dùng GPU CUDA nếu có, hoặc CPU nếu không có.
4. Chạy ô thứ hai, chọn một ảnh đáy mắt trong cửa sổ mở ra và xem kết quả bên dưới ô.
5. Muốn dự đoán ảnh khác, chạy lại ô thứ hai. Nếu khởi động lại kernel, chạy lại cả hai ô.

Demo không cần train.csv, manifest, bộ nhớ đệm ảnh hay tài khoản Kaggle.
Tiền xử lý và cách chuyển điểm hồi quy thành mức bệnh giống notebook huấn luyện.
Checkpoint không được đưa lên GitHub; cần giữ tệp đã huấn luyện trên máy để chạy demo.
