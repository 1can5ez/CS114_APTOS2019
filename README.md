<p align="center">
  <img src="assets/uit-logo.png" alt="Đại học Quốc gia Thành phố Hồ Chí Minh — Trường Đại học Công nghệ Thông tin" width="720">
</p>

<p align="center">ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH<br>TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN</p>

<h1 align="center">BÁO CÁO ĐỒ ÁN CUỐI KỲ<br>MÔN MÁY HỌC — CS114</h1>

<h2 align="center">DỰ ĐOÁN MỨC ĐỘ BỆNH VÕNG MẠC DO ĐÁI THÁO ĐƯỜNG<br>TRÊN BỘ DỮ LIỆU APTOS 2019</h2>

- Môn học: Máy học — CS114.
- Lớp: [Điền mã lớp].
- Giảng viên hướng dẫn: [Điền họ và tên giảng viên].
- Nhóm: [Điền tên hoặc số nhóm].

### Thành viên thực hiện

| STT | MSSV | Họ và tên | GitHub | Email |
|---:|---|---|---|---|
| 1 | 24520708 | Triệu Quang Huy | 1can5ez | 24520708@gm.uit.edu.vn |
| 2 | 24520723 | Nguyễn Tuấn Khải | nguyentuankhai120906 | 24520723@gm.uit.edu.vn |

## Mục lục

1. [Tổng quan về đồ án](#tong-quan)
2. [Xây dựng bộ dữ liệu thực nghiệm](#du-lieu)
3. [Huấn luyện và đánh giá mô hình](#huan-luyen-danh-gia)
4. [Ứng dụng và hướng phát triển](#ung-dung)
5. [Kết luận](#ket-luan)
6. [Hướng dẫn sử dụng](#huong-dan)
7. [Tài liệu tham khảo](#tai-lieu-tham-khao)

<a id="chuong-1"></a>
<a id="tong-quan"></a>

## 1. Tổng quan về đồ án

### 1.1. Giới thiệu bài toán

APTOS 2019 đặt ra bài toán dự đoán mức độ bệnh võng mạc do đái tháo đường từ ảnh đáy mắt.
Mỗi ảnh được gán một trong năm nhãn, từ mức 0 đến mức 4. Các nhãn có thứ tự về mức độ bệnh,
do đó việc dự đoán sai một mức và sai nhiều mức cần được xem xét khác nhau khi đánh giá.
[Mô tả cuộc thi](https://www.kaggle.com/competitions/aptos2019-blindness-detection/overview)
là cơ sở xác định đầu vào, đầu ra và phạm vi của đồ án.

Trong đồ án này, nhóm xây dựng mô hình dự đoán trực tiếp mức độ bệnh từ một ảnh đầu vào.
Nhóm sử dụng EfficientNet-B2 đã được huấn luyện trước trên ImageNet để học đặc trưng ảnh,
sau đó thay lớp đầu ra bằng một giá trị liên tục. Giá trị này được chuyển thành nhãn 0–4
thông qua bốn ngưỡng, tương ứng với năm mức bệnh của bộ dữ liệu.

### 1.2. Lý do lựa chọn đề tài

Đề tài cho phép nhóm vận dụng kiến thức về mạng nơ-ron tích chập, học chuyển giao và hồi quy
vào một bài toán có dữ liệu ảnh thực tế. Ngoài việc huấn luyện mô hình, nhóm cần xử lý sự
chênh lệch số lượng giữa các lớp, chất lượng ảnh không đồng đều và những ảnh trùng có nhãn khác nhau.
Đây cũng là cơ sở để phân tích vì sao một chỉ số tổng hợp chưa thể phản ánh đầy đủ kết quả dự đoán.

### 1.3. Đầu vào, đầu ra và mục tiêu

| Thành phần | Mô tả |
|---|---|
| Đầu vào | Một ảnh đáy mắt RGB |
| Đầu ra của mạng | Điểm mức độ liên tục, được ký hiệu là severity_score |
| Kết quả cuối cùng | Nhãn pred_grade từ 0 đến 4 và tên mức bệnh grade_name |

Nhóm hướng đến ba mục tiêu: chuẩn bị bộ dữ liệu và cách chia tập nhất quán; xây dựng mô hình
hồi quy mức độ bệnh bằng học chuyển giao; đánh giá kết quả tổng thể và theo từng mức bệnh.
Sản phẩm hiện tại gồm notebook huấn luyện, các báo cáo thực nghiệm và hàm dự đoán cho một ảnh.

### 1.4. Phạm vi thực hiện

Đồ án sử dụng nhãn có sẵn của APTOS 2019 và đánh giá trên tập test nội bộ được tách từ phần
dữ liệu có nhãn. Nhóm chưa đánh giá trên dữ liệu bên ngoài và chưa xây dựng hệ thống phục vụ
chẩn đoán lâm sàng. No DR được hiểu là nhãn mức 0 của bộ dữ liệu.

<a id="chuong-2"></a>
<a id="du-lieu"></a>

## 2. Xây dựng bộ dữ liệu thực nghiệm

### 2.1. Nguồn dữ liệu

Repository hiện sử dụng dữ liệu gốc từ cuộc thi
[APTOS 2019 Blindness Detection trên Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
Phần dữ liệu có nhãn gồm 3.662 ảnh trong thư mục train_images và tệp train.csv với hai cột
id_code, diagnosis. Mỗi id_code tương ứng với một ảnh PNG; diagnosis là nhãn mức độ bệnh.

Cuộc thi còn cung cấp 1.928 ảnh test không có nhãn công khai. Vì vậy, nhóm tách train,
validation và test nội bộ từ 3.662 ảnh có nhãn để tính các độ đo. Các kết quả trong báo cáo
là kết quả test nội bộ, không phải điểm trên bảng xếp hạng Kaggle.

Lần chạy đã lưu kết quả sử dụng bản phân phối lại của MariaHerreroT. Khi chuyển sang bản gốc,
nhóm đã đối chiếu toàn bộ 3.662 ảnh: ID, nhãn và pixel RGB đều khớp với dữ liệu của lần chạy đó.

### 2.2. Phân bố nhãn và đặc điểm dữ liệu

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

<a id="chuong-3"></a>
<a id="huan-luyen-danh-gia"></a>

## 3. Huấn luyện và đánh giá mô hình

### 3.1. Hướng tiếp cận và lựa chọn mô hình

Quy trình dự đoán của nhóm gồm: ảnh đáy mắt → tiền xử lý → EfficientNet-B2 → điểm mức độ
liên tục → chuyển đổi theo ngưỡng → nhãn mức bệnh 0–4.

[EfficientNet](https://proceedings.mlr.press/v97/tan19a.html) là họ mạng tích chập được xây dựng
theo hướng cân bằng độ sâu, độ rộng và độ phân giải đầu vào. Nhóm chọn phiên bản B2 kết hợp
học chuyển giao để tận dụng đặc trưng đã học từ ImageNet, đồng thời phù hợp với tài nguyên GPU hiện có.

Mô hình sử dụng EfficientNet-B2 của torchvision với trọng số IMAGENET1K_V1. Phần trích xuất
đặc trưng tạo vector 1.408 chiều; lớp cuối được thay bằng Linear(1408, 1) để dự đoán một điểm liên tục.
Thông tin về kiến trúc và trọng số có trong
[tài liệu EfficientNet-B2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b2.html).

### 3.2. Biểu diễn bài toán bằng hồi quy

Các nhãn 0, 1, 2, 3, 4 có thứ tự, vì vậy nhóm dùng hồi quy để học trực tiếp một điểm mức độ.
Hàm mất mát MSE tính bình phương khoảng cách giữa điểm dự đoán và nhãn thật. Theo cách biểu diễn
này, sai số cách nhiều mức bị phạt lớn hơn sai số cách một mức.

Để giảm ảnh hưởng của mất cân bằng lớp, mỗi ảnh train được gán trọng số tỷ lệ nghịch với
căn bậc hai tần suất của lớp đó. Loss của mỗi nhóm tích lũy gradient được chuẩn hóa bằng tổng
trọng số ảnh trong nhóm. Validation và test dùng sai số không trọng số để phản ánh phân bố dữ liệu đánh giá.

Điểm đầu ra không phải xác suất và có thể nằm ngoài khoảng 0–4. Nhóm không làm tròn điểm
trước khi tính loss. Nhãn rời rạc chỉ được tạo ở bước tính các chỉ số phân loại và khi trả kết quả dự đoán.

### 3.3. Thiết lập huấn luyện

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

Checkpoint được chọn theo accuracy trên validation với ngưỡng cố định; nếu bằng nhau thì
xét macro-F1, sau đó đến QWK. Lần chạy đã lưu kết thúc sau 20 epoch và chọn checkpoint ở epoch 14.
Thiết lập cùng phiên bản thư viện được lưu trong [run_config.json](results/regression/run_config.json).

![Diễn biến huấn luyện EfficientNet-B2](results/regression/training_curves.png)

Lịch sử chi tiết nằm trong [history.csv](results/regression/history.csv).
Loss train có trọng số theo lớp, còn loss validation không có trọng số; vì vậy cần lưu ý
sự khác nhau này khi đọc và so sánh hai đường loss.

### 3.4. Chuyển điểm thành nhãn và lựa chọn ngưỡng

Trong huấn luyện, nhóm dùng bốn ngưỡng [0.5, 1.5, 2.5, 3.5] để chuyển điểm liên tục thành
năm mức bệnh. Ví dụ, điểm 2,2 được gán mức 2; điểm 3,6 được gán mức 4.
Tại đúng một ngưỡng, kết quả thuộc mức cao hơn.

Sau huấn luyện, nhóm so sánh checkpoint tốt nhất và checkpoint cuối, đồng thời thử các cách
hiệu chỉnh ngưỡng trên validation. Riêng bước hiệu chỉnh được đánh giá bằng năm fold có
gom nhóm ảnh trùng, sử dụng dự đoán ngoài fold để hạn chế việc chọn ngưỡng quá khớp với validation.
Đây là đánh giá cho bước hiệu chỉnh ngưỡng, không phải huấn luyện lại mạng trên năm fold.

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

### 3.5. Các độ đo đánh giá

Nhóm sử dụng nhiều độ đo để xem xét cả sai số điểm hồi quy lẫn nhãn mức bệnh sau khi chuyển đổi:

| Độ đo | Ý nghĩa trong đồ án |
|---|---|
| QWK | Đo mức độ đồng thuận có xét thứ tự nhãn và phạt nặng hơn với sai lệch xa; đây là độ đo của cuộc thi APTOS 2019 |
| Accuracy | Tỷ lệ ảnh được dự đoán đúng hoàn toàn mức bệnh |
| Balanced accuracy | Trung bình recall của năm lớp, giúp quan sát kết quả khi dữ liệu mất cân bằng |
| Macro-F1 | Trung bình F1 của năm lớp với mức đóng góp như nhau |
| Recall từng lớp | Tỷ lệ nhận diện đúng trong số ảnh thật sự thuộc mức bệnh đó |
| RMSE và MAE điểm liên tục | Sai số giữa điểm hồi quy và nhãn gốc |
| Tỷ lệ lệch tối đa một mức | Tỷ lệ ảnh có nhãn dự đoán cách nhãn thật không quá một mức |

QWK là độ đo đánh giá của [cuộc thi APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/overview/evaluation).
Trong triển khai hiện tại, tiêu chí chọn checkpoint vẫn là accuracy validation như mô tả ở mục 3.3.
Nhóm khóa checkpoint và ngưỡng bằng validation trước khi đánh giá test; test không tham gia lựa chọn hai thành phần này.

### 3.6. Kết quả thực nghiệm

Các chỉ số dưới đây lấy từ lần chạy đã lưu, đánh giá trên 733 ảnh test nội bộ của manifest.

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

| Mức bệnh | Số ảnh test | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| 0 — No DR | 361 | 1,0000 | 0,9889 | 0,9944 |
| 1 — Mild | 74 | 0,6406 | 0,5541 | 0,5942 |
| 2 — Moderate | 200 | 0,7165 | 0,6950 | 0,7056 |
| 3 — Severe | 39 | 0,2738 | 0,5897 | 0,3740 |
| 4 — Proliferative DR | 59 | 0,7353 | 0,4237 | 0,5376 |

![Đánh giá trên tập test EfficientNet-B2](results/regression/test_evaluation.png)

Các bảng số liệu đầy đủ gồm [chỉ số tổng hợp](results/regression/test_regression_metrics.csv),
[classification report](results/regression/classification_report.csv),
[ma trận nhầm lẫn](results/regression/confusion_matrix.csv) và
[dự đoán từng ảnh](results/regression/test_regression_predictions.csv).

### 3.7. Nhận xét và phân tích lỗi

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

<a id="ung-dung"></a>

## 4. Ứng dụng và hướng phát triển

### 4.1. Chức năng đã thực hiện

Notebook hỗ trợ dự đoán cho một ảnh đáy mắt sau khi nạp checkpoint và ngưỡng đã chọn.
Ảnh được tiền xử lý theo cùng quy trình với tập test, sau đó mô hình trả về điểm liên tục,
nhãn mức bệnh và tên mức bệnh.

```python
predict_grade_image(r"D:\Datasets\anh_day_mat.png")
```

Trong kết quả trả về, severity_score là điểm hồi quy, pred_grade là mức 0–4 và grade_name
là tên tương ứng. Điểm hồi quy không được diễn giải thành phần trăm độ tin cậy.
Đây là chức năng demo trong notebook; repository hiện chưa có giao diện web hoặc ứng dụng di động.

### 4.2. Hướng phát triển ứng dụng

Nhóm có thể xây dựng giao diện cho phép chọn ảnh, xem ảnh đầu vào và nhận kết quả dự đoán
mức bệnh. Giao diện nên thể hiện rõ ảnh đang được phân tích và tên mức bệnh, đồng thời
hỗ trợ xem lại những trường hợp dự đoán sai để phục vụ phân tích mô hình.
Việc sử dụng trong thực tế cần được đánh giá thêm trên dữ liệu độc lập và có chuyên môn phù hợp.

### 4.3. Hướng cải tiến dữ liệu và mô hình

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

Các nội dung trên là hướng phát triển, chưa được tính là kết quả đã hoàn thành của đồ án.

<a id="chuong-5"></a>
<a id="ket-luan"></a>

## 5. Kết luận

Nhóm đã xây dựng quy trình chuẩn bị dữ liệu, huấn luyện và đánh giá mô hình hồi quy mức độ
bệnh võng mạc bằng EfficientNet-B2. Trên tập test nội bộ gồm 733 ảnh, lần chạy đã lưu đạt
QWK 0,9109 và accuracy 79,81%. Notebook cũng hỗ trợ dự đoán cho một ảnh và lưu lại cấu hình,
lịch sử huấn luyện cùng kết quả từng ảnh để phục vụ đối chiếu.

Hạn chế chính là khả năng phân biệt các mức bệnh chưa đồng đều, đặc biệt ở những lớp ít mẫu.
Kết quả mới được ghi nhận trên một manifest và một seed, chưa có kiểm chứng trên dữ liệu ngoài.
Từ những hạn chế này, nhóm xác định hướng tiếp theo là cải thiện dữ liệu, phân tích lỗi theo lớp
và thực hiện thêm thí nghiệm trước khi mở rộng thành ứng dụng.

<a id="huong-dan"></a>

## 6. Hướng dẫn sử dụng

### 6.1. Cấu trúc repository

```text
CS114_APTOS2019/
├── APTOS2019_Severity_Regression.ipynb
├── README.md
├── requirements.txt
├── assets/
│   └── uit-logo.png
├── results/
│   ├── split_manifest.csv
│   └── regression/
├── config.local.json
└── artifacts/
```

Dữ liệu ảnh, môi trường Python, config.local.json và checkpoint trong artifacts được bỏ qua
bằng .gitignore. Khi chỉ tải mã nguồn từ GitHub, cần chuẩn bị dữ liệu và huấn luyện mô hình,
hoặc bổ sung checkpoint cùng các tệp cấu hình của một lần chạy đã có.

### 6.2. Cài đặt môi trường

Notebook sử dụng Python và PyTorch có hỗ trợ GPU CUDA. Môi trường của lần chạy đã lưu là
PyTorch 2.14.1+cu130 và torchvision 0.29.1+cu130 trên RTX 3050 Laptop GPU.
Tại thư mục gốc của repository trên Windows, chạy:

```powershell
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& ".\.venv\Scripts\python.exe" -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name())"
```

### 6.3. Chuẩn bị dữ liệu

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

### 6.4. Chạy notebook và dự đoán ảnh

1. Mở APTOS2019_Severity_Regression.ipynb và chọn kernel của môi trường .venv.
2. Trong ô cấu hình, đặt RUN_MODE = 'train' nếu muốn huấn luyện một lần chạy mới.
   Mặc định RUN_MODE = 'load' dùng để nạp lần chạy đã được chỉ định bằng COMPLETED_RUN.
3. Chạy lần lượt các ô để đọc dữ liệu, lấy manifest, chuẩn bị ảnh và huấn luyện hoặc nạp mô hình.
4. Xem kết quả đánh giá trong notebook và gọi predict_grade_image với đường dẫn ảnh cần dự đoán.

Mỗi lần huấn luyện được lưu trong artifacts/efficientnet_b2_regression_seed42_&lt;thời gian&gt;/.
Lần huấn luyện đầu cần kết nối Internet để tải trọng số ImageNet.
Với cấu hình mặc định, batch size là 8 và tích lũy gradient là 2 bước. Nếu thiếu VRAM,
có thể giảm batch size xuống 4 và tăng tích lũy lên 4. MAX_TRAIN_MINUTES giới hạn thời gian huấn luyện.

<a id="tai-lieu-tham-khao"></a>

## 7. Tài liệu tham khảo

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
