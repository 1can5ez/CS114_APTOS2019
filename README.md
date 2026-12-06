# CS114 - Hồi quy mức độ bệnh võng mạc do đái tháo đường trên APTOS 2019

Đồ án môn Máy học - CS114 sử dụng EfficientNet-B2 với một đầu ra liên tục để hồi quy mức độ bệnh từ ảnh đáy mắt.
Mô hình học bằng MSE, sau đó chuyển điểm liên tục thành mức bệnh 0–4 qua bốn ngưỡng cố định.
Đầu ra cuối là nhãn mức độ; phương pháp học của nhánh này là hồi quy.

## Mục lục

1. [Giới thiệu đề tài](#chuong-1)
2. [Lựa chọn dữ liệu](#chuong-2)
3. [Phương pháp giải quyết bài toán](#chuong-3)
4. [Triển khai và đánh giá](#chuong-4)
5. [Kết luận và hướng phát triển](#chuong-5)
6. [Hướng dẫn chạy](#huong-dan)
7. [Tài liệu tham khảo](#tai-lieu-tham-khao)

<a id="chuong-1"></a>

## Chương 1. Giới thiệu đề tài

### 1.1. Bài toán và động lực

Bài toán nhận ảnh đáy mắt RGB và dự đoán mức độ bệnh võng mạc do đái tháo đường.
Khó khăn chính gồm mất cân bằng lớp, chất lượng ảnh không đồng đều, các mức bệnh liền kề
khó phân biệt, ảnh trùng và những nhóm ảnh có nhãn mâu thuẫn.

### 1.2. Mục tiêu và phạm vi

- Xây dựng quy trình đọc, kiểm tra, chia tập và tiền xử lý dữ liệu có thể tái sử dụng.
- Học điểm mức độ liên tục bằng EfficientNet-B2, chuyển điểm thành mức bệnh theo ngưỡng đã xác định.
- Đánh giá bằng nhiều độ đo, phân tích lỗi theo từng mức bệnh và hỗ trợ suy luận ảnh đơn.

Đây là thực nghiệm học tập, chưa có đánh giá trên dữ liệu ngoài hoặc kiểm định lâm sàng.
`No DR` là nhãn của bộ dữ liệu, không xác nhận mắt hoàn toàn khỏe mạnh.

<a id="chuong-2"></a>

## Chương 2. Lựa chọn dữ liệu

### 2.1. Nguồn và quy mô

Dữ liệu có nguồn gốc từ [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
Bản phân phối đang sử dụng là [MariaHerreroT/APTOS2019](https://www.kaggle.com/datasets/mariaherrerot/aptos2019),
gồm 2.930 ảnh train, 366 ảnh validation và 366 ảnh test có nhãn. Nhóm gộp 3.662 ảnh có nhãn
trước khi áp dụng manifest thực nghiệm riêng.

Tập test nội bộ khác 1.928 ảnh test không có nhãn công khai của cuộc thi gốc.
Các chỉ số thực nghiệm là kết quả trên tập test nội bộ, không phải điểm Kaggle leaderboard.

### 2.2. Phân bố nhãn

| Nhãn | Mức độ | Số ảnh |
|---:|---|---:|
| 0 | No DR | 1.805 |
| 1 | Mild | 370 |
| 2 | Moderate | 999 |
| 3 | Severe | 193 |
| 4 | Proliferative DR | 295 |
| **Tổng** | | **3.662** |

Năm lớp có phân bố mất cân bằng.

### 2.3. Chất lượng dữ liệu và ảnh trùng

Kiểm tra SHA-256 từ kích thước và pixel RGB ghi nhận 3.534 nhóm ảnh duy nhất, tương ứng
128 bản ảnh trùng thêm. Có 30 nhóm gồm 62 ảnh mâu thuẫn nhãn mức độ.
Giữ nguyên nhãn gốc và đặt ảnh cùng nhóm trùng pixel vào cùng một tập.
Nhóm theo pixel chưa bao phủ mọi ảnh gần trùng hoặc quan hệ bệnh nhân.

<a id="chuong-3"></a>

## Chương 3. Phương pháp giải quyết bài toán

### 3.1. Tổng quan

Ảnh đáy mắt → tiền xử lý → EfficientNet-B2 → điểm mức độ liên tục → ngưỡng → mức bệnh 0–4.

### 3.2. EfficientNet-B2 hồi quy mức độ

Dùng `torchvision.models.efficientnet_b2` với trọng số `EfficientNet_B2_Weights.IMAGENET1K_V1`.
Backbone tạo vector 1.408 đặc trưng, lớp cuối là `Linear(1408, 1)`.
Mô hình học bằng MSE có trọng số căn bậc hai nghịch tần suất nhãn trong train;
loss của mỗi nhóm tích lũy gradient được chia cho tổng trọng số ảnh trong nhóm đó.
Validation và test dùng sai số không trọng số.

Đầu ra tuyến tính có thể nằm ngoài khoảng 0–4 và không phải xác suất.
Không làm tròn đầu ra trong quá trình tính loss.

### 3.3. Chuyển điểm thành mức bệnh

Ngưỡng `[0.5, 1.5, 2.5, 3.5]` dùng khi chọn checkpoint trong huấn luyện.
Sau đó, so sánh checkpoint tốt nhất và checkpoint cuối bằng bước hiệu chỉnh ngưỡng trên validation.
Các phương án gồm ngưỡng cố định, dịch đồng loạt bốn ngưỡng và khớp bốn ngưỡng có thứ tự.

Bước hiệu chỉnh dùng 5 fold validation, group theo hash ảnh. Chỉ nhận phương án tăng accuracy
ít nhất 0,5 điểm phần trăm, không giảm macro-F1, không giảm QWK quá 0,02 và không giảm recall
của mức 1 hoặc mức 4 trên dự đoán out-of-fold. Đây là cross-validation cho ngưỡng.

Ngưỡng đã chọn: `[0.5, 1.5, 2.5, 3.5]`; phương pháp `fixed`.
Tại đúng ngưỡng, chọn mức cao hơn. Checkpoint và ngưỡng được khóa bằng validation trước khi đánh giá test.

<a id="chuong-4"></a>

## Chương 4. Triển khai và đánh giá

### 4.1. Tiền xử lý

Cắt viền tối theo ngưỡng 7, đệm vuông, resize 288×288 và chuẩn hóa ImageNet:
mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
Nếu vùng cắt có chiều rộng hoặc cao nhỏ hơn 30% ảnh gốc thì giữ ảnh ban đầu.
Train dùng lật ngang/dọc, xoay bilinear ±15° và thay đổi nhẹ độ sáng/tương phản.
Validation, test và suy luận dùng biến đổi xác định. Cache PNG cho train/validation được xác minh bằng hash ảnh gốc.

### 4.2. Chia tập thực nghiệm

[Manifest](results/split_manifest.csv) được tạo bằng StratifiedGroupKFold, stratify theo năm nhãn,
group theo hash pixel và seed 42. Một bước chia năm fold lấy test, rồi chia bốn fold trên phần còn lại lấy validation.
Đây là một cách chia xấp xỉ 60/20/20, không phải đánh giá cross-validation trên toàn bộ fold.

| Tập | Mức 0 | Mức 1 | Mức 2 | Mức 3 | Mức 4 | Tổng |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1.083 | 222 | 599 | 116 | 177 | **2.197** |
| Validation | 361 | 74 | 200 | 38 | 59 | **732** |
| Test | 361 | 74 | 200 | 39 | 59 | **733** |

SHA-256 manifest: `3d42706916423519a0298725fbefea5f8548d4bc9d7ad8276df772eab2a7a2a1`.
Notebook xác minh ID, nhãn và nhóm pixel trước khi sử dụng.

### 4.3. Thiết lập huấn luyện GPU

| Thiết lập | Hồi quy mức độ |
|---|---|
| Backbone | EfficientNet-B2, ImageNet V1 |
| Đầu ra | `Linear(1408, 1)` |
| Kích thước ảnh | 288×288 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| Batch / tích lũy gradient | 8 / 2, tương đương tối đa 16 ảnh mỗi bước cập nhật |
| Mixed precision | FP16 autocast + GradScaler; MSE tính bằng FP32 |
| Warmup | Hai epoch chỉ học classifier, learning rate `1e-3` |
| Fine-tune | Backbone `1e-4`, classifier `3e-4` |
| Optimizer | AdamW, weight decay `1e-4` |
| BatchNorm | Giữ running statistics; học tham số affine khi mở backbone |
| Scheduler | ReduceLROnPlateau, factor 0,5, patience 2 |
| Early stopping | Patience 6 trong giai đoạn fine-tune |
| Giới hạn | 30 epoch hoặc khoảng 60 phút train |
| Chọn checkpoint | Validation accuracy; hòa điểm xét macro-F1 rồi QWK |

Thực tế đã chạy 20 epoch, checkpoint cuối được chọn ở epoch 14.
Peak VRAM cấp phát trong các epoch: 990 MiB.
Lịch sử, phiên bản thư viện và thiết lập đầy đủ được lưu cùng run.

### 4.4. Độ đo và lựa chọn

- Trước ngưỡng: MSE, RMSE và MAE giữa điểm liên tục với nhãn gốc.
- Sau ngưỡng: accuracy, balanced accuracy, macro-F1, QWK, MAE theo grade, tỷ lệ lệch tối đa
  một grade, classification report và confusion matrix năm lớp.

MAE của điểm liên tục và MAE theo grade là hai đại lượng khác nhau, cần đọc đúng tên cột trong báo cáo.
Checkpoint hồi quy được chọn bằng accuracy validation với ngưỡng cố định, hòa điểm xét macro-F1 và QWK.
Bước hiệu chỉnh ngưỡng được đánh giá riêng bằng validation. Loss dùng để học vẫn là MSE.

Không dùng test để chọn checkpoint, loss hoặc ngưỡng.

### 4.5. Kết quả test

| Chỉ số | EfficientNet-B2 |
|---|---:|
| Accuracy | 79.81% |
| Balanced accuracy | 65.03% |
| Macro-F1 | 0.6412 |
| QWK | 0.9109 |
| RMSE điểm liên tục | 0.5175 |
| MAE điểm liên tục | 0.2801 |
| Lệch tối đa một grade | 97.41% |

Đánh giá trên 733 ảnh test của manifest thực nghiệm. Checkpoint và ngưỡng được chọn bằng validation.

| Grade thật | Số ảnh | Recall B2 |
|---:|---:|---:|
| 0 | 361 | 98.89% |
| 1 | 74 | 55.41% |
| 2 | 200 | 69.50% |
| 3 | 39 | 58.97% |
| 4 | 59 | 42.37% |

![Đánh giá test EfficientNet-B2](results/regression/test_evaluation.png)

Minh chứng: [chỉ số](results/regression/test_regression_metrics.csv),
[dự đoán từng ảnh](results/regression/test_regression_predictions.csv),
[cấu hình](results/regression/run_config.json), [lựa chọn trên validation](results/regression/selection.json).

### 4.6. Suy luận ảnh đơn

Ở chế độ load, notebook nạp checkpoint và báo cáo của run đã chọn:

```python
predict_grade_image(r"D:\Datasets\anh_day_mat.png")
```

Hàm trả `severity_score`, `pred_grade` và `grade_name`. Khi đổi kernel, nạp lại checkpoint hồi quy đã chọn.

<a id="chuong-5"></a>

## Chương 5. Kết luận và hướng phát triển

Đã xây dựng quy trình hồi quy mức độ bệnh bằng EfficientNet-B2 và huấn luyện trên GPU.
Trên test nội bộ, mô hình đạt accuracy 79.81% và QWK 0.9109.
Kết quả được lưu cùng cấu hình, lịch sử, checkpoint và dự đoán từng ảnh để tái lập và kiểm tra kết quả.

Hạn chế gồm mất cân bằng lớp, nhãn mâu thuẫn, một lần chia và một seed, chưa đánh giá trên dữ liệu ngoài.
Hướng tiếp theo là phân tích lỗi từng mức bệnh, kiểm tra nhiều seed, thử tiền xử lý Ben Graham và xây dựng giao diện demo.

<a id="huong-dan"></a>

## Hướng dẫn chạy

```text
CS114_APTOS2019/
├── APTOS2019_Severity_Regression.ipynb
├── README.md
├── requirements.txt
├── results/
│   ├── split_manifest.csv
│   └── regression/
├── config.local.json
└── artifacts/
```

Notebook hồi quy dùng EfficientNet-B2 trên GPU CUDA.
Môi trường `.venv` trên máy hiện tại đã được cài và kiểm tra với RTX 3050 4 GB.

Để tạo môi trường mới trên Windows, chạy tại thư mục gốc:

```powershell
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& ".\.venv\Scripts\python.exe" -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name())"
```

Tạo `config.local.json` hoặc đặt biến môi trường `APTOS_DATA_DIR`:

```json
{"data_dir": "D:/Datasets/APTOS 2019"}
```

Hỗ trợ `train.csv` + `train_images/`, hoặc `train_1.csv`, `valid.csv`, `test.csv` có nhãn và các thư mục
`train_images/`, `val_images/`, `test_images/`. Ảnh có thể lồng thêm một thư mục cùng tên.

Mở dự án, chọn kernel `.venv` và chạy notebook theo thứ tự.
Mặc định `RUN_MODE = 'load'` nạp checkpoint đã chọn trong `COMPLETED_RUN`.
Với bản chỉ có mã nguồn, đổi `RUN_MODE = 'train'` để huấn luyện một run mới.
Mỗi run nằm trong `artifacts/efficientnet_b2_regression_seed42_<thời gian>/`.
Lần train đầu cần Internet để tải trọng số ImageNet của B2.

Thiết lập mặc định: ảnh 288×288, batch 8, tích lũy 2 bước. Nếu thiếu VRAM, giảm batch xuống 4
và tăng tích lũy lên 4. `MAX_TRAIN_MINUTES` giới hạn thời gian huấn luyện.
Nếu báo chưa nhận CUDA, kiểm tra đúng Python trong `.venv` và khởi động lại kernel sau khi cài thư viện.

Sau khi nạp model, dùng `predict_grade_image(duong_dan_anh)` để suy luận ảnh đơn.
Dữ liệu ảnh, môi trường, cấu hình local và checkpoint được bỏ qua bằng `.gitignore`.

<a id="tai-lieu-tham-khao"></a>

## Tài liệu tham khảo

1. [APTOS 2019 - cuộc thi và dữ liệu gốc](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
2. [MariaHerreroT/APTOS2019 - bản phân phối dữ liệu](https://www.kaggle.com/datasets/mariaherrerot/aptos2019).
3. [Torchvision - EfficientNet-B2 và trọng số ImageNet](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b2.html).
4. [PyTorch - Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).
5. [PyTorch - MSELoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.MSELoss.html).

6. [PyTorch - Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/notes/amp_examples.html).
