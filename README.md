# CS114 — Phân loại bệnh võng mạc do đái tháo đường

Phân loại ảnh đáy mắt thành **No DR** và **DR** bằng ResNet18 pretrained trên ImageNet.
Thực nghiệm gồm hai epoch trên CPU, seed 42. Trên 733 ảnh test nội bộ, mô hình đạt **accuracy 96,86%**,
**recall 98,39%**, **F1 96,95%** và **ROC-AUC 0,9941** tại ngưỡng được chọn trên validation.

## Dữ liệu và giao thức

Dùng [MariaHerreroT/APTOS2019](https://www.kaggle.com/datasets/mariaherrerot/aptos2019),
bản phân phối của [cuộc thi APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
Gộp 2.930 ảnh train, 366 ảnh validation và 366 ảnh test có nhãn thành 3.662 ảnh, sau đó chia lại theo giao thức của nhóm.
Tập test 366 ảnh này khác tập test công khai 1.928 ảnh không có nhãn đi kèm của cuộc thi.

- **Nhãn:** `diagnosis = 0 → No DR`; `diagnosis = 1–4 → DR`. Giữ nhãn gốc để dùng cho nhánh phân độ.
- **Chia tập:** stratify theo năm nhãn gốc bằng `StratifiedGroupKFold`, seed 42; ảnh trùng pixel giữ cùng tập.
- **Tiền xử lý:** cắt viền đen, đệm vuông, resize 224×224, chuẩn hóa ImageNet; lật ngang và xoay ±15° chỉ trên train.
- **Huấn luyện:** AdamW, `BCEWithLogitsLoss`; epoch đầu học lớp cuối, epoch thứ hai fine-tune toàn mạng.
- **Lựa chọn:** checkpoint theo validation ROC-AUC, ngưỡng theo validation F1; test dùng cho đánh giá cuối.

| Tập | No DR | DR | Tổng |
|---|---:|---:|---:|
| Train | 1.083 | 1.114 | 2.197 |
| Validation | 361 | 371 | 732 |
| Test | 361 | 372 | 733 |

## Cài đặt và chạy

Môi trường đã sử dụng: **Windows, Python 3.13.17, PyTorch CPU**. Chạy tại thư mục gốc dự án:

```powershell
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

Tạo file `config.local.json` tại thư mục gốc, thay đường dẫn minh họa bằng đường dẫn dữ liệu trên máy:

```json
{
  "data_dir": "D:/Datasets/APTOS 2019"
}
```

Dùng `/` trong JSON để hỗ trợ đường dẫn Windows có dấu cách mà không cần escape `\`.
File cấu hình local được Git bỏ qua. Có thể đặt biến môi trường `APTOS_DATA_DIR` thay thế.
Thư mục dữ liệu phải chứa ba CSV `train_1.csv`, `valid.csv`, `test.csv` và các thư mục ảnh tương ứng.
Bộ đọc hỗ trợ ảnh ở `train_images/*.png` hoặc `train_images/train_images/*.png`, tương tự với `val_images` và `test_images`.

Mở [APTOS2019_Binary_Classification.ipynb](APTOS2019_Binary_Classification.ipynb) trong Antigravity/Jupyter,
chọn kernel `.venv` rồi chạy các ô theo thứ tự. Lần đầu cần Internet để tải trọng số ImageNet.
Dùng manifest đã lưu để tái sử dụng đúng cách chia. Đổi `RUN_NAME` trong ô cấu hình khi tạo thực nghiệm mới.
Kết quả chạy mới lưu tại `artifacts/<RUN_NAME>/`; `results/` giữ bộ kết quả đã công bố.
Hàm `predict_image` ở phần 9 dùng mô hình và ngưỡng đang nạp trong kernel.

## Kết quả

Checkpoint được chọn ở **epoch 2**; ngưỡng validation là **0.12279295921325684**.

| Phương pháp | Accuracy | Recall | Specificity | F1 (DR) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dự đoán lớp phổ biến | 50,75% | 100,00% | 0,00% | 0,6733 | 0,5000 |
| ResNet18, ngưỡng 0,5 | 96,45% | 95,16% | 97,78% | 0,9646 | 0,9941 |
| ResNet18, ngưỡng validation | **96,86%** | **98,39%** | **95,29%** | **0,9695** | **0,9941** |

Tại ngưỡng validation: **TN=344, FP=17, FN=6, TP=366**. Precision nhóm DR là **95,56%**; AP là **0,9942**.
Sáu ảnh bệnh bị bỏ sót gồm một ảnh mức nhẹ và năm ảnh mức trung bình.
Xem [bảng chỉ số](results/test_metrics.csv), [dự đoán test](results/test_predictions.csv)
và [cấu hình thực nghiệm](results/run_config.json).

![Loss và validation ROC-AUC](results/training_curves.png)

![Ma trận nhầm lẫn và các đường đánh giá test](results/test_evaluation.png)

## Các file cần sử dụng

```text
CS114 project/
├── APTOS2019_Binary_Classification.ipynb   # Notebook chính
├── README.md
├── requirements.txt
├── results/                              # Kết quả và manifest dùng chung
├── config.local.json                     # Cấu hình riêng, không đưa lên Git
├── artifacts/                            # Checkpoint/kết quả chạy local, không đưa lên Git
└── .venv/                                # Môi trường Python, không đưa lên Git
```

Nhánh phân độ dùng [results/split_manifest.csv](results/split_manifest.csv) và ghép dự đoán bằng `id_code`.
Nếu xây dựng hệ thống hai bước, cần đánh giá trên toàn bộ test, kể cả ảnh bị nhánh phát hiện bỏ sót.
Dataset, môi trường Python, cấu hình local và checkpoint đã được loại khỏi Git bằng `.gitignore`.

## Kiểm tra và giới hạn

Đã đối chiếu manifest 3.662 ID, tính lại các chỉ số từ 733 dự đoán test, kiểm tra nạp checkpoint,
cú pháp notebook và luồng chạy trên ảnh nhân tạo. Cấu hình và chỉ số thực nghiệm được giữ nguyên khi chuẩn hóa repository.

Có 3.534 nhóm pixel duy nhất, tương ứng 128 bản ảnh trùng thêm; không có nhóm trùng pixel xuất hiện ở nhiều tập.
Có 30 nhóm mâu thuẫn nhãn mức độ, trong đó bốn nhóm mâu thuẫn nhãn nhị phân; nhãn nguồn được giữ nguyên.
Cách nhóm chưa bao phủ ảnh gần trùng hoặc quan hệ bệnh nhân. Kết quả thuộc một seed, một lần chạy hai epoch và test nội bộ;
chưa có kiểm định trên dữ liệu ngoài hoặc kiểm định lâm sàng. Điểm sigmoid chưa được hiệu chỉnh xác suất.
