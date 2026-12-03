# CS114 — Phân loại bệnh võng mạc do đái tháo đường

Dự án gồm hai notebook dùng chung dữ liệu và manifest: **phát hiện No DR/DR** và **phân độ 0–4**.
Nhánh phân độ so sánh Softmax năm lớp với ordinal cumulative trên ResNet18.
Hai nhánh đã hoàn tất thực nghiệm hai epoch trên CPU, seed 42, với cùng **733 ảnh test nội bộ**.
Nhánh phân độ gồm **ResNet18 + Softmax** và **ResNet18 + ordinal**; Softmax đạt accuracy **71,08%**.
Ở nhiệm vụ nhị phân, mô hình đạt **accuracy 96,86%**,
**recall 98,39%**, **F1 96,95%** và **ROC-AUC 0,9941** tại ngưỡng được chọn trên validation.

## Dữ liệu và giao thức

Dùng [MariaHerreroT/APTOS2019](https://www.kaggle.com/datasets/mariaherrerot/aptos2019),
bản phân phối của [cuộc thi APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
Gộp 2.930 ảnh train, 366 ảnh validation và 366 ảnh test có nhãn thành 3.662 ảnh, sau đó chia lại theo giao thức của nhóm.
Tập test 366 ảnh này khác tập test công khai 1.928 ảnh không có nhãn đi kèm của cuộc thi.

- **Nhãn:** nhị phân dùng `diagnosis = 0 → No DR`, `diagnosis = 1–4 → DR`; phân độ giữ nguyên năm mức `diagnosis = 0–4`.
- **Chia tập:** stratify theo năm nhãn gốc bằng `StratifiedGroupKFold`, seed 42; ảnh trùng pixel giữ cùng tập.
- **Tiền xử lý:** cắt viền đen, đệm vuông, resize 224×224, chuẩn hóa ImageNet; lật ngang và xoay ±15° chỉ trên train.
- **Huấn luyện nhị phân:** AdamW, `BCEWithLogitsLoss`; epoch đầu học lớp cuối, epoch thứ hai fine-tune toàn mạng.
- **Lựa chọn:** nhị phân chọn checkpoint theo validation ROC-AUC, ngưỡng theo validation F1; phân độ chọn checkpoint và mô hình theo validation QWK. Test dùng cho đánh giá cuối.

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

## Kết quả nhị phân đã công bố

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

## Kết quả phân độ năm mức

Hai mô hình ResNet18 pretrained ImageNet dự đoán trực tiếp năm mức 0–4 trên cùng manifest.
AdamW, learning rate `1e-4`, weight decay `1e-4`, batch 16, ảnh 224×224, hai epoch.
Softmax dùng CrossEntropy có trọng số lớp; ordinal dùng BCE với nhãn tích lũy và `pos_weight` từ train.
Ordinal có bốn ngưỡng tăng dần và giải mã bằng số logit ≥ 0.

| Phương pháp | Accuracy | Balanced accuracy | Macro-F1 | QWK | MAE | Lệch ≤ 1 grade |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 + Softmax | **71,08%** | **62,17%** | **55,52%** | 0,8170 | **0,3929** | **91,81%** |
| ResNet18 + ordinal | 65,76% | 47,88% | 45,13% | **0,8231** | 0,4707 | 88,27% |

**Softmax được chọn cho suy luận theo QWK validation**: 0,8398 so với ordinal 0,8197.
Checkpoint tốt nhất là epoch 1 cho Softmax và epoch 2 cho ordinal.
Test QWK của ordinal nhỉnh hơn trong lần chạy này; kết quả đó không được dùng để đổi lựa chọn từ validation.
Thời gian huấn luyện được ghi trong log: khoảng 26,3 phút cho Softmax và 19,7 phút cho ordinal,
chưa gồm toàn bộ bước kiểm tra dữ liệu.

Softmax phân loại đúng 521/733 ảnh, ordinal đúng 482/733 ảnh. Recall mức 2 lần lượt là 32,00% và 32,50%;
ordinal nhầm 31/39 ảnh mức 3 thành mức 4. Kết quả cho thấy còn hạn chế phân biệt mức độ bệnh.
Hai accuracy phân độ này đo đúng năm mức, khác nhiệm vụ No DR/DR.

Xem [chỉ số test](results/grading/test_grade_metrics.csv),
[dự đoán từng ảnh](results/grading/test_grade_predictions.csv),
[cấu hình](results/grading/run_config.json),
[lựa chọn từ validation](results/grading/model_selection.json),
[lịch sử Softmax](results/grading/softmax/history.csv)
và [lịch sử ordinal](results/grading/ordinal/history.csv).
Báo cáo theo lớp và ma trận nhầm lẫn dạng CSV nằm trong hai thư mục `results/grading/softmax/` và `ordinal/`.

![Loss và validation QWK của hai mô hình phân độ](results/grading/training_curves.png)

![Ma trận nhầm lẫn năm mức trên test nội bộ](results/grading/test_confusion_matrices.png)

## Chạy nhánh phân độ độc lập

Mở [APTOS2019_Ordinal_Classification.ipynb](APTOS2019_Ordinal_Classification.ipynb),
chọn cùng kernel `.venv` và chạy các ô từ đầu đến cuối. Notebook chỉ chuẩn bị dữ liệu
và huấn luyện hai mô hình phân độ; không huấn luyện lại nhánh nhị phân.
Không cần cài thêm thư viện ngoài `requirements.txt` hiện có.

- **Dữ liệu:** đọc đúng `results/split_manifest.csv`, giữ nguyên nhãn `diagnosis` 0–4.
- **Softmax:** năm đầu ra, CrossEntropy có trọng số lớp tính từ train.
- **Ordinal:** bốn logit tích lũy với ngưỡng tăng dần, BCE có `pos_weight` từ train;
  giải mã bằng số logit ≥ 0. Điểm sigmoid chưa được hiệu chỉnh xác suất.
- **Huấn luyện:** `GRADE_EPOCHS = 2` đặt riêng, AdamW `lr=1e-4`, fine-tune toàn mạng;
  seed và generator được đặt lại cho mỗi mô hình. Hai epoch là cấu hình khởi đầu trên CPU.
- **Lựa chọn:** checkpoint và mô hình suy luận theo QWK validation; test dùng cho đánh giá cuối.
- **Lưu trữ:** mỗi lần chạy tạo `artifacts/resnet18_grade_seed42_<thời gian>/`,
  gồm `softmax/` và `ordinal/` cho checkpoint, lịch sử và báo cáo theo lớp.

Thư mục thực nghiệm mới chứa `test_grade_metrics.csv`, `test_grade_predictions.csv`,
`training_curves.png`, `test_confusion_matrices.png`, `run_config.json` và `model_selection.json`.
Báo cáo gồm accuracy, balanced accuracy, macro-F1, QWK, MAE và tỷ lệ lệch tối đa một grade.
`predict_grade_image` dùng mô hình được chọn trên validation để suy luận ảnh đơn.

Nếu có bảng dự đoán nhị phân đã công bố, notebook xác minh ID/nhãn/nhóm ảnh rồi tạo
`test_joint_predictions.csv` để đối chiếu hai nhánh. Hai mô hình phân độ hiện dự đoán **0–4 độc lập**;
bảng ghép chưa phải kết quả của một chuỗi hai bước. Không tự gán ảnh nhị phân dương tính
thành grade 1 khi mô hình phân độ trả grade 0.

Bộ kết quả phân độ đã xác minh được lưu ở `results/grading/`; các lần chạy mới chỉ ghi vào `artifacts/`.
Thay đổi siêu tham số/quy tắc giải mã chỉ dựa trên validation trước khi đánh giá test cuối.

## Các file cần sử dụng

```text
CS114 project/
├── APTOS2019_Binary_Classification.ipynb   # Phát hiện No DR/DR
├── APTOS2019_Ordinal_Classification.ipynb  # Softmax và ordinal, grade 0–4
├── README.md
├── requirements.txt
├── results/                              # Kết quả binary, manifest và grading/ đã công bố
├── config.local.json                     # Cấu hình riêng, không đưa lên Git
├── artifacts/                            # Checkpoint/kết quả chạy local, không đưa lên Git
└── .venv/                                # Môi trường Python, không đưa lên Git
```

Nhánh phân độ dùng [results/split_manifest.csv](results/split_manifest.csv) và ghép dự đoán bằng `id_code`.
Nếu xây dựng hệ thống hai bước, cần đánh giá trên toàn bộ test, kể cả ảnh bị nhánh phát hiện bỏ sót.
Dataset, môi trường Python, cấu hình local và checkpoint đã được loại khỏi Git bằng `.gitignore`.

## Kiểm tra và giới hạn

Đã đối chiếu manifest 3.662 ID, tính lại các chỉ số nhị phân và phân độ từ 733 dự đoán test,
so khớp báo cáo theo lớp và ma trận nhầm lẫn. Với nhánh phân độ, đã nạp lại hai checkpoint và
đối chiếu dự đoán trên năm ảnh thật với CSV đã lưu. Mã huấn luyện và chỉ số thực nghiệm được giữ nguyên khi chuẩn hóa tài liệu.

Có 3.534 nhóm pixel duy nhất, tương ứng 128 bản ảnh trùng thêm; không có nhóm trùng pixel xuất hiện ở nhiều tập.
Có 30 nhóm mâu thuẫn nhãn mức độ, trong đó bốn nhóm mâu thuẫn nhãn nhị phân; nhãn nguồn được giữ nguyên.
Cách nhóm chưa bao phủ ảnh gần trùng hoặc quan hệ bệnh nhân. Kết quả thuộc một seed, một lần chạy hai epoch và test nội bộ;
chưa có kiểm định trên dữ liệu ngoài hoặc kiểm định lâm sàng. Điểm sigmoid chưa được hiệu chỉnh xác suất.
