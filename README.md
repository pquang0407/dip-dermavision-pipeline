# DermaVision — Classical Digital Image Processing Pipeline (Nhóm 2)

**Tăng cường ảnh soi da (Dermoscopy) & Tách biên tổn thương da — Chuỗi xử lý ảnh khép kín 7 Module (White-box NumPy)**

![Python](https://img.shields.io/badge/Python-3.10%2B-1D3557?style=flat-square)
![WhiteBox](https://img.shields.io/badge/Core-Pure%20NumPy%20White--box-0B7A75?style=flat-square)
![Dataset](https://img.shields.io/badge/Data-ISIC%20Dermoscopy%20(5%20Raw%20%2B%20Ref)-2A9D8F?style=flat-square)
![Progress](https://img.shields.io/badge/Progress-Module%202%20Completed-1D3557?style=flat-square)

---

## 1. Tổng quan dự án

**DermaVision** (Nhóm 2) xây dựng một **chuỗi xử lý ảnh số khép kín (End-to-End Classical Pipeline)** gồm đúng **7 Module tích lũy** cho bài toán ảnh soi da (Dermoscopy — ISIC): tiếp nhận ảnh thô chất lượng kém (viền đen ống kính, chói đèn, tương phản kém, mờ), chẩn đoán tự động, hiệu chỉnh quang học & tách vùng tổn thương (ROI), chuẩn hóa Histogram, khử nhiễu không gian & định vị mẫu, lọc miền tần số Fourier 2D, làm sắc nét & dò biên tổn thương, và nén lưu trữ không mất mát.

Mọi thuật toán cốt lõi trong từng module đều tuân thủ nghiêm ngặt **Quy tắc Hộp trắng (White-box)**: tự cài đặt công thức toán học bằng **NumPy thuần** và kiểm chứng khớp tuyệt đối (`sai số < 1e-9`) với các ma trận ví dụ nhỏ giáo trình trước khi chạy trên ảnh thực tế.

```mermaid
flowchart LR
    A["Raw Dermoscopy<br/>data/raw/*.jpg"] --> M1["M1: Chẩn đoán chất lượng<br/>mu, var, E, G -> 01_gray.npy"]
    M1 --> M2["M2: Quang học & ROI<br/>LUT Gamma, Stretch, Slice"]
    M2 --> M3["M3: Histogram<br/>CDF, Matching, CLAHE"]
    M3 --> M4["M4: Lọc không gian & Định vị<br/>Cosine Corr, 4 Filters"]
    M4 --> M5["M5: Miền tần số<br/>FFT2, Ideal/Gauss/Butter"]
    M5 --> M6["M6: Làm nét & Dò biên<br/>Laplacian, Sobel, Canny"]
    M6 --> M7["M7: Nén không mất mát<br/>RLE, Huffman, LZW -> .bin"]
```

---

## 2. Kết quả Module 1 — Chẩn đoán Chất lượng Baseline (Tuần 1)

### 2.1. Kiểm chứng Hộp trắng (White-box Verification — `sai số < 1e-9`)

| Trường hợp ma trận `4x4` | $\mu$ (Lý thuyết / NumPy) | $\sigma^2$ (Lý thuyết / NumPy) | $E$ bit (Lý thuyết / NumPy) | $G$ Sobel (Tham chiếu / NumPy) | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Đồng nhất (`all 100`) | `100.0` / `100.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | **PASS** |
| Chia đôi nhị phân (`0 \| 200`) | `100.0` / `100.0` | `10000.0` / `10000.0` | `1.0` / `1.0` | `400.0` / `400.0` | **PASS** |
| Dốc tuyến tính (`0..150`) | `75.0` / `75.0` | `2125.0` / `2125.0` | `4.0` / `4.0` | `182.4621` / `182.4621` | **PASS** |

### 2.2. Bảng chẩn đoán định lượng trên 5 ảnh soi da thực tế (`data/raw/`)

| Ảnh đầu vào | $\mu$ (Độ sáng) | $\sigma^2$ (Phương sai) | $E$ (Entropy, bit) | $G$ (Sắc nét Sobel) | Vùng tối `<15` | Nhãn chẩn đoán tự động |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `01_dark_vignette.jpg` | `58.53` | `6579.6` | `4.234` | `22.76` | `66.8%` | `qua_toi, thong_tin_thap` |
| `02_bright_glare.jpg` | `219.35` | `1284.5` | `5.569` | `13.57` | `0.0%` | `qua_sang, bi_mo` |
| `03_low_contrast.jpg` | `141.52` | `81.9` | `5.052` | `10.77` | `0.0%` | `tuong_phan_kem, bi_mo, thong_tin_thap` |
| `04_blurry_lesion.jpg` | `198.77` | `96.8` | `4.535` | `8.13` | `0.0%` | `qua_sang, tuong_phan_kem, bi_mo, thong_tin_thap` |
| `05_clear_lesion.jpg` | `143.84` | `1139.8` | `7.094` | `44.19` | `0.0%` | `dat_chuan` |
| `golden_ref.png` *(Ref M3)* | `136.93` | `2027.2` | `7.403` | `38.09` | `0.0%` | `dat_chuan` |

### 2.3. Kết quả Module 2 — Hiệu chỉnh Quang học & Tách ROI (`m02_point_piecewise.py`, Tuần 2)

* **Kiểm chứng White-box:** `5/5` phép biến đổi điểm & từng khúc (Âm bản, Logarit, Gamma, Kéo dãn `2%–98%`, Cắt cường độ Loại 1 & 2) đạt `max_abs_err = 0`.
* **Hiệu quả Look-Up Table (`LUT`):** Trên ảnh `512x512`, `LUT` khớp từng bit (`exact_bit_match = True`) và chạy nhanh hơn tính `float64` trực tiếp **`~8.1x`** (`0.85 ms` vs `6.89 ms`).

| Ảnh đầu vào | $\gamma$ | $\sigma^2$ (`M1 -> M2`) | $G$ (`M1 -> M2`) | Diện tích ROI (`02_roi_mask.png`, % da hợp lệ) |
| :--- | :---: | :---: | :---: | :---: |
| `01_dark_vignette.jpg` | `0.75` | `6579.6 -> 9639.0` | `22.76 -> 24.50` | `11.59%` |
| `02_bright_glare.jpg` | `1.80` | `1284.5 -> 2500.2` | `13.57 -> 21.60` | `6.14%` |
| `03_low_contrast.jpg` | `1.00` | **`81.9 -> 2324.6` (`28.4x`)** | **`10.77 -> 59.10` (`5.5x`)** | `25.02%` |
| `04_blurry_lesion.jpg` | `1.50` | **`96.8 -> 1875.9` (`19.4x`)** | **`8.13 -> 41.40` (`5.1x`)** | `4.58%` |
| `05_clear_lesion.jpg` | `1.00` | `1139.8 -> 3620.2` | `44.19 -> 78.70` | `25.61%` |

---

## 3. Cấu trúc thư mục chuẩn (theo Đề cương môn học)

```text
dip-dermavision-pipeline/
├── data/
│   ├── raw/                                    # 5 ảnh soi da thực tế (đa dạng lỗi quang học)
│   ├── golden_ref.png                          # Ảnh tham chiếu chuẩn (cho Module 3)
│   └── template.png                            # Ảnh mẫu ROI 96x96 (cho Module 4)
├── modules/
│   ├── __init__.py
│   ├── m01_quality.py                          # [Tuần 1] White-box BT.601, mu, var, E, G & chẩn đoán
│   └── m02_point_piecewise.py                  # [Tuần 2] White-box LUT: Âm bản, Log, Gamma, Stretch, Slice ROI
├── tests/
│   ├── test_m01_whitebox.py                    # Kiểm chứng công thức M1 trên ma trận 4x4 & OpenCV
│   └── test_m02_whitebox.py                    # Kiểm chứng công thức M2 (5/5) & benchmark tốc độ LUT
├── notebooks/
│   ├── 01_module1_quality_diagnosis.ipynb      # Notebook trình bày kết quả, biểu đồ & nhận xét M1
│   └── 02_module2_optical_roi.ipynb            # Notebook trình bày LUT, 5 phép biến đổi & ROI M2
├── outputs/                                    # Artifacts tích lũy (01_gray.npy, qa_baseline.json, PNG)
├── main_pipeline.py                            # Kịch bản điều phối chạy toàn bộ pipeline
├── requirements.txt
└── README.md
```

---

## 4. Hướng dẫn cài đặt & chạy

```bash
# 1. Clone kho mã nguồn
git clone https://github.com/pquang0407/dip-dermavision-pipeline.git
cd dip-dermavision-pipeline

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Chạy kiểm chứng White-box (M1 & M2)
python tests/test_m01_whitebox.py
python tests/test_m02_whitebox.py

# 4. Chạy pipeline chính trên toàn bộ data/raw/ (hoặc Live Tuning 1 ảnh bất kỳ)
python main_pipeline.py
python main_pipeline.py --input data/raw/03_low_contrast.jpg --gamma 0.8 --slice-low 0 --slice-high 90 --output outputs/demo_tuning
```

---

## 5. Lộ trình 7 Module tích lũy

| Giai đoạn | Module | Sản phẩm chính | Trạng thái |
| :---: | :--- | :--- | :---: |
| **Tuần 1** | **M1 — Chẩn đoán chất lượng** | `m01_quality.py`, `01_gray.npy`, `qa_baseline.json`, `01_module1_quality_diagnosis.ipynb` | **Hoàn thành** |
| **Tuần 2** | **M2 — Hiệu chỉnh quang học & ROI** | `m02_point_piecewise.py`, `02_photo.npy`, `02_roi_mask.png`, `02_module2_optical_roi.ipynb` | **Hoàn thành** |
| **Tuần 3** | **M3 — Xử lý Histogram** | `m03_histogram.py`, `03_norm_local.npy` (CDF Equalization, Matching, Local vs CLAHE) | Tiếp theo |
| **Tuần 4** | **M4 — Lọc không gian & Định vị** | `m04_spatial_filter.py`, `04_spatial_clean.npy`, tọa độ `(x, y)` (Cosine Corr, 4 filters, PSNR) | Kế hoạch |
| **Tuần 5** | **M5 — Lọc miền tần số** | `m05_frequency.py`, `05_freq_clean.npy`, `spectrum.png` (FFT2, Ideal/Gaussian/Butterworth) | Kế hoạch |
| **Tuần 6** | **M6 — Làm nét & Dò biên** | `m06_edge_sharpen.py`, `06_sharpened.npy`, `06_edges.png` (Laplacian, Sobel, Kirsch, Canny) | Kế hoạch |
| **Tuần 7** | **M7 — Nén không mất mát & Báo cáo** | `m07_compression.py`, `07_archive.bin` (RLE, Huffman, LZW, `Cr`, `Dr`), `BaoCao_Nhom02.pdf` | Kế hoạch |
