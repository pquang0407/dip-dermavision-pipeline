# DermaVision — Classical Digital Image Processing Pipeline (Nhóm 2)

**Tăng cường ảnh soi da (Dermoscopy) & Tách biên tổn thương da — Chuỗi xử lý ảnh khép kín 7 Module (White-box NumPy)**

![Python](https://img.shields.io/badge/Python-3.10%2B-1D3557?style=flat-square)
![WhiteBox](https://img.shields.io/badge/Core-Pure%20NumPy%20White--box-0B7A75?style=flat-square)
![Dataset](https://img.shields.io/badge/Data-ISIC%20Dermoscopy%20(5%20Raw%20%2B%20Ref)-2A9D8F?style=flat-square)
![Progress](https://img.shields.io/badge/Progress-Module%204%20Completed-1D3557?style=flat-square)

---

## 1. Tổng quan dự án

**DermaVision** (Nhóm 2 — Chủ đề 03 MedVision) xây dựng một **chuỗi xử lý ảnh số khép kín (End-to-End Classical Pipeline)** gồm **7 Module tích lũy** cho ảnh soi da (Dermoscopy — ISIC): chẩn đoán chất lượng trên vùng da hợp lệ (loại viền đen ống kính), hiệu chỉnh quang học & tách vùng tổn thương (ROI), chuẩn hóa Histogram, khử nhiễu không gian & định vị mẫu, lọc miền tần số Fourier 2D, làm sắc nét & dò biên tổn thương, và nén lưu trữ không mất mát.

Mọi thuật toán cốt lõi trong từng module đều tuân thủ **Quy tắc Hộp trắng (White-box)**: tự cài đặt bằng **NumPy thuần** và kiểm chứng trên ma trận ví dụ giáo trình Đinh Phú Hùng (2020) trước khi chạy trên ảnh thực tế (`sai số < 1e-4` khi đối chiếu kết quả làm tròn 4 chữ số thập phân của ma trận `3x3` giáo trình; `sai số < 1e-9` cho các ma trận phân tích `4x4` và `max_abs_err = 0` cho các phép biến đổi LUT `uint8`).

```mermaid
flowchart LR
    A["Raw Dermoscopy<br/>data/raw/*.jpg"] --> M1["M1: Chẩn đoán chất lượng<br/>01_valid_mask + mu, var, E, G_textbook"]
    M1 --> M2["M2: Quang học & ROI (A-B-C-D)<br/>LUT Gamma, Stretch, Otsu, Morphology, Scoring"]
    M2 --> M3["M3: Histogram<br/>Global HE, Matching, Local/CLAHE, Masked"]
    M3 --> M4["M4: Lọc không gian & Định vị<br/>Cosine Corr, 4 Filters, PSNR"]
    M4 --> M5["M5: Miền tần số<br/>FFT2, Ideal/Gauss/Butterworth"]
    M5 --> M6["M6: Làm nét & Dò biên<br/>Laplacian, Sobel, Kirsch, Canny"]
    M6 --> M7["M7: Nén không mất mát<br/>RLE, Huffman, LZW -> .bin"]
```

---

## 2. Kết quả Module 1 — Chẩn đoán Chất lượng & Vùng Ảnh Hợp Lệ (Tuần 1)

### 2.1. Kiểm chứng Hộp trắng (White-box Verification — `M1: 4/4 PASS`)

* **Công thức chính (`G_textbook`):** Sai phân liền kề trên miền `[0, 1]` theo bài giảng Đinh Phú Hùng (2020, trang 32–34), kèm `G_sobel` (3×3 Sobel trên `[0, 255]`) để đối chứng.
* **Tách vùng ảnh hợp lệ (`01_valid_mask.png`):** Loang BFS thuần NumPy chỉ từ các pixel tối liên thông với 4 mép ảnh (không loại nhầm tổn thương tối ở giữa), thu hẹp nhẹ vùng chuyển tiếp viền ống kính.

| Trường hợp kiểm chứng | $\mu$ (Kỳ vọng / NumPy) | $\sigma^2$ (Kỳ vọng / NumPy) | $E$ bit (Kỳ vọng / NumPy) | $G_{\text{textbook}}$ (Kỳ vọng / NumPy) | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ma trận `3x3` bài giảng (trang 32–34, `[0,1]`)** | `0.4889` / `0.4889` | `0.0899` / `0.0899` | `2.4194` / `2.4194` | `0.4979` / `0.4979` | **PASS** (`<1e-4`) |
| `4x4` Đồng nhất (`all 100`) | `100.0` / `100.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.00000` / `0.00000` | **PASS** (`<1e-9`) |
| `4x4` Chia đôi nhị phân (`0 \| 200`) | `100.0` / `100.0` | `10000.0` / `10000.0` | `1.0` / `1.0` | `0.19608` / `0.19608` | **PASS** (`<1e-9`) |
| `4x4` Dốc tuyến tính (`0..150`) | `75.0` / `75.0` | `2125.0` / `2125.0` | `4.0` / `4.0` | `0.12922` / `0.12922` | **PASS** (`<1e-9`) |

### 2.2. Bảng chẩn đoán định lượng trên vùng da hợp lệ (`01_valid_mask.png`)

| Ảnh đầu vào | Viền đen (%) | $\mu$ (Toàn ảnh → Hợp lệ) | $\sigma^2$ (Hợp lệ) | $E$ (bit) | $G_{\text{textbook}}$ | $G_{\text{sobel}}$ | Nhãn chẩn đoán tự động |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `01_dark_vignette.jpg` | `66.8%` | `58.53 -> 185.06` | `575.5` | `6.560` | `0.02543` | `27.32` | `co_vien_den_ong_kinh, qua_sang` |
| `02_bright_glare.jpg` | `0.0%` | `219.35 -> 219.35` | `1284.5` | `5.569` | `0.00825` | `13.68` | `qua_sang, bi_mo` |
| `03_low_contrast.jpg` | `0.0%` | `141.52 -> 141.52` | `81.9` | `5.052` | `0.00678` | `10.85` | `tuong_phan_kem, bi_mo, thong_tin_thap` |
| `04_blurry_lesion.jpg` | `0.0%` | `198.77 -> 198.77` | `96.8` | `4.535` | `0.00535` | `8.17` | `qua_sang, tuong_phan_kem, bi_mo, thong_tin_thap` |
| `05_clear_lesion.jpg` | `0.0%` | `143.84 -> 143.84` | `1139.8` | `7.094` | `0.02734` | `44.33` | `dat_chuan` |

---

## 3. Kết quả Module 2 — Hiệu chỉnh Quang học & Đối chứng 4 Phương án ROI (`A → D`, Tuần 2)

* **Kiểm chứng White-box (`M2: 7/7 PASS`, Unit Test `10/10 PASS`):** Đủ 5 phép biến đổi LUT (`Negative`, `Log`, `Gamma`, `Contrast Stretch`, `Intensity Slicing` loại 1 & 2), ma trận `5x5` cắt mức cường độ `[4, 5]` (trang 77 bài giảng), Otsu thuần NumPy, Gaussian `5x5`, Morphology (`Erosion/Dilation/Opening/Closing/Hole Fill`), Connected Components và kiểm thử từ chối vùng nhiễu bám biên.
* **Hiệu quả Look-Up Table (`LUT`):** Trên ảnh `512x512`, `LUT` khớp từng bit (`exact_bit_match = True`) và nhanh hơn tính `float64` trực tiếp **`~8x`**.
* **4 phương án ROI đối chứng** (trực quan 6 cột tại `outputs/m02_ablation_abcd_overview.png`):
  * **A (Gốc):** Gamma toàn ảnh + Stretch + Percentile `25%` Slicing.
  * **B:** Dùng `01_valid_mask.png` + Adaptive Gamma theo `mu_valid` + Stretch + Slicing.
  * **C:** B + Gaussian `5x5` + **Otsu thuần NumPy** trong `valid_mask`.
  * **D (Chính):** C + **Morphology (Opening `3x3`, Closing `5x5`, Hole Fill)** + **Border-Aware Candidate Scoring** (tương phản vòng da cục bộ, phạt tiếp xúc vùng biên rộng `7 px` trước & sau Morphology, diện tích, độ gần tâm, xuất nhãn `roi_confidence`).

| Ảnh đầu vào | $\gamma$ | $G_{\text{textbook}}$ (`M1 -> M2`) | ROI `A` (CC) | ROI `D` (CC, Độ tin cậy) |
| :--- | :---: | :---: | :---: | :---: |
| `01_dark_vignette.jpg` | `1.50` | `0.02543 -> 0.07005` | `14.3%` (`1`, nhầm viền đen) | **`45.8%` (`1`, `HIGH`, giữa FOV)** |
| `02_bright_glare.jpg` | `1.80` | `0.00825 -> 0.01325` | `5.8%` (`1`) | **`5.9%` (`1`, `HIGH`)** |
| `03_low_contrast.jpg` | `1.00` | `0.00678 -> 0.03731` | `25.0%` (`102` mảnh) | **`5.7%` (`1`, `HIGH`, bám sát tổn thương)** |
| `04_blurry_lesion.jpg` | `1.50` | `0.00535 -> 0.02744` | `4.6%` (`41` mảnh) | **`3.9%` (`1`, `HIGH`)** |
| `05_clear_lesion.jpg` | `1.00` | `0.02734 -> 0.04856` | `25.6%` (`113` mảnh) | `0.51%` (`1`, `LOW_CONFIDENCE`, trường hợp biên khó) |

---

## 4. Kết quả Module 3 (Histogram) & Module 4 (Lọc Không Gian & Định Vị Mẫu)

### 4.1. Module 3 — Xử lý Histogram (`m03_histogram.py`, `M3: 4/4 White-box PASS`)
* Cài đặt thuần NumPy: **Global HE**, **Masked Global HE** (tính CDF riêng trong `01_valid_mask.png`), **Histogram Matching** (đến `data/golden_ref.png`), **Masked Histogram Matching** (mặc định), **Local Statistical Enhancement** (ảnh tích phân 2D) và đối chứng **CLAHE**.
* Trên ảnh `01_dark_vignette.jpg` (`66.8%` viền đen), `Masked HE` và `Masked Histogram Matching` tránh được hiện tượng `Global HE` đẩy toàn bộ da lên sáng gắt, đồng thời đồng bộ phân bố sáng theo ảnh chuẩn `golden_ref.png` (biểu đồ so sánh 6 phương pháp tại `outputs/m03_histogram_comparison.png`).

### 4.2. Module 4 — Lọc Không Gian, Tách Gaussian & Định Vị Cosine (`m04_spatial_filter.py`, `M4: 5/5 White-box PASS`)
* **Tăng tốc Gaussian Separable (`1D × 1D` vs `2D`, `max_abs_err = 0`, ảnh `224×224`):**
  * `3×3`: lý thuyết `1.5×`, đo thực tế **`1.87×`** | `5×5`: `2.5×` → **`2.14×`** | `7×7`: `3.5×` → **`3.11×`** | `15×15`: `7.5×` → **`7.13×`** (`12.33 ms → 1.73 ms`).
* **Benchmark khử nhiễu có kiểm soát (`seed = 42`, trên `03_low_contrast` sau M3):**
  * **Nhiễu Salt & Pepper `5%`** (`Noisy: PSNR = 18.46 dB, SSIM = 0.4153`): **Median `3×3` dẫn đầu tuyệt đối** (`PSNR = 33.50 dB, SSIM = 0.9207`, vượt xa Mean `26.48 dB` và Gaussian `26.34 dB`).
  * **Nhiễu Gaussian $\sigma = 15$** (`Noisy: PSNR = 24.60 dB, SSIM = 0.5437`): **Gaussian `5×5` dẫn đầu** (`PSNR = 31.04 dB, SSIM = 0.8511`, `0.95 ms`), vượt Median `3×3` (`29.72 dB, 0.7841`).
* **Cosine Template Matching (`data/template.png`, `96×96`):** Đạt `max_cosine_corr = 0.9984` trên `05_clear_lesion.jpg` (chứa mẫu gốc) và xuất bản đồ tương quan kèm ngưỡng từ chối `0.85` (`outputs/m04_template_matching.png`).

---

## 4. Cấu trúc thư mục & Hướng dẫn chạy

```text
dip-dermavision-pipeline/
├── data/
│   ├── raw/                                    # 5 ảnh soi da thực tế (đa dạng lỗi quang học)
│   ├── golden_ref.png                          # Ảnh tham chiếu chuẩn (cho Module 3)
│   └── template.png                            # Ảnh mẫu ROI 96x96 (cho Module 4)
├── modules/
│   ├── __init__.py
│   ├── m01_quality.py                          # [Tuần 1] White-box BT.601, valid_mask, mu, var, E, G_textbook & G_sobel
│   └── m02_point_piecewise.py                  # [Tuần 2] White-box LUT, Otsu, Morphology, Border-Aware Scoring (A-B-C-D)
├── tests/
│   ├── test_m01_whitebox.py                    # 5/5 tests: ma trận 3x3 bài giảng, 4x4, valid_mask, OpenCV
│   └── test_m02_whitebox.py                    # 5/5 tests: 7/7 white-box, LUT benchmark, Gaussian, Morphology, Border scoring
├── notebooks/
│   ├── 01_module1_quality_diagnosis.ipynb      # Notebook M1 (đã chạy sạch 0 lỗi)
│   └── 02_module2_optical_roi.ipynb            # Notebook M2 + đối chứng A-B-C-D (đã chạy sạch 0 lỗi)
├── outputs/                                    # Artifacts tích lũy (01_gray.npy, 01_valid_mask.png, 02_photo.npy, 02_roi_mask.png...)
├── main_pipeline.py                            # Kịch bản điều phối & Live Tuning CLI
├── requirements.txt
└── README.md
```

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy bộ kiểm chứng White-box (10/10 PASS)
python tests/test_m01_whitebox.py
python tests/test_m02_whitebox.py

# 3. Chạy pipeline chính trên toàn bộ data/raw/ hoặc Live Tuning 1 ảnh bất kỳ
python main_pipeline.py
python main_pipeline.py --input data/raw/03_low_contrast.jpg --gamma 0.8 --slice-low 0 --slice-high 90 --output outputs/demo_tuning
```

---

## 5. Lộ trình 7 Module tích lũy

| Giai đoạn | Module | Sản phẩm chính | Trạng thái |
| :---: | :--- | :--- | :---: |
| **Tuần 1** | **M1 — Chẩn đoán chất lượng** | `m01_quality.py`, `01_gray.npy`, `01_valid_mask.png`, `qa_baseline.json`, NB01 | **Hoàn thành** |
| **Tuần 2** | **M2 — Hiệu chỉnh quang học & ROI** | `m02_point_piecewise.py`, `02_photo.npy`, `02_roi_mask.png`, đối chứng A–D, NB02 | **Hoàn thành** |
| **Tuần 3** | **M3 — Xử lý Histogram** | `m03_histogram.py`, `03_norm_local.npy` (Global/Masked HE, Matching, Local, CLAHE), NB03 | **Hoàn thành** |
| **Tuần 4** | **M4 — Lọc không gian & Định vị** | `m04_spatial_filter.py`, `04_spatial_clean.npy`, 4 bộ lọc, Separable, Cosine Match, NB04 | **Hoàn thành** |
| **Tuần 5** | **M5 — Lọc miền tần số** | `m05_frequency.py`, `05_freq_clean.npy`, `spectrum.png` (FFT2, Ideal/Gauss/Butterworth) | Tiếp theo |
| **Tuần 6** | **M6 — Làm nét & Dò biên** | `m06_edge_sharpen.py`, `06_sharpened.npy`, `06_edges.png` (Laplacian, Sobel, Kirsch, Canny) | Kế hoạch |
| **Tuần 7** | **M7 — Nén không mất mát & Báo cáo** | `m07_compression.py`, `07_archive.bin` (RLE, Huffman, LZW, `Cr`, `Dr`), `BaoCao_Nhom02.pdf` | Kế hoạch |
