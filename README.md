# DermaVision — Classical Digital Image Processing Pipeline (Nhóm 2)

**Tăng cường ảnh soi da (Dermoscopy) & Tách biên tổn thương da — Chuỗi xử lý ảnh khép kín 7 Module (White-box NumPy)**

![Python](https://img.shields.io/badge/Python-3.10%2B-1D3557?style=flat-square)
![WhiteBox](https://img.shields.io/badge/Core-Pure%20NumPy%20White--box-0B7A75?style=flat-square)
![Dataset](https://img.shields.io/badge/Data-ISIC%20Dermoscopy%20(5%20Raw%20%2B%20Ref)-2A9D8F?style=flat-square)
![Progress](https://img.shields.io/badge/Progress-All%207%20Modules%20Completed-059669?style=flat-square)

---

## 1. Tổng quan dự án

**DermaVision** (Nhóm 2 — Chủ đề 03 MedVision) là **chuỗi xử lý ảnh số cổ điển khép kín gồm đủ 7 Module tích lũy (`M1 → M7`)** cho ảnh soi da (Dermoscopy — ISIC). Mọi thuật toán cốt lõi đều tự cài đặt bằng **NumPy/Python thuần (White-box)**, bám sát bài giảng Đinh Phú Hùng (2020) và kiểm chứng bằng **`33/33` bài kiểm tra White-box giáo trình** cùng **7 tệp kiểm thử đơn vị (`tests/test_m01..m07_whitebox.py`)**.

```mermaid
flowchart LR
    A["Raw Dermoscopy<br/>data/raw/*.jpg"] --> M1["M1: Quality Diagnosis<br/>01_valid_mask + mu, var, E, G_textbook"]
    M1 --> M2["M2: Photometric & ROI<br/>LUT + Otsu + Morph + Scoring (A-D)"]
    M2 --> M3["M3: Histogram<br/>Textbook Matching, Masked HE, Local, CLAHE"]
    M3 --> M4["M4: Spatial & Matching<br/>4 Filters, Separable, Cosine vs ZNCC"]
    M4 --> M5["M5: Fourier 2D (6-step)<br/>DFT2/FFT2, Ideal/Gauss/Butter, Ringing"]
    M5 --> M6["M6: Sharpen & 6 Edges<br/>Laplacian, Roberts..Kirsch, Canny"]
    M6 --> M7["M7: Lossless Archive<br/>RLE, Huffman, LZW -> 07_archive.bin"]
```

---

## 2. Kết quả kiểm chứng & Thực nghiệm 7 Module (`M1 → M7`)

### 2.1. Module 1 — Chẩn đoán Chất lượng & Vùng Ảnh Hợp Lệ (`M1: 4/4 White-box PASS`)
* Khớp chính xác ma trận **`3×3` bài giảng (trang 32–34)** trên miền `[0, 1]`: `Mean = 0.4889`, `Var = 0.0899`, `Entropy = 2.4194`, `G_textbook = 0.4979` (dung sai `1e-4` theo làm tròn bài giảng; `3` ma trận `4×4` đạt sai số `< 1e-9`). Giữ `G_sobel` để đối chứng.
* Tách viền đen liên thông mép ảnh (`01_valid_mask.png`) giúp ảnh `01_dark_vignette.jpg` (`66.8%` viền đen) có `mu_valid = 185.06` thay vì `58.53` toàn ảnh.

### 2.2. Module 2 — Hiệu chỉnh Quang học & Đối chứng 4 Phương án ROI (`M2: 7/7 White-box PASS`)
* Khớp tuyệt đối ma trận **`5×5` cắt mức cường độ `[4, 5]` (trang 77–78)**, 5 phép LUT (`~8×` nhanh hơn tính trực tiếp), Otsu, Morphology và cơ chế phạt vùng bám biên rộng `7 px` trước & sau Morphology.
* **Phương án `D` (Chính):** đưa cả 5 ảnh về `1` thành phần liên thông (`03_low_contrast`: `102 → 1` mảnh, `ROI = 5.67%`; `04_blurry_lesion`: `41 → 1`, `3.90%`; `01_dark_vignette`: loại sạch viền đen, `45.77%`; `05_clear_lesion`: `0.51%`, gắn cờ trung thực `LOW_CONFIDENCE`).

![Đối chứng 4 phương án ROI A-B-C-D](outputs/m02_ablation_abcd_overview.png)

### 2.3. Module 3 — Xử lý Histogram & Masked Histogram (`M3: 5/5 White-box PASS`)
* Cài đặt đúng quy tắc **Histogram Matching bài giảng (trang 110–117, $H_2(z_j) \ge H_1(r_i)$ → LUT `[3,5,5,6,6,7,7,7]`)** song song với `nearest_cdf`, bổ sung `D_CDF` (khoảng cách L1 giữa 2 CDF), **Masked Global HE**, **Masked Histogram Matching**, **Mask-Aware Local Enhancement** (ảnh tích phân 2D) và đối chứng **CLAHE**.
* Trên ảnh `01_dark_vignette.jpg`, `Masked Histogram Matching` (quy tắc bài giảng `H2 >= H1`) đưa `mu_valid` về **`137.31`** (cách `golden_ref` `136.93` chỉ `0.38` mức xám) và giảm **`94.15%`** khoảng cách `D_CDF` (`0.06542 → 0.00383`), vượt trội so với `Global HE` không mặt nạ (`mu_valid = 221.07`, `D_CDF = 0.33070`).

![So sánh 6 phương pháp Histogram](outputs/m03_histogram_comparison.png)

### 2.4. Module 4 — Lọc Không Gian, Tách Gaussian & Cosine vs ZNCC (`M4: 5/5 White-box PASS`)
* **Tăng tốc Gaussian Separable (`1D × 1D` vs `2D`, `max_abs_err = 0`, `m04_separable_speedup.csv`):** đạt mức tăng tốc thực tế bám sát lý thuyết $C = mn/(m+n)$ (kernel `15×15`: lý thuyết `7.5×`, thực tế **`6.40×–7.13×`** tùy tải CPU).
* **Trung bình khử nhiễu trên cả 5 ảnh (`seed = 42`, `m04_noise_benchmark_5img_avg.csv`):**
  * **Salt & Pepper `5%`** (`Noisy: 18.42 dB, SSIM 0.4139`): **Median `3×3`** dẫn đầu áp đảo (`33.99 dB, SSIM 0.9294`, `+15.57 dB`).
  * **Gaussian $\sigma = 15$** (`Noisy: 24.60 dB, SSIM 0.5459`): **Gaussian `5×5`** dẫn đầu (`30.98 dB, SSIM 0.8534`).
* **Cosine nguyên bản vs ZNCC:** Cosine nguyên bản cho điểm cao giả trên ảnh không chứa mẫu (`0.936–0.976`) và cả ảnh xám đồng nhất `128` (`0.9929`); **ZNCC** từ chối sạch ảnh đồng nhất (`0.000`) và `4` ảnh khác (`0.251–0.326`), chỉ chấp nhận đúng ảnh `05_clear_lesion` (`0.976` tại `(64, 64)`). Xử lý an toàn ảnh nhỏ hơn template (`80×80` → `TEMPLATE_TOO_LARGE`, không crash).

![Đối chứng Cosine vs ZNCC](outputs/m04_template_matching.png)

### 2.5. Module 5 — Lọc Miền Tần Số Fourier 2D (`M5: 4/4 White-box PASS`)
* Đủ 6 bước lọc tần số (`Padding 2M×2N → Centering → FFT2 → H(u,v) → IFFT2 → Crop`), hỗ trợ song song **Zero Padding** (giáo trình) và **Reflect Padding** (mặc định trong pipeline, loại bỏ hoàn toàn biên giả trên ảnh đồng nhất `128`: `0` pixel biên giả so với `> 1,000` pixel khi Zero Padding). Kiểm chứng `DFT2` thủ công `8×8` khớp `np.fft.fft2` (`< 1e-10`).
* Minh họa trực quan **Gibbs Ringing** bằng đồ thị cường độ 1D trên ảnh tổng hợp ($D_0 = 15$) và áp dụng **Gaussian LPF ($D_0 = 40$)** cho ảnh thực tế.

![Minh họa hiệu ứng Ringing 1D](outputs/m05_ringing_1d_demo.png)

### 2.6. Module 6 — Làm Nét Laplacian, 6 Toán Tử Dò Biên & Liên Kết M2–M4–M6 (`M6: 4/4 White-box PASS`)
* Cài đặt thuần NumPy: **Laplacian Sharpening** + đủ 6 toán tử dò biên (**Roberts, Sobel, Prewitt, Kirsch 8 hướng, Laplace, White-box Canny** với NMS 4 hướng `0° / 45° / 90° / 135°` đã kiểm chứng mảnh `<= 2.5 px` trên cả cạnh dọc, ngang, chéo `45°`, chéo `135°` và hình tròn).
* Liên kết **M2 ROI sơ bộ (`06_roi_initial.png`) + M4 ZNCC (chỉ dùng khi `accepted = True`) + M6 Canny** tạo `06_roi_refined.png` có cơ chế fallback an toàn về M2 nếu Canny không cải thiện, kèm overlay `06_lesion_overlay.png` và hàm `Dice / IoU`.

![So sánh 6 toán tử dò biên](outputs/m06_edges_comparison.png)

### 2.7. Module 7 — Nén Không Mất Mát Đa Khối (`07_archive.bin`) & Giải Nén Độc Lập (`M7: 4/4 White-box PASS`)
* Đóng gói chung cả **3 khối** (`ROI Mask RLE` + `Edge Map RLE` + `Sharpened Image Huffman/LZW`) vào **`07_archive.bin`** (magic header `DV07`) và đọc giải nén trực tiếp từ đĩa qua **`python decompress.py --input outputs/07_archive.bin`**, xác nhận `np.array_equal == True` cho cả 3 ma trận trên 100% ảnh.
* **RLE trên `06_roi_refined.png` (mẫu số `uint8` 1 byte/px; nếu so với bit-packed 1 bit/px tỷ lệ giảm ~8 lần):** $C_r = 54.5\times \text{ đến } 358.4\times$.
* **Huffman vs LZW trên `06_sharpened.npy`:** ảnh `01_dark_vignette` đạt `Huffman = 2.52×`, `LZW = 2.65×`; các ảnh kết cấu giàu chi tiết (`02–05`) đạt `Huffman = 1.05–1.07×`, `LZW = 0.94–1.06×`.

---

## 3. Cấu trúc thư mục & Hướng dẫn chạy (Live Tuning)

```text
dip-dermavision-pipeline/
├── data/
│   ├── raw/                                    # 5 ảnh soi da thực tế (đa dạng lỗi quang học)
│   ├── golden_ref.png                          # Ảnh tham chiếu chuẩn (Module 3)
│   └── template.png                            # Ảnh mẫu ROI 96x96 (Module 4)
├── modules/
│   ├── m01_quality.py                          # M1: BT.601, valid_mask, mu, var, E, G_textbook & G_sobel
│   ├── m02_point_piecewise.py                  # M2: LUT, Otsu, Morphology, Border-Aware Scoring (A-B-C-D)
│   ├── m03_histogram.py                        # M3: Global/Masked HE, Textbook Matching, Mask-Aware Local, CLAHE
│   ├── m04_spatial_filter.py                   # M4: 4 Filters, Separable Gaussian, PSNR/SSIM, Cosine & ZNCC
│   ├── m05_frequency.py                        # M5: Manual DFT2, 6-Step Ideal/Gaussian/Butterworth, Ringing 1D
│   ├── m06_edge_sharpen.py                     # M6: Laplacian Sharp, 6 Edge Detectors (incl. White-box Canny), Dice/IoU
│   └── m07_compression.py                      # M7: Lossless RLE (Row/Col), Huffman, LZW + exact roundtrip
├── tests/                                      # 7 tệp unit test (33/33 White-box checks PASS)
├── notebooks/                                  # 7 notebook 01..07 đã chạy sạch 0 lỗi
├── outputs/                                    # Toàn bộ artifacts .npy, .png, .bin, .json, .csv
├── main_pipeline.py                            # Điều phối trọn chuỗi M1->M7 + Live Tuning CLI
├── requirements.txt
└── README.md
```

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy toàn bộ 7 bộ kiểm thử White-box (M1 -> M7)
pytest tests/

# 3. Chạy trọn chuỗi M1 -> M7 trên 5 ảnh hoặc Live Tuning trực tiếp 1 ảnh bất kỳ
python main_pipeline.py
python main_pipeline.py --input data/raw/03_low_contrast.jpg --gamma 0.8 --slice-low 0 --slice-high 90 --m3-method masked_matching --m4-filter median --m4-ksize 3 --m5-filter gaussian_lp --m5-d0 40 --m6-alpha 0.4 --output outputs/demo_live
```
