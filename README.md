<div align="center">

# DermaVision

**Tăng cường ảnh soi da và tách biên vùng tổn thương**

Xử lý ảnh số · Chủ đề 03 MedVision · Nhóm 02 · Đại học Thủy Lợi — Phân hiệu

[**Báo cáo PDF**](BaoCao_Nhom02.pdf) · [Bản Word](reports/BaoCao_Nhom02.docx) · [Ứng dụng](app.py) · [7 notebook](notebooks/) · [Kết quả](outputs/)

![Đường bao trên năm ảnh soi da](outputs/m06_lesion_overlays.png)

</div>

**Một ảnh trông tối có thực sự thiếu sáng?** Ở ảnh 01, độ sáng trung bình toàn khung chỉ là **58,53**. Khi loại phần viền tối của ống kính, giá trị trong vùng hợp lệ lên tới **185,06**. DermaVision đo chất lượng trong vùng này trước khi chọn gamma, lọc nhiễu và tìm biên.

| Ảnh thực nghiệm | Kiểm tra công thức | Cập nhật ROI ở M6 | Giải mã trùng khớp | Dung lượng giảm |
|:---:|:---:|:---:|:---:|:---:|
| 5 × 224² px | 33/33 | 2/5 ảnh | 15/15 mảng | 61,76% |

> Dự án học phần về xử lý ảnh cổ điển. Đường bao là vùng do thuật toán đề xuất. Bộ ảnh chưa có mặt nạ chuyên gia để đánh giá độ chính xác phân vùng.

## Mở phòng thực hành

Chạy các lệnh sau trong PowerShell tại thư mục chứa `app.py`. Dự án đã được kiểm thử với Python 3.12. Nếu đã có môi trường `.venv` đầy đủ, chỉ cần lệnh cuối.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8505
```

Mở [DermaVision trên máy](http://127.0.0.1:8505). Chọn một trong năm tình huống hoặc tải ảnh JPG/PNG. Thanh bên nhóm tham số theo từng bước. Bảy tab hiển thị ảnh trung gian, đồ thị, kết quả nén và dữ liệu có thể tải về.

- **Thử gamma** · Chọn ảnh 01, mở nhóm 02, tắt gamma tự động và đổi từ 1 sang 1,5. Quan sát μ sau kéo giãn.
- **Thử cắt mức xám** · Chọn ROI B rồi thu hẹp khoảng [A, B]. So sánh số pixel được giữ lại.
- **Thử lọc nhiễu** · Trong tab 04, chuyển từ muối tiêu sang Gaussian. So sánh trung vị và Gaussian bằng PSNR, SSIM.
- **Thử đường biên** · Hạ D₀ từ 40 xuống 20 với Gaussian thông thấp. Sang tab 06, bật so sánh sáu toán tử và quan sát G.
- **Thử khôi phục** · Tải gói ở tab 07 rồi nạp lại để xem ảnh xám, biên và mặt nạ. Nút khôi phục mặc định đưa các tham số về ban đầu.

Ảnh tải lên được thu theo tỷ lệ nếu cạnh dài vượt 512 px. Khi cần giữ kích thước đầu vào, dùng lệnh bên dưới. Lưu kết quả thử ở thư mục riêng để giữ nguyên các bảng đối chứng.

## Kiến trúc xử lý

```mermaid
flowchart TD
    A([Ảnh soi da]) --> Q["M1 · Đo trong vùng hợp lệ<br/>μ · σ² · E · G"]
    Q --> P["M2 · Gamma và kéo giãn<br/>Chọn ROI bằng A, B, C hoặc D"]
    P --> H["M3 · Khớp histogram"]
    R[Ảnh tham chiếu] -.-> H
    H --> S["M4 · Lọc không gian<br/>Cosine và ZNCC"]
    T[Mẫu 96 × 96] -.-> S
    S --> F["M5 · Lọc Fourier"]
    F --> E["M6 · Laplacian và Canny"]
    P -. ROI ban đầu .-> E
    S -. Vị trí mẫu đạt ngưỡng .-> E
    E --> G["Ảnh xám<br/>Huffman hoặc LZW"]
    E --> B["Biên và ROI<br/>RLE theo hàng"]
    B --> Z([M7 · 07_archive.bin])
    G --> Z
    Z --> V["Đọc lại và so từng pixel"]
    classDef core fill:#EAF3F8,stroke:#306682,color:#123348
    classDef mask fill:#DCF6EF,stroke:#08776C,color:#064F48
    classDef io fill:#17354E,stroke:#17354E,color:#FFFFFF
    class Q,H,S,F,G core
    class P,E,B,V mask
    class A,Z io
```

Các phép tính cốt lõi nằm trong [modules](modules/). NumPy xử lý ma trận và FFT. OpenCV hỗ trợ đọc, ghi, trực quan hóa và đối chứng CLAHE. Bộ kiểm tra công thức nằm trong từng mô đun, tách biệt với các ca kiểm thử của [pytest](tests/).

## Kết quả thực nghiệm

| Phép thử | Trước | Sau | Diễn giải |
|---|---:|---:|---|
| Khoảng cách CDF ảnh 01 | 0,06542 | 0,00383 | Khớp histogram trong vùng hợp lệ |
| Muối tiêu 5% | 18,43 dB | **33,99 dB** | Trung vị 3 × 3, SSIM 0,9294 |
| Gaussian σ = 15 | 24,58 dB | **30,98 dB** | Gaussian 5 × 5, SSIM 0,8534 |
| Gaussian 15 × 15 | 12,548 ms | 1,961 ms | Tách hai lượt, sai số cực đại bằng 0 trong lần đo |
| Nén 5 gói | 752.640 B | **287.820 B** | Cr ≈ 2,615, tính cả đầu gói |

[Chất lượng M1–M6](outputs/m01_m06_progression_table.csv) · [Histogram](outputs/m03_histogram_comparison_table.csv) · [Nhiễu mô phỏng](outputs/m04_noise_benchmark_5img_avg.csv) · [Thời gian lọc](outputs/m04_separable_speedup.csv) · [Các bộ mã](outputs/m07_compression_summary.csv)

### Khi nào nên giữ vùng ban đầu?

M6 nhận vùng mới khi diện tích chiếm 0,5–75% vùng hợp lệ và Dice so với M2 đạt ít nhất 0,35. Dice chỉ đo độ trùng giữa hai bước. Ảnh 05 cho thấy tìm thấy mẫu ở đúng vị trí vẫn có thể đi kèm đường bao chưa phù hợp.

| Ảnh | ROI ban đầu / FOV | Dice ứng viên | Quyết định | Mã ảnh xám |
|---|---:|---:|---|---|
| 01 · Viền tối | 45,77% | 0,8342 | Nhận M6 | LZW |
| 02 · Chói sáng | 5,87% | 0,0000 | Giữ M2 | Huffman |
| 03 · Tương phản thấp | 5,67% | 0,9213 | Nhận M6 | Huffman |
| 04 · Mờ | 3,90% | 0,0000 | Giữ M2 | Huffman |
| 05 · Rõ | 0,51% | 0,2606 | Giữ M2, cần xem lại | Huffman |

<details>
<summary><strong>Xem đối chứng ROI, lọc nhiễu và dò biên</strong></summary>

![Bốn phương án chọn ROI](outputs/m02_ablation_abcd_overview.png)
![So sánh khử nhiễu](outputs/m04_denoising_comparison.png)
![Sáu toán tử dò biên](outputs/m06_edges_comparison.png)

</details>

## Tái lập bằng dòng lệnh

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe main_pipeline.py --output runs/default
.\.venv\Scripts\python.exe main_pipeline.py --input data/raw/01_dark_vignette.jpg --gamma 1.5 --slice-low 0 --slice-high 84 --m4-ksize 5 --m5-d0 20 --output runs/tuning
.\.venv\Scripts\python.exe decompress.py --input outputs/01_dark_vignette/07_archive.bin --output runs/restored
```

Mỗi ảnh có thư mục riêng với các mảng NPY, hình PNG, phép đo JSON và gói BIN. [Bộ giải nén](decompress.py) chỉ cần tệp BIN để khôi phục ba mảng sau xử lý. Ảnh RGB ban đầu vẫn cần lưu riêng. Các bảng tổng hợp và hình đối chứng được tạo trong [notebooks](notebooks/).

## Dữ liệu và tài liệu

- [ISIC 2019 đã tiền xử lý](https://www.kaggle.com/datasets/sudarsan007r/isic-2019-preprocessed-leakage-free-split) · Năm ảnh mẫu tương ứng các mã ISIC 0072229, 0032966, 0014061, 0013053 và 0062420. Ảnh tham chiếu mang mã 0034294.
- Đinh Phú Hùng (2020), *Bài giảng Xử lý ảnh*, Trường Đại học Thủy Lợi.
- [Otsu, 1979](https://doi.org/10.1109/TSMC.1979.4310076) · [Wang và cộng sự, 2004](https://pubmed.ncbi.nlm.nih.gov/15376593/) · [Canny, 1986](https://pubmed.ncbi.nlm.nih.gov/21869365/).

**Nhóm 02** · Nguyễn Văn Phú Quang và Lê Quang Huy · S27-66TTNT
