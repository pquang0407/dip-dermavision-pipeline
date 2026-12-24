"""DermaVision — Interactive 7-Module Live Tuning Laboratory (Streamlit).

Calls directly into modules/m01..m07 (single source of truth with main_pipeline.py).
Run: streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from modules.m01_quality import (
    DEFAULT_THRESHOLDS,
    bgr_to_gray_whitebox,
    compute_quality_metrics,
    detect_valid_fov_mask_whitebox,
    diagnose_quality,
)
from modules.m02_point_piecewise import run_roi_ablation_abcd, compute_roi_area_stats
from modules.m03_histogram import (
    clahe_reference,
    compute_cdf_distance_whitebox,
    compute_cdf_whitebox,
    global_hist_equalize_whitebox,
    histogram_matching_whitebox,
    local_histogram_enhancement_whitebox,
)
from modules.m04_spatial_filter import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    binomial_filter_whitebox,
    compute_mse_psnr_whitebox,
    compute_ssim_whitebox,
    cosine_template_matching_whitebox,
    gaussian_filter_separable_whitebox,
    mean_filter_whitebox,
    median_filter_whitebox,
    zncc_template_matching_whitebox,
)
from modules.m05_frequency import compute_log_spectrum_u8, frequency_filter_6step_whitebox
from modules.m06_edge_sharpen import (
    canny_edge_whitebox,
    extract_boundary_and_geometry,
    kirsch_edge_whitebox,
    laplace_edge_whitebox,
    laplacian_sharpen_whitebox,
    prewitt_edge_whitebox,
    refine_roi_with_canny_and_m4,
    roberts_edge_whitebox,
    sobel_edge_whitebox,
)
from modules.m07_compression import (
    evaluate_codec,
    huffman_decode_whitebox,
    huffman_encode_whitebox,
    lzw_decode_whitebox,
    lzw_encode_whitebox,
    pack_dermavision_archive,
    rle_decode_whitebox,
    rle_encode_whitebox,
    unpack_dermavision_archive,
)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"

st.set_page_config(page_title="DermaVision — 7-Module DIP Lab", layout="wide")
st.title("DermaVision — Classical Digital Image Processing Laboratory (M1 -> M7)")
st.caption("Nhóm 2 | Chủ đề 03 MedVision | Pure NumPy White-box Pipeline + Live Parameter Tuning")

# --- SIDEBAR: Image Source & Global Controls ---
st.sidebar.header("1. Nguồn ảnh đầu vào")
demo_imgs = sorted([p for p in RAW_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
src_mode = st.sidebar.radio("Chọn nguồn ảnh", ["Ảnh mẫu data/raw/", "Tải ảnh bất kỳ (JPG/PNG)"])

img_bgr = None
img_name = "uploaded_image"
if src_mode == "Ảnh mẫu data/raw/":
    chosen = st.sidebar.selectbox("Chọn ảnh soi da", [p.name for p in demo_imgs])
    img_path = RAW_DIR / chosen
    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    img_name = chosen
else:
    up = st.sidebar.file_uploader("Tải lên ảnh (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if up is not None:
        buf = np.frombuffer(up.read(), dtype=np.uint8)
        img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        img_name = up.name

if img_bgr is None:
    st.info("Vui lòng chọn ảnh mẫu hoặc tải lên một ảnh để chạy chuỗi M1 -> M7.")
    st.stop()

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
ref_gray = cv2.imread(str(ROOT / "data" / "golden_ref.png"), cv2.IMREAD_GRAYSCALE)
tpl_gray = cv2.imread(str(ROOT / "data" / "template.png"), cv2.IMREAD_GRAYSCALE)

# Sidebar live tuning controls across M1..M6
st.sidebar.header("2. Tham số Live Tuning")
dark_th = st.sidebar.slider("M1: Ngưỡng tối (mu <)", 40, 120, int(DEFAULT_THRESHOLDS["dark_mu_max"]))
bright_th = st.sidebar.slider("M1: Ngưỡng sáng (mu >)", 150, 230, int(DEFAULT_THRESHOLDS["bright_mu_min"]))
blur_th = st.sidebar.slider("M1: Ngưỡng mờ (G_tb <)", 0.004, 0.040, float(DEFAULT_THRESHOLDS["blur_g_textbook_max"]), 0.001, format="%.3f")

use_auto_gamma = st.sidebar.checkbox("M2: Gamma tự động theo M1", value=True)
gamma_val = st.sidebar.slider("M2: Gamma thủ công", 0.30, 2.50, 1.00, 0.05, disabled=use_auto_gamma)
roi_method = st.sidebar.selectbox("M2: Phương án ROI", ["D", "C", "B", "A"], index=0)
slice_a = st.sidebar.slider("M2: Cận dưới A (khi chọn B)", 0, 200, 0)
slice_b = st.sidebar.slider("M2: Cận trên B (khi chọn B)", 10, 255, 90)

m3_method = st.sidebar.selectbox(
    "M3: Phương pháp Histogram",
    ["masked_matching", "masked_he", "masked_matching_local", "clahe", "local_stat", "hist_matching", "global_he"],
)
m3_rule = st.sidebar.selectbox("M3: Quy tắc Matching", ["textbook", "nearest_cdf"])
clahe_clip = st.sidebar.slider("M3: CLAHE clip limit", 1.0, 6.0, 2.0, 0.5)

m4_filter = st.sidebar.selectbox("M4: Bộ lọc không gian", ["median", "gaussian", "binomial", "mean"])
m4_ksize = st.sidebar.select_slider("M4: Kích thước kernel", options=[3, 5, 7], value=3)
m4_sigma = st.sidebar.slider("M4: Gaussian sigma", 0.5, 3.0, 1.0, 0.1)
zncc_th = st.sidebar.slider("M4: Ngưỡng ZNCC", 0.30, 0.95, 0.85, 0.05)

m5_filter = st.sidebar.selectbox("M5: Bộ lọc tần số", ["gaussian_lp", "butterworth_lp", "ideal_lp", "gaussian_hp", "butterworth_hp", "ideal_hp"])
m5_pad = st.sidebar.selectbox("M5: Padding", ["reflect", "zero"])
m5_d0 = st.sidebar.slider("M5: Tần số cắt D0", 5.0, 100.0, 40.0, 5.0)
m5_order = st.sidebar.slider("M5: Bậc Butterworth", 1, 6, 2)

m6_alpha = st.sidebar.slider("M6: Hệ số làm nét Laplacian", 0.0, 1.2, 0.4, 0.1)
canny_lo = st.sidebar.slider("M6: Canny low_ratio", 0.03, 0.30, 0.12, 0.01)
canny_hi = st.sidebar.slider("M6: Canny high_ratio", 0.10, 0.60, 0.28, 0.02)

# --- RUN CUMULATIVE PIPELINE M1 -> M7 ---
# M1
gray = bgr_to_gray_whitebox(img_bgr)
valid_mask, vig_info = detect_valid_fov_mask_whitebox(gray)
m1_full = compute_quality_metrics(gray, valid_mask=None)
m1_valid = compute_quality_metrics(gray, valid_mask=valid_mask)
custom_th = {**DEFAULT_THRESHOLDS, "dark_mu_max": float(dark_th), "bright_mu_min": float(bright_th), "blur_g_textbook_max": float(blur_th)}
m1_diag = diagnose_quality(m1_valid, vignette_info=vig_info, thresholds=custom_th)
qa_base = {"vignette_info": vig_info, "metrics": m1_valid, "metrics_full_image": m1_full, "diagnosis": m1_diag}

# M2
m2_res = run_roi_ablation_abcd(
    gray, valid_mask, qa_base,
    gamma_override=None if use_auto_gamma else gamma_val,
    slice_low=slice_a if roi_method == "B" else None,
    slice_high=slice_b if roi_method == "B" else None,
)
photo_m2 = m2_res["photo"]
roi_m2 = m2_res["masks"][roi_method]
m2_valid = compute_quality_metrics(photo_m2, valid_mask=valid_mask)

# M3
if m3_method == "global_he":
    img_m3, _ = global_hist_equalize_whitebox(photo_m2, valid_mask=None)
elif m3_method == "masked_he":
    img_m3, _ = global_hist_equalize_whitebox(photo_m2, valid_mask=valid_mask)
elif m3_method == "hist_matching":
    img_m3, _ = histogram_matching_whitebox(photo_m2, ref_gray, src_valid_mask=None, rule=m3_rule)
elif m3_method == "masked_matching":
    img_m3, _ = histogram_matching_whitebox(photo_m2, ref_gray, src_valid_mask=valid_mask, rule=m3_rule)
elif m3_method == "local_stat":
    img_m3 = local_histogram_enhancement_whitebox(photo_m2, valid_mask=valid_mask)
elif m3_method == "masked_matching_local":
    tmp_mm, _ = histogram_matching_whitebox(photo_m2, ref_gray, src_valid_mask=valid_mask, rule=m3_rule)
    img_m3 = local_histogram_enhancement_whitebox(tmp_mm, valid_mask=valid_mask)
else:
    img_m3 = clahe_reference(photo_m2, clip_limit=clahe_clip, valid_mask=valid_mask)
m3_valid = compute_quality_metrics(img_m3, valid_mask=valid_mask)
d_cdf_m3 = compute_cdf_distance_whitebox(img_m3, ref_gray, valid_mask=valid_mask)

# M4
f_map = {
    "mean": lambda a: mean_filter_whitebox(a, m4_ksize),
    "binomial": lambda a: binomial_filter_whitebox(a, m4_ksize),
    "gaussian": lambda a: gaussian_filter_separable_whitebox(a, m4_ksize, m4_sigma),
    "median": lambda a: median_filter_whitebox(a, m4_ksize),
}
img_m4 = np.where(valid_mask > 0, f_map[m4_filter](img_m3), np.uint8(0)).astype(np.uint8)
m4_valid = compute_quality_metrics(img_m4, valid_mask=valid_mask)
tm_cos = cosine_template_matching_whitebox(img_m4, tpl_gray, stride=4, min_corr_threshold=zncc_th, zero_mean=False)
tm_zncc = zncc_template_matching_whitebox(img_m4, tpl_gray, stride=4, min_corr_threshold=zncc_th)

# M5
spec_m5 = compute_log_spectrum_u8(img_m4)
img_m5 = np.where(valid_mask > 0, frequency_filter_6step_whitebox(img_m4, m5_filter, m5_d0, m5_order, pad_mode=m5_pad), np.uint8(0)).astype(np.uint8)
m5_valid = compute_quality_metrics(img_m5, valid_mask=valid_mask)

# M6
img_m6 = np.where(valid_mask > 0, laplacian_sharpen_whitebox(img_m5, alpha=m6_alpha), np.uint8(0)).astype(np.uint8)
m6_valid = compute_quality_metrics(img_m6, valid_mask=valid_mask)
e_can = canny_edge_whitebox(img_m6, low_ratio=canny_lo, high_ratio=canny_hi, valid_mask=valid_mask)
m4_tm_pkg = {"accepted": tm_zncc["accepted"], "best_x": tm_zncc["best_x"], "best_y": tm_zncc["best_y"], "zncc_improved": tm_zncc}
roi_refined, ref_info = refine_roi_with_canny_and_m4(roi_m2, e_can, valid_mask, m4_tm=m4_tm_pkg)
boundary, geom = extract_boundary_and_geometry(roi_refined)
overlay_rgb = img_rgb.copy()
overlay_rgb[boundary > 0] = (0, 255, 80)

# --- 7-TAB INTERFACE ---
tabs = st.tabs([
    "M1: Chất lượng", "M2: Quang học & ROI", "M3: Histogram",
    "M4: Lọc & ZNCC", "M5: Fourier 2D", "M6: Làm nét & Biên", "M7: Nén & Giải nén"
])

with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.image(img_rgb, caption=f"Ảnh gốc ({img_name}, {gray.shape[1]}x{gray.shape[0]})", use_container_width=True)
    c2.image(gray, caption="Ảnh xám BT.601 (01_gray.npy)", use_container_width=True)
    c3.image(valid_mask, caption=f"Vùng hợp lệ (Viền đen: {vig_info['vignette_border_pct']}%)", use_container_width=True)
    st.write("**Nhãn chẩn đoán tự động (trên vùng da hợp lệ):**", ", ".join(m1_diag["status_tags"]))
    st.dataframe(pd.DataFrame([{"Phạm vi": "Toàn ảnh", **m1_full}, {"Phạm vi": "Vùng da hợp lệ", **m1_valid}]), use_container_width=True)

with tabs[1]:
    c1, c2, c3 = st.columns(3)
    c1.image(photo_m2, caption=f"Ảnh sau M2 (Gamma={m2_res['gamma_used']})", use_container_width=True)
    c2.image(roi_m2, caption=f"ROI Mask (Phương án {roi_method}, Otsu={m2_res['otsu_threshold']})", use_container_width=True)
    ov2 = img_rgb.copy()
    cnt2, _ = cv2.findContours(roi_m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov2, cnt2, -1, (0, 255, 80), 2)
    c3.image(ov2, caption=f"Overlay ROI ({roi_method})", use_container_width=True)
    abl_rows = [{"Phương án": k, **v} for k, v in m2_res["ablation_stats"].items()]
    st.dataframe(pd.DataFrame(abl_rows), use_container_width=True)

with tabs[2]:
    c1, c2 = st.columns(2)
    c1.image(photo_m2, caption="Đầu vào M3 (02_photo.npy)", use_container_width=True)
    c2.image(img_m3, caption=f"Đầu ra M3 ({m3_method}, rule={m3_rule}, D_CDF={d_cdf_m3:.5f})", use_container_width=True)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    h1, _, cdf1 = compute_cdf_whitebox(photo_m2, valid_mask=valid_mask)
    h2, _, cdf2 = compute_cdf_whitebox(img_m3, valid_mask=valid_mask)
    _, _, cdfr = compute_cdf_whitebox(ref_gray)
    ax.plot(cdf1, label="Input M2 CDF", ls="--")
    ax.plot(cdf2, label=f"Output M3 ({m3_method}) CDF", lw=2)
    ax.plot(cdfr, label="Golden Ref CDF", ls=":")
    ax.set_xlabel("Mức xám"); ax.set_ylabel("CDF"); ax.legend(); ax.grid(alpha=0.3)
    st.pyplot(fig); plt.close(fig)

with tabs[3]:
    c1, c2, c3 = st.columns(3)
    c1.image(img_m3, caption="Đầu vào M4 (03_norm_local.npy)", use_container_width=True)
    c2.image(img_m4, caption=f"Sau lọc {m4_filter} {m4_ksize}x{m4_ksize}", use_container_width=True)
    vis_tm = cv2.cvtColor(img_m4, cv2.COLOR_GRAY2RGB)
    if tm_zncc["status"] == "OK":
        th, tw = tm_zncc["template_hw"]
        col_box = (0, 255, 80) if tm_zncc["accepted"] else (255, 60, 60)
        cv2.rectangle(vis_tm, (tm_zncc["best_x"], tm_zncc["best_y"]), (tm_zncc["best_x"] + tw, tm_zncc["best_y"] + th), col_box, 2)
    c3.image(vis_tm, caption=f"ZNCC={tm_zncc['max_corr']} ({tm_zncc['accepted']}) vs Cosine={tm_cos['max_corr']}", use_container_width=True)

    # Live noise stress test
    noise_mode = st.radio("Thử nghiệm khử nhiễu trực tiếp", ["Salt & Pepper 5%", "Gaussian sigma=15"], horizontal=True)
    noisy = add_salt_pepper_noise(img_m3, 0.05, 42) if "Salt" in noise_mode else add_gaussian_noise(img_m3, 15.0, 42)
    den = f_map[m4_filter](noisy)
    _, p0 = compute_mse_psnr_whitebox(img_m3, noisy, valid_mask); s0 = compute_ssim_whitebox(img_m3, noisy, valid_mask)
    _, p1 = compute_mse_psnr_whitebox(img_m3, den, valid_mask); s1 = compute_ssim_whitebox(img_m3, den, valid_mask)
    st.write(f"**Nhiễu gốc:** PSNR = `{p0:.2f} dB`, SSIM = `{s0:.4f}`  |  **Sau {m4_filter} {m4_ksize}x{m4_ksize}:** PSNR = **`{p1:.2f} dB`**, SSIM = **`{s1:.4f}`**")

with tabs[4]:
    c1, c2, c3 = st.columns(3)
    c1.image(img_m4, caption="Đầu vào M5 (04_spatial_clean.npy)", use_container_width=True)
    c2.image(spec_m5, caption="Phổ biên độ Log Fourier 2D (spectrum.png)", use_container_width=True)
    c3.image(img_m5, caption=f"Sau {m5_filter} (D0={m5_d0}, pad={m5_pad})", use_container_width=True)

with tabs[5]:
    c1, c2, c3 = st.columns(3)
    c1.image(img_m6, caption=f"Laplacian Sharpened (alpha={m6_alpha}, G_tb={m6_valid['G_textbook']:.5f})", use_container_width=True)
    c2.image(e_can, caption="White-box Canny (4-Dir NMS + Hysteresis)", use_container_width=True)
    c3.image(overlay_rgb, caption=f"Overlay ({ref_info['source_used']}, Dice_M6_M2={ref_info['dice_m6_vs_m2']})", use_container_width=True)
    st.write("**Hình học tổn thương:**", geom)

with tabs[6]:
    roi_b, r_roi = evaluate_codec("RLE_Row (ROI)", roi_refined, lambda a: rle_encode_whitebox(a, "C"), rle_decode_whitebox)
    edg_b, r_edg = evaluate_codec("RLE_Row (Edges)", e_can, lambda a: rle_encode_whitebox(a, "C"), rle_decode_whitebox)
    huf_b, r_huf = evaluate_codec("Huffman (Sharpened)", img_m6, huffman_encode_whitebox, huffman_decode_whitebox)
    lzw_b, r_lzw = evaluate_codec("LZW (Sharpened)", img_m6, lzw_encode_whitebox, lzw_decode_whitebox)
    st.dataframe(pd.DataFrame([r_roi, r_edg, r_huf, r_lzw]), use_container_width=True)

    best_gc = "Huffman" if len(huf_b) <= len(lzw_b) else "LZW"
    arch_blob = pack_dermavision_archive(roi_b, edg_b, huf_b if best_gc == "Huffman" else lzw_b, best_gc)
    st.download_button("Tải tệp nén đa khối 07_archive.bin", data=arch_blob, file_name="07_archive.bin", mime="application/octet-stream")

    up_bin = st.file_uploader("Hoặc tải tệp 07_archive.bin bất kỳ để giải nén độc lập", type=["bin"])
    if up_bin is not None:
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            tf.write(up_bin.read())
            tmp_p = Path(tf.name)
        dec = unpack_dermavision_archive(tmp_p)
        tmp_p.unlink(missing_ok=True)
        d1, d2, d3 = st.columns(3)
        d1.image(dec["sharpened"], caption=f"Giải nén ảnh xám ({dec['gray_codec']})", use_container_width=True)
        d2.image(dec["edge_map"], caption="Giải nén bản đồ biên (RLE)", use_container_width=True)
        d3.image(dec["roi_mask"], caption="Giải nén ROI Mask (RLE)", use_container_width=True)

# Cross-stage quantitative summary at bottom
st.subheader("Bảng tổng hợp chỉ số định lượng xuyên suốt M1 -> M6 (trên vùng da hợp lệ)")
prog_df = pd.DataFrame([
    {"Giai đoạn": "M1 — Ảnh xám gốc", "mu": m1_valid["mu"], "sigma2": m1_valid["sigma2"], "Entropy": m1_valid["entropy_E"], "G_textbook": m1_valid["G_textbook"]},
    {"Giai đoạn": "M2 — Quang học", "mu": m2_valid["mu"], "sigma2": m2_valid["sigma2"], "Entropy": m2_valid["entropy_E"], "G_textbook": m2_valid["G_textbook"]},
    {"Giai đoạn": f"M3 — {m3_method}", "mu": m3_valid["mu"], "sigma2": m3_valid["sigma2"], "Entropy": m3_valid["entropy_E"], "G_textbook": m3_valid["G_textbook"]},
    {"Giai đoạn": f"M4 — {m4_filter} {m4_ksize}x{m4_ksize}", "mu": m4_valid["mu"], "sigma2": m4_valid["sigma2"], "Entropy": m4_valid["entropy_E"], "G_textbook": m4_valid["G_textbook"]},
    {"Giai đoạn": f"M5 — {m5_filter}", "mu": m5_valid["mu"], "sigma2": m5_valid["sigma2"], "Entropy": m5_valid["entropy_E"], "G_textbook": m5_valid["G_textbook"]},
    {"Giai đoạn": "M6 — Laplacian Sharp", "mu": m6_valid["mu"], "sigma2": m6_valid["sigma2"], "Entropy": m6_valid["entropy_E"], "G_textbook": m6_valid["G_textbook"]},
])
st.dataframe(prog_df, use_container_width=True)
