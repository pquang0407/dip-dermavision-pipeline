"""DermaVision — Interactive 7-Module Live Tuning Laboratory (Streamlit).

Calls directly into modules/m01..m07 (single source of truth with main_pipeline.py).
Run: streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import struct

from PIL import Image, UnidentifiedImageError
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
from modules.m02_point_piecewise import run_roi_ablation_abcd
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

st.set_page_config(page_title="DermaVision · Xử lý ảnh", page_icon="🔬", layout="wide")
st.html("""
<style>
.block-container {max-width:1270px;padding-top:3.6rem}
[data-testid="stSidebar"] {min-width:313px}
[data-testid="stMetric"] {background:#f2f7f7;border:1px solid #dceae8;padding:12px 16px;border-radius:14px}
[data-testid="stMetricValue"] {color:#076b62;font-size:1.55rem;font-weight:650}
[data-testid="stImage"] img {border-radius:12px}
[data-baseweb="tab"] p {font-weight:600}
.dv {color:#08776c;letter-spacing:2px;font-size:12px;font-weight:750}
h1 {letter-spacing:-1.2px}
</style>""")
st.sidebar.markdown("### DermaVision")
st.sidebar.caption("NHÓM 02  /  XỬ LÝ ẢNH")
demo_imgs = sorted(p for p in RAW_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
names = ["Viền tối", "Chói sáng", "Tương phản thấp", "Ảnh mờ", "Ảnh rõ"]
src = st.sidebar.radio("Nguồn ảnh", ["Ảnh mẫu", "Tải ảnh lên"], horizontal=True)
if src == "Ảnh mẫu" and demo_imgs:
    choices = {f"{p.stem[:2]}  ·  {name}": p for p,name in zip(demo_imgs, names)}
    chosen = choices[st.sidebar.selectbox("Tình huống", list(choices))]
    img_bgr = cv2.imread(str(chosen))
    img_name = chosen.name
else:
    up = st.sidebar.file_uploader("Ảnh JPG hoặc PNG", type=["jpg","jpeg","png"])
    if not up:
        st.info("Chọn một ảnh trong thanh bên để bắt đầu.")
        st.stop()
    try:
        with Image.open(up) as src_img:
            if min(src_img.size) < 16 or max(src_img.size)>8192 or src_img.width*src_img.height>16000000:
                raise ValueError
            src_img.thumbnail((512,512))
            if min(src_img.size)<16:
                raise ValueError
            img_bgr = cv2.cvtColor(np.asarray(src_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        img_name = up.name
        st.sidebar.caption("Ảnh lớn được thu theo tỷ lệ, cạnh dài tối đa 512 px.")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError):
        st.error("Ảnh không hợp lệ. Chọn ảnh từ 16 px mỗi cạnh, tối đa 16 megapixel và 8192 px mỗi cạnh.")
        st.stop()
if img_bgr is None:
    st.error("Không đọc được ảnh. Vui lòng chọn lại.")
    st.stop()
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
ref_gray = cv2.imread(str(ROOT / "data" / "golden_ref.png"), cv2.IMREAD_GRAYSCALE)
tpl_gray = cv2.imread(str(ROOT / "data" / "template.png"), cv2.IMREAD_GRAYSCALE)

st.sidebar.markdown("#### Điều chỉnh thông số")
if st.sidebar.button("Khôi phục mặc định", width="stretch"):
    st.session_state.clear()
    st.rerun()

box = st.sidebar.expander("01   Đánh giá chất lượng")
dark_th = box.slider("Ngưỡng tối (mu <)", 40, 120, int(DEFAULT_THRESHOLDS["dark_mu_max"]))
bright_th = box.slider("Ngưỡng sáng (mu >)", 150, 230, int(DEFAULT_THRESHOLDS["bright_mu_min"]))
blur_th = box.slider("Ngưỡng mờ (G_tb <)", 0.004, 0.040, float(DEFAULT_THRESHOLDS["blur_g_textbook_max"]), 0.001, format="%.3f")

box = st.sidebar.expander("02   Gamma và vùng quan tâm")
use_auto_gamma = box.checkbox("Gamma tự động theo M1", value=True)
gamma_val = box.slider("Gamma thủ công", 0.30, 2.50, 1.00, 0.05, disabled=use_auto_gamma)
roi_method = box.selectbox("Phương án ROI", ["D", "C", "B", "A"], index=0)
slice_a = box.slider("Cận dưới A (khi chọn B)", 0, 200, 0, disabled=roi_method != "B")
slice_b = box.slider("Cận trên B (khi chọn B)", 10, 255, 90, disabled=roi_method != "B")

box = st.sidebar.expander("03   Phân bố mức xám")
m3_method = box.selectbox(
    "Phương pháp Histogram",
    ["masked_matching", "masked_he", "masked_matching_local", "clahe", "local_stat", "hist_matching", "global_he"],
)
m3_rule = box.selectbox("Quy tắc Matching", ["textbook", "nearest_cdf"])
clahe_clip = box.slider("CLAHE clip limit", 1.0, 6.0, 2.0, 0.5)

box = st.sidebar.expander("04   Lọc và đối sánh")
m4_filter = box.selectbox("Bộ lọc không gian", ["median", "gaussian", "binomial", "mean"])
m4_ksize = box.select_slider("Kích thước kernel", options=[3, 5, 7], value=3)
m4_sigma = box.slider("Gaussian sigma", 0.5, 3.0, 1.0, 0.1)
zncc_th = box.slider("Ngưỡng ZNCC", 0.30, 0.95, 0.85, 0.05)

box = st.sidebar.expander("05   Miền tần số")
m5_filter = box.selectbox("Bộ lọc tần số", ["gaussian_lp", "butterworth_lp", "ideal_lp", "gaussian_hp", "butterworth_hp", "ideal_hp"])
m5_pad = box.selectbox("Padding", ["reflect", "zero"])
m5_d0 = box.slider("Tần số cắt D0", 5.0, 100.0, 40.0, 5.0)
m5_order = box.slider("Bậc Butterworth", 1, 6, 2)

box = st.sidebar.expander("06   Làm nét và dò biên")
m6_alpha = box.slider("Hệ số làm nét Laplacian", 0.0, 1.2, 0.4, 0.1)
canny_lo = box.slider("Canny low_ratio", 0.03, 0.30, 0.12, 0.01)
canny_hi = box.slider("Canny high_ratio", 0.10, 0.60, 0.28, 0.02)


if roi_method == "B" and slice_a >= slice_b:
    st.warning("M2 · Cận dưới A phải nhỏ hơn cận trên B.")
    st.stop()
if canny_lo >= canny_hi:
    st.warning("M6 · Ngưỡng thấp của Canny phải nhỏ hơn ngưỡng cao.")
    st.stop()
st.sidebar.caption("Mặt nạ chỉ đánh dấu vùng cần quan sát. Không dùng để chẩn đoán.")
st.html('<div class="dv">DERMAVISION &nbsp; / &nbsp; PHÒNG THỰC HÀNH 02</div>')
st.title("Phân tích ảnh soi da")
st.caption(f"{img_name}   ·   {img_rgb.shape[1]} × {img_rgb.shape[0]} px   ·   Thay đổi tham số ở thanh bên để xem kết quả.")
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
@st.cache_data(max_entries=8, show_spinner=False)
def match(img_m4, tpl_gray, zncc_th):
    tm_cos = cosine_template_matching_whitebox(img_m4, tpl_gray, stride=4, min_corr_threshold=zncc_th, zero_mean=False)
    tm_zncc = zncc_template_matching_whitebox(img_m4, tpl_gray, stride=4, min_corr_threshold=zncc_th)

    return tm_cos, tm_zncc

tm_cos, tm_zncc = match(img_m4, tpl_gray, zncc_th)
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
def area(mask):
    return 100*np.count_nonzero((mask>0)&(valid_mask>0))/max(1,np.count_nonzero(valid_mask))

k = st.columns(4)
k[0].metric("Độ sáng vùng hợp lệ", f"{m1_valid['mu']:.1f} / 255")
k[1].metric("Gamma áp dụng", f"{m2_res['gamma_used']:.2f}")
k[2].metric("Diện tích ROI cuối", f"{area(roi_refined):.2f}%")
k[3].metric("Độ nét G sau M6", f"{m6_valid['G_textbook']:.4f}",f"{m6_valid['G_textbook']-m5_valid['G_textbook']:+.4f} so với M5")
tabs = st.tabs(["01  Chất lượng","02  Vùng ROI","03  Histogram","04  Lọc nhiễu","05  Fourier","06  Đường biên","07  Lưu trữ"])
with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.image(img_rgb, caption=f"Ảnh đầu vào ({img_name}, {gray.shape[1]}x{gray.shape[0]})", width="stretch")
    c2.image(gray, caption="Ảnh xám BT.601", width="stretch")
    c3.image(valid_mask, caption=f"Vùng hợp lệ · Viền tối {vig_info['vignette_border_pct']}%", width="stretch")
    tags = {"co_vien_den_ong_kinh":"Có viền tối", "qua_toi":"Thiếu sáng", "qua_sang":"Quá sáng",
            "tuong_phan_kem":"Tương phản thấp", "bi_mo":"Độ nét thấp", "thong_tin_thap":"Entropy thấp", "dat_chuan":"Trong ngưỡng"}
    st.info("  ·  ".join(tags.get(x,x) for x in m1_diag["status_tags"]))
    quality = pd.DataFrame([m1_full, m1_valid], index=["Toàn ảnh", "Vùng hợp lệ"])
    st.dataframe(quality[["mu","sigma2","entropy_E","G_textbook","dark_pixel_pct","bright_pixel_pct"]].rename(columns={
        "mu":"Độ sáng μ","sigma2":"Phương sai σ²","entropy_E":"Entropy (bit)",
        "G_textbook":"Độ nét G","dark_pixel_pct":"Tối (%)","bright_pixel_pct":"Sáng (%)"}), width="stretch")
    st.caption("M1 đo độ sáng trên vùng hợp lệ để tránh hiệu chỉnh sai do viền đen của ống kính.")

with tabs[1]:
    c1, c2, c3 = st.columns(3)
    c1.image(photo_m2, caption=f"Ảnh sau M2 (Gamma={m2_res['gamma_used']})", width="stretch")
    c2.image(roi_m2, caption=f"ROI Mask (Phương án {roi_method}, Otsu={m2_res['otsu_threshold']})", width="stretch")
    ov2 = img_rgb.copy()
    cnt2, _ = cv2.findContours(roi_m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov2, cnt2, -1, (0, 255, 80), 2)
    c3.image(ov2, caption=f"Overlay ROI ({roi_method})", width="stretch")
    abl_rows = [{"Phương án": k, **v} for k, v in m2_res["ablation_stats"].items()]
    st.dataframe(pd.DataFrame(abl_rows).rename(columns={"roi_pixels":"Pixel ROI","total_pixels":"Tổng pixel",
        "roi_area_pct_total":"% toàn ảnh","roi_area_pct_valid_skin":"% so với FOV","num_connected_components":"Số vùng"}),hide_index=True,width="stretch")
    st.caption("A · Phân vị   /   B · Khoảng mức xám   /   C · Otsu   /   D · Otsu kết hợp hình thái và chấm điểm")
    if area(roi_m2) < 1:
        st.warning("Vùng chọn dưới 1% diện tích hợp lệ. Kiểm tra đường bao trước khi sử dụng.")

with tabs[2]:
    c1, c2 = st.columns(2)
    c1.image(photo_m2, caption="Đầu vào M3 (02_photo.npy)", width="stretch")
    c2.image(img_m3, caption=f"Đầu ra M3 ({m3_method}, rule={m3_rule}, D_CDF={d_cdf_m3:.5f})", width="stretch")
    st.caption("Phân phối tích lũy theo mức xám · Trục ngang từ 0 đến 255")
    st.line_chart(pd.DataFrame({"Trước":compute_cdf_whitebox(photo_m2,valid_mask)[2],
        "Sau":compute_cdf_whitebox(img_m3,valid_mask)[2],"Tham chiếu":compute_cdf_whitebox(ref_gray)[2]}),
        color=["#8695AD","#008778","#DA8040"],height=245)

with tabs[3]:
    c1, c2, c3 = st.columns(3)
    c1.image(img_m3, caption="Đầu vào M4 (03_norm_local.npy)", width="stretch")
    c2.image(img_m4, caption=f"Sau lọc {m4_filter} {m4_ksize}x{m4_ksize}", width="stretch")
    vis_tm = cv2.cvtColor(img_m4, cv2.COLOR_GRAY2RGB)
    if tm_zncc["status"] == "OK":
        th, tw = tm_zncc["template_hw"]
        col_box = (0, 255, 80) if tm_zncc["accepted"] else (255, 60, 60)
        cv2.rectangle(vis_tm, (tm_zncc["best_x"], tm_zncc["best_y"]), (tm_zncc["best_x"] + tw, tm_zncc["best_y"] + th), col_box, 2)
    c3.image(vis_tm, caption=f"ZNCC={tm_zncc['max_corr']} ({tm_zncc['accepted']}) vs Cosine={tm_cos['max_corr']}", width="stretch")

    if tm_zncc["status"] == "TEMPLATE_TOO_LARGE":
        st.info("Ảnh nhỏ hơn mẫu đối sánh. Bỏ qua định vị mẫu.")
    # Live noise stress test
    noise_mode = st.radio("Thử nghiệm khử nhiễu trực tiếp", ["Salt & Pepper 5%", "Gaussian sigma=15"], horizontal=True)
    noisy = add_salt_pepper_noise(img_m3, 0.05, 42) if "Salt" in noise_mode else add_gaussian_noise(img_m3, 15.0, 42)
    den = f_map[m4_filter](noisy)
    _, p0 = compute_mse_psnr_whitebox(img_m3, noisy, valid_mask); s0 = compute_ssim_whitebox(img_m3, noisy, valid_mask)
    _, p1 = compute_mse_psnr_whitebox(img_m3, den, valid_mask); s1 = compute_ssim_whitebox(img_m3, den, valid_mask)
    left,right = st.columns(2)
    left.image(noisy, caption="Nhiễu mô phỏng",width="stretch")
    right.image(den,caption="Kết quả khử nhiễu",width="stretch")
    st.write(f"**Nhiễu gốc:** PSNR = `{p0:.2f} dB`, SSIM = `{s0:.4f}`  |  **Sau {m4_filter} {m4_ksize}x{m4_ksize}:** PSNR = **`{p1:.2f} dB`**, SSIM = **`{s1:.4f}`**")

with tabs[4]:
    c1, c2, c3 = st.columns(3)
    c1.image(img_m4, caption="Đầu vào M5 (04_spatial_clean.npy)", width="stretch")
    c2.image(spec_m5, caption="Phổ biên độ Log Fourier 2D (spectrum.png)", width="stretch")
    c3.image(img_m5, caption=f"Sau {m5_filter} (D0={m5_d0}, pad={m5_pad})", width="stretch")

with tabs[5]:
    c1, c2, c3 = st.columns(3)
    c1.image(img_m6, caption=f"Laplacian Sharpened (alpha={m6_alpha}, G_tb={m6_valid['G_textbook']:.5f})", width="stretch")
    c2.image(e_can, caption="White-box Canny (4-Dir NMS + Hysteresis)", width="stretch")
    c3.image(overlay_rgb, caption=f"Overlay ({ref_info['source_used']}, Dice_M6_M2={ref_info['dice_m6_vs_m2']})", width="stretch")
    if ref_info["source_used"].startswith("M2"):
        st.warning("Biên M6 chưa đủ tin cậy. Hệ thống giữ mặt nạ M2. Dice đo độ trùng giữa hai bước.")
    else:
        st.success("Đã cập nhật vùng ROI theo biên Canny.")
    with st.expander("Đặc trưng hình học của vùng được chọn"):
        st.json(geom)
    if st.checkbox("So sánh sáu toán tử dò biên"):
        detectors = [("Roberts", roberts_edge_whitebox(img_m6)), ("Sobel", sobel_edge_whitebox(img_m6)[0]),
                     ("Prewitt", prewitt_edge_whitebox(img_m6)), ("Kirsch", kirsch_edge_whitebox(img_m6)),
                     ("Laplace", laplace_edge_whitebox(img_m6)), ("Canny", e_can)]
        for i,(name,edge) in enumerate(detectors):
            if i%3 == 0:
                cols = st.columns(3)
            cols[i%3].image(np.where(valid_mask>0,edge,0),caption=name,width="stretch")
    st.download_button("Tải ảnh đánh dấu ROI",cv2.imencode(".png",overlay_rgb[:,:,::-1])[1].tobytes(),"roi.png","image/png")

@st.cache_data(max_entries=6, show_spinner=False)
def compress(roi_refined, e_can, img_m6):
    roi_b, r_roi = evaluate_codec("RLE_Row (ROI)", roi_refined, lambda a: rle_encode_whitebox(a, "C"), rle_decode_whitebox)
    edg_b, r_edg = evaluate_codec("RLE_Row (Edges)", e_can, lambda a: rle_encode_whitebox(a, "C"), rle_decode_whitebox)
    huf_b, r_huf = evaluate_codec("Huffman (Sharpened)", img_m6, huffman_encode_whitebox, huffman_decode_whitebox)
    lzw_b, r_lzw = evaluate_codec("LZW (Sharpened)", img_m6, lzw_encode_whitebox, lzw_decode_whitebox)
    best_gc = "Huffman" if len(huf_b) <= len(lzw_b) else "LZW"
    arch_blob = pack_dermavision_archive(roi_b, edg_b, huf_b if best_gc == "Huffman" else lzw_b, best_gc)
    return arch_blob, best_gc, [r_roi,r_edg,r_huf,r_lzw]

with tabs[6]:
    arch_blob, best_gc, stats = compress(roi_refined, e_can, img_m6)
    original = 3*gray.size
    st.markdown(f"**{best_gc} + RLE** · {original:,} → {len(arch_blob):,} byte · Cr = {original/len(arch_blob):.2f} · Tiết kiệm {100*(1-len(arch_blob)/original):.2f}%")
    st.dataframe(pd.DataFrame(stats).rename(columns={"codec":"Bộ mã","orig_bytes":"Gốc (B)","comp_bytes":"Nén (B)",
        "Dr_pct":"Giảm (%)","encode_ms":"Nén (ms)","decode_ms":"Giải mã (ms)","lossless_exact":"Khớp"}),hide_index=True,width="stretch")
    st.download_button("Tải tệp nén đa khối 07_archive.bin", data=arch_blob, file_name="07_archive.bin", mime="application/octet-stream")

    up_bin = st.file_uploader("Hoặc tải tệp 07_archive.bin bất kỳ để giải nén độc lập", type=["bin"])
    if up_bin is not None:
        try:
            with tempfile.TemporaryDirectory() as td:
                tmp_p = Path(td) / "image.bin"
                tmp_p.write_bytes(up_bin.getvalue())
                dec = unpack_dermavision_archive(tmp_p, max_pixels=512*512)
        except (ValueError, KeyError, IndexError, struct.error, OSError):
            st.error("Tệp hỏng, sai định dạng DermaVision hoặc vượt giới hạn 262.144 điểm ảnh.")
        else:
            d1, d2, d3 = st.columns(3)
            d1.image(dec["sharpened"], caption=f"Giải nén ảnh xám ({dec['gray_codec']})", width="stretch")
            d2.image(dec["edge_map"], caption="Giải nén bản đồ biên (RLE)", width="stretch")
            d3.image(dec["roi_mask"], caption="Giải nén ROI Mask (RLE)", width="stretch")

# Cross-stage quantitative summary at bottom
st.subheader("Diễn biến chất lượng ảnh")
prog_df = pd.DataFrame([
    {"Giai đoạn": "M1 — Ảnh xám gốc", "mu": m1_valid["mu"], "sigma2": m1_valid["sigma2"], "Entropy": m1_valid["entropy_E"], "G_textbook": m1_valid["G_textbook"]},
    {"Giai đoạn": "M2 — Quang học", "mu": m2_valid["mu"], "sigma2": m2_valid["sigma2"], "Entropy": m2_valid["entropy_E"], "G_textbook": m2_valid["G_textbook"]},
    {"Giai đoạn": f"M3 — {m3_method}", "mu": m3_valid["mu"], "sigma2": m3_valid["sigma2"], "Entropy": m3_valid["entropy_E"], "G_textbook": m3_valid["G_textbook"]},
    {"Giai đoạn": f"M4 — {m4_filter} {m4_ksize}x{m4_ksize}", "mu": m4_valid["mu"], "sigma2": m4_valid["sigma2"], "Entropy": m4_valid["entropy_E"], "G_textbook": m4_valid["G_textbook"]},
    {"Giai đoạn": f"M5 — {m5_filter}", "mu": m5_valid["mu"], "sigma2": m5_valid["sigma2"], "Entropy": m5_valid["entropy_E"], "G_textbook": m5_valid["G_textbook"]},
    {"Giai đoạn": "M6 — Laplacian Sharp", "mu": m6_valid["mu"], "sigma2": m6_valid["sigma2"], "Entropy": m6_valid["entropy_E"], "G_textbook": m6_valid["G_textbook"]},
])
st.dataframe(prog_df.rename(columns={"mu":"Độ sáng μ","sigma2":"Phương sai σ²","G_textbook":"Độ nét G"}), width="stretch", hide_index=True)
st.download_button("Xuất bảng chỉ số CSV",prog_df.to_csv(index=False).encode("utf-8-sig"),"dermavision.csv","text/csv")
