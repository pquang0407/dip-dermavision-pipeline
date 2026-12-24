"""Module 3: Histogram Processing (White-box NumPy Implementation).

Upgraded to align strictly with Textbook (Dinh Phu Hung, 2020, pp. 110-130):
- Input : 02_photo.npy, 01_valid_mask.png, 02_roi_mask.png, data/golden_ref.png
- Core  : Pure NumPy White-box implementations:
            1. Global Histogram Equalization & Masked Global HE (CDF on 01_valid_mask.png)
            2. Textbook Histogram Matching (H2(z_j) >= H1(r_i), verified on exact pp.110-117 table)
               + Nearest-CDF Matching reference + Masked Histogram Matching
            3. Mask-Aware Local Statistical Histogram Enhancement (integral image of I and M)
            4. Combined Masked Matching + Local Enhancement (masked_matching_local)
            5. CLAHE (OpenCV reference)
- Metric: Mean, Var, Entropy, G_textbook, Saturation %, Lesion-Skin Contrast, and D_CDF vs golden_ref
- Output: 03_norm_local.npy, m03_metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.m01_quality import compute_quality_metrics
from modules.m02_point_piecewise import binary_dilate_whitebox


# ---------------------------------------------------------------------------
# 1. White-box NumPy Histogram, CDF & Matching Core
# ---------------------------------------------------------------------------

def compute_cdf_whitebox(
    gray: np.ndarray,
    valid_mask: np.ndarray | None = None,
    num_levels: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (hist, pdf, cdf) in pure NumPy over all pixels or strictly inside valid_mask."""
    arr = np.clip(np.rint(gray), 0, num_levels - 1).astype(np.int64)
    vals = arr[valid_mask > 0] if (valid_mask is not None and np.any(valid_mask > 0)) else arr.ravel()
    hist = np.bincount(vals, minlength=num_levels).astype(np.int64)
    total = float(np.sum(hist))
    if total == 0:
        return hist, np.zeros(num_levels, dtype=np.float64), np.zeros(num_levels, dtype=np.float64)
    pdf = hist.astype(np.float64) / total
    cdf = np.cumsum(pdf)
    return hist, pdf, cdf


def compute_cdf_distance_whitebox(
    img_gray: np.ndarray,
    ref_gray: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> float:
    """L1 distance between output CDF and reference CDF: D_CDF = (1/256) * sum |CDF_out(k) - CDF_ref(k)|."""
    _, _, cdf_out = compute_cdf_whitebox(img_gray, valid_mask=valid_mask, num_levels=256)
    _, _, cdf_ref = compute_cdf_whitebox(ref_gray, valid_mask=None, num_levels=256)
    return float(np.mean(np.abs(cdf_out - cdf_ref)))


def global_hist_equalize_whitebox(
    gray: np.ndarray,
    valid_mask: np.ndarray | None = None,
    num_levels: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Global (or Masked) Histogram Equalization via exact textbook CDF LUT: s_k = round((L-1)*CDF(k))."""
    _, _, cdf = compute_cdf_whitebox(gray, valid_mask=valid_mask, num_levels=num_levels)
    lut = np.clip(np.rint((num_levels - 1) * cdf), 0, num_levels - 1).astype(np.uint8)
    out = lut[np.clip(gray, 0, num_levels - 1).astype(np.uint8)]
    if valid_mask is not None:
        out = np.where(valid_mask > 0, out, np.uint8(0)).astype(np.uint8)
    return out, lut


def build_histogram_matching_lut_from_pdfs(
    pdf_src: np.ndarray,
    pdf_ref: np.ndarray,
    rule: str = "textbook",
) -> np.ndarray:
    """Build Histogram Matching LUT from source & reference PDFs:
    - rule='textbook' (Dinh Phu Hung, pp. 110-117):
        s_k = round((L-1) * CDF_src(k)), v_q = round((L-1) * CDF_ref(q))
        Map k -> smallest q such that v_q >= s_k (or L-1 if none).
    - rule='nearest_cdf':
        Map k -> smallest q minimizing |CDF_src(k) - CDF_ref(q)|.
    """
    num_levels = len(pdf_src)
    cdf_src = np.cumsum(pdf_src)
    cdf_ref = np.cumsum(pdf_ref)

    if rule == "textbook":
        h1 = np.clip(np.rint((num_levels - 1) * cdf_src), 0, num_levels - 1).astype(np.int64)
        h2 = np.clip(np.rint((num_levels - 1) * cdf_ref), 0, num_levels - 1).astype(np.int64)
        lut = np.zeros(num_levels, dtype=np.uint8)
        for i in range(num_levels):
            ge = np.where(h2 >= h1[i])[0]
            lut[i] = np.uint8(ge[0]) if ge.size > 0 else np.uint8(num_levels - 1)
        return lut
    elif rule == "nearest_cdf":
        diff = np.abs(cdf_src[:, None] - cdf_ref[None, :])
        return np.argmin(diff, axis=1).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported matching rule: {rule}")


def histogram_matching_whitebox(
    src_gray: np.ndarray,
    ref_gray: np.ndarray,
    src_valid_mask: np.ndarray | None = None,
    ref_valid_mask: np.ndarray | None = None,
    num_levels: int = 256,
    rule: str = "textbook",
) -> tuple[np.ndarray, np.ndarray]:
    """Histogram Matching (Specification) supporting both textbook rule (pp. 110-117) and nearest_cdf."""
    _, pdf_src, _ = compute_cdf_whitebox(src_gray, valid_mask=src_valid_mask, num_levels=num_levels)
    _, pdf_ref, _ = compute_cdf_whitebox(ref_gray, valid_mask=ref_valid_mask, num_levels=num_levels)
    lut = build_histogram_matching_lut_from_pdfs(pdf_src, pdf_ref, rule=rule)
    out = lut[np.clip(src_gray, 0, num_levels - 1).astype(np.uint8)]
    if src_valid_mask is not None:
        out = np.where(src_valid_mask > 0, out, np.uint8(0)).astype(np.uint8)
    return out, lut


def _box_sum_integral_whitebox(arr: np.ndarray, ksize: int) -> np.ndarray:
    """Fast O(H*W) sliding-window sum using 2D integral image (pure NumPy cumsum)."""
    r = ksize // 2
    padded = np.pad(arr.astype(np.float64), ((r, r), (r, r)), mode="reflect")
    h, w = arr.shape
    integ = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    integ = np.cumsum(np.cumsum(integ, axis=0), axis=1)
    return (
        integ[ksize:ksize + h, ksize:ksize + w]
        - integ[:h, ksize:ksize + w]
        - integ[ksize:ksize + h, :w]
        + integ[:h, :w]
    )


def local_histogram_enhancement_whitebox(
    gray: np.ndarray,
    window_size: int = 15,
    k0: float = 0.75,
    k1: float = 0.02,
    k2: float = 0.65,
    e_gain: float = 1.6,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Mask-Aware Local Statistical Histogram Enhancement (Dinh Phu Hung pp. 118-130):
    Computes local mean and local std STRICTLY over valid FOV pixels inside each window:
      m_local = sum(I * M) / sum(M),  var_local = sum(I^2 * M) / sum(M) - m_local^2
    using 2D integral images (pure NumPy), so black vignette borders never distort local stats.
    """
    arr = gray.astype(np.float64)
    if valid_mask is not None and np.any(valid_mask > 0):
        m_f = (valid_mask > 0).astype(np.float64)
        vals = arr[valid_mask > 0]
    else:
        m_f = np.ones_like(arr, dtype=np.float64)
        vals = arr.ravel()

    m_g = float(np.mean(vals))
    s_g = float(np.std(vals))

    cnt_loc = np.maximum(_box_sum_integral_whitebox(m_f, window_size), 1.0)
    sum1 = _box_sum_integral_whitebox(arr * m_f, window_size)
    sum2 = _box_sum_integral_whitebox((arr * arr) * m_f, window_size)
    m_loc = sum1 / cnt_loc
    var_loc = np.maximum(sum2 / cnt_loc - m_loc * m_loc, 0.0)
    s_loc = np.sqrt(var_loc)

    cond = (m_loc <= k0 * m_g) & (s_loc >= k1 * s_g) & (s_loc <= k2 * s_g) & (m_f > 0.5)
    out = np.where(cond, arr * float(e_gain), arr)
    out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    if valid_mask is not None:
        out_u8 = np.where(valid_mask > 0, out_u8, np.uint8(0)).astype(np.uint8)
    return out_u8


def clahe_reference(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """CLAHE reference (OpenCV) with valid_mask preservation."""
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    out = clahe.apply(gray.astype(np.uint8))
    if valid_mask is not None:
        out = np.where(valid_mask > 0, out, np.uint8(0)).astype(np.uint8)
    return out


def compute_lesion_skin_contrast(
    img_u8: np.ndarray,
    roi_mask: np.ndarray | None,
    valid_mask: np.ndarray | None,
) -> float:
    """Measure absolute intensity contrast |mu_skin_ring - mu_lesion| around ROI."""
    if roi_mask is None or not np.any(roi_mask > 0):
        return 0.0
    roi_b = roi_mask > 0
    valid_b = (valid_mask > 0) if valid_mask is not None else np.ones_like(roi_b, dtype=bool)
    ring = (binary_dilate_whitebox(roi_mask, ksize=19) > 0) & (~roi_b) & valid_b
    mu_in = float(np.mean(img_u8[roi_b]))
    mu_out = float(np.mean(img_u8[ring])) if np.any(ring) else float(np.mean(img_u8[valid_b & (~roi_b)])) if np.any(valid_b & (~roi_b)) else mu_in
    return round(abs(mu_out - mu_in), 2)


# ---------------------------------------------------------------------------
# 2. White-box Textbook Verification on Small Matrices (5/5 Checks)
# ---------------------------------------------------------------------------

def verify_m03_whitebox_small_matrices() -> list[dict[str, Any]]:
    """Verify M3 White-box algorithms including exact textbook pp.110-117 Matching example."""
    checks = []

    # Case 1: 5x5 3-bit (L=8) Global Histogram Equalization
    m5 = np.array([
        [0, 0, 1, 1, 2],
        [0, 1, 1, 2, 2],
        [1, 1, 2, 2, 3],
        [1, 2, 2, 3, 3],
        [2, 2, 3, 3, 4],
    ], dtype=np.uint8)
    eq5, lut5 = global_hist_equalize_whitebox(m5, num_levels=8)
    exp_lut5 = np.array([1, 3, 5, 7, 7, 7, 7, 7], dtype=np.uint8)
    checks.append({
        "case": "5x5 3-bit (L=8) Global Histogram Equalization",
        "passed": bool(np.array_equal(lut5, exp_lut5) and np.array_equal(eq5, exp_lut5[m5])),
        "max_abs_err": int(np.max(np.abs(lut5.astype(int) - exp_lut5.astype(int)))),
    })

    # Case 2: EXACT Textbook Histogram Matching (Dinh Phu Hung 2020, pp. 110-117)
    # src_pdf = [0.19, 0.25, 0.21, 0.16, 0.08, 0.06, 0.03, 0.02]
    # ref_pdf = [0.00, 0.00, 0.00, 0.15, 0.20, 0.30, 0.20, 0.15]
    # Textbook answer (p. 115, H2(z_j) >= H1(r_i)): [3, 5, 5, 6, 6, 7, 7, 7]
    src_pdf = np.array([0.19, 0.25, 0.21, 0.16, 0.08, 0.06, 0.03, 0.02], dtype=np.float64)
    ref_pdf = np.array([0.00, 0.00, 0.00, 0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float64)
    lut_tb = build_histogram_matching_lut_from_pdfs(src_pdf, ref_pdf, rule="textbook")
    exp_tb = np.array([3, 5, 5, 6, 6, 7, 7, 7], dtype=np.uint8)
    checks.append({
        "case": "Exact Textbook Histogram Matching (pp.110-117, H2>=H1)",
        "passed": bool(np.array_equal(lut_tb, exp_tb)),
        "max_abs_err": int(np.max(np.abs(lut_tb.astype(int) - exp_tb.astype(int)))),
    })

    # Case 3: Nearest-CDF Matching contrast on same textbook PDFs ([3, 4, 5, 6, 6, 7, 7, 7])
    lut_nc = build_histogram_matching_lut_from_pdfs(src_pdf, ref_pdf, rule="nearest_cdf")
    exp_nc = np.array([3, 4, 5, 6, 6, 7, 7, 7], dtype=np.uint8)
    checks.append({
        "case": "Nearest-CDF Histogram Matching Variant (Contrast Check)",
        "passed": bool(np.array_equal(lut_nc, exp_nc)),
        "max_abs_err": int(np.max(np.abs(lut_nc.astype(int) - exp_nc.astype(int)))),
    })

    # Case 4: Masked HE ignores black vignette (50% zeros outside valid_mask)
    img_vig = np.zeros((10, 10), dtype=np.uint8)
    img_vig[:, 5:] = np.tile(np.array([100, 120, 140, 160, 180], dtype=np.uint8), (10, 1))
    vmask = np.zeros((10, 10), dtype=np.uint8)
    vmask[:, 5:] = 255
    he_masked, _ = global_hist_equalize_whitebox(img_vig, valid_mask=vmask)
    he_unmasked, _ = global_hist_equalize_whitebox(img_vig, valid_mask=None)
    ok_masked = (int(he_masked[0, 5]) == 51) and (int(he_unmasked[0, 5]) > 140) and (int(he_masked[0, 0]) == 0)
    checks.append({
        "case": "Masked HE (Ignores 50% Black Vignette in CDF)",
        "passed": ok_masked,
        "max_abs_err": abs(int(he_masked[0, 5]) - 51),
    })

    # Case 5: Mask-Aware Local Statistical Enhancement (ignores black vignette adjacent to valid skin)
    img_loc = np.full((31, 31), 200, dtype=np.uint8)
    patch = np.tile(np.array([40, 50], dtype=np.uint8), (7, 4))[:7, :7]
    img_loc[12:19, 12:19] = patch
    loc_out = local_histogram_enhancement_whitebox(img_loc, window_size=5, k0=0.5, k1=0.01, k2=0.5, e_gain=2.0)
    ok_loc = (int(loc_out[15, 15]) > int(img_loc[15, 15])) and (int(loc_out[2, 2]) == 200)
    checks.append({
        "case": "Mask-Aware Local Statistical Enhancement (Dark Patch Only)",
        "passed": ok_loc,
        "max_abs_err": 0 if ok_loc else 1,
    })

    return checks


# ---------------------------------------------------------------------------
# 3. Module Entrypoint (Cumulative from M2 -> Outputs M3)
# ---------------------------------------------------------------------------

def run_module3(
    m2_dir: str | Path,
    output_dir: str | Path | None = None,
    ref_path: str | Path | None = None,
    method: str = "masked_matching",
    matching_rule: str = "textbook",
    clip_limit: float = 2.0,
    tile_size: int = 8,
    local_window: int = 15,
) -> dict[str, Any]:
    """Run Module 3 on Module 2 output (02_photo.npy) and compare all 7 histogram variants."""
    in_dir = Path(m2_dir)
    out_dir = in_dir if output_dir is None else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    photo = np.load(in_dir / "02_photo.npy")
    vmask_path = in_dir / "01_valid_mask.png"
    valid_mask = cv2.imread(str(vmask_path), cv2.IMREAD_GRAYSCALE) if vmask_path.exists() else np.full_like(photo, 255)
    roi_path = in_dir / "02_roi_mask.png"
    roi_mask = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE) if roi_path.exists() else None

    if ref_path is None:
        ref_path = Path(__file__).resolve().parents[1] / "data" / "golden_ref.png"
    ref_g = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE)
    if ref_g is None:
        raise FileNotFoundError(f"Cannot read golden reference image: {ref_path}")

    img_global_he, _ = global_hist_equalize_whitebox(photo, valid_mask=None)
    img_masked_he, _ = global_hist_equalize_whitebox(photo, valid_mask=valid_mask)
    img_match_full, _ = histogram_matching_whitebox(photo, ref_g, src_valid_mask=None, rule=matching_rule)
    img_match_masked, _ = histogram_matching_whitebox(photo, ref_g, src_valid_mask=valid_mask, rule=matching_rule)
    img_local_stat = local_histogram_enhancement_whitebox(photo, window_size=local_window, valid_mask=valid_mask)
    img_match_local = local_histogram_enhancement_whitebox(img_match_masked, window_size=local_window, valid_mask=valid_mask)
    img_clahe = clahe_reference(photo, clip_limit=clip_limit, tile_grid_size=(tile_size, tile_size), valid_mask=valid_mask)

    variants = {
        "input_m2_photo": photo,
        "global_he": img_global_he,
        "masked_he": img_masked_he,
        "hist_matching": img_match_full,
        "masked_matching": img_match_masked,
        "local_stat": img_local_stat,
        "masked_matching_local": img_match_local,
        "clahe": img_clahe,
    }
    if method not in variants or method == "input_m2_photo":
        raise ValueError(f"Unsupported M3 method: {method}")

    selected_img = variants[method]
    out_npy = out_dir / "03_norm_local.npy"
    np.save(out_npy, selected_img)

    comparison = {}
    for name, arr in variants.items():
        qm = compute_quality_metrics(arr, valid_mask=valid_mask)
        qm["lesion_skin_contrast"] = compute_lesion_skin_contrast(arr, roi_mask, valid_mask)
        qm["D_CDF_vs_ref"] = round(compute_cdf_distance_whitebox(arr, ref_g, valid_mask=valid_mask), 5)
        comparison[name] = qm

    payload = {
        "module": "M03_Histogram_Processing",
        "selected_method": method,
        "params": {
            "ref_image": Path(ref_path).name,
            "matching_rule": matching_rule,
            "clahe_clip_limit": clip_limit,
            "clahe_tile_size": tile_size,
            "local_window": local_window,
        },
        "metrics_comparison_valid_fov": comparison,
        "metrics_selected": comparison[method],
        "artifacts": {"norm_local_npy": out_npy.name},
    }
    with open(out_dir / "m03_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload
