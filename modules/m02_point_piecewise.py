"""Module 2: Photometric Enhancement & ROI Extraction (White-box NumPy + LUT + A/B/C/D Ablation).

Upgraded to fix vignette leakage and fragmented percentile ROI while preserving all
required textbook LUT point/piecewise transforms:
- Input : 01_gray.npy, 01_valid_mask.png, qa_baseline.json (from Module 1)
- Core  :
    1. Pure NumPy 256-entry Look-Up Tables (LUT):
       Negative, Logarithmic, Gamma, Contrast Stretching (2%-98% on valid FOV),
       Intensity-Level Slicing Type 1 (binary) & Type 2 (preserve background)
    2. Pure NumPy Classical ROI Pipeline with 4-method Ablation (A, B, C, D):
       - Method A: Legacy Gamma + Stretch + 25th-percentile Slicing (gray < 15 cut)
       - Method B: Valid-FOV mask + Valid-FOV Adaptive Gamma + Stretch + Slicing
       - Method C: Method B + Pure-NumPy Otsu Thresholding inside valid FOV
       - Method D (Primary): Method C + Pure-NumPy Morphological Opening/Closing
         + Hole Filling + Connected-Component Candidate Scoring (local ring contrast,
         border-touch penalty, area plausibility, gentle interior prior)
- Verify: White-box verification on small textbook matrices (LUT + Otsu + Morphology) + LUT benchmark
- Output: 02_photo.npy, 02_roi_mask.png, m02_metrics.json
"""

from __future__ import annotations

from collections import deque
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.m01_quality import compute_quality_metrics, conv2d_same_reflect_whitebox


# ---------------------------------------------------------------------------
# 1. White-box LUT Builders & Applicator (Pure NumPy)
# ---------------------------------------------------------------------------

def apply_lut_whitebox(gray: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Apply a 256-entry uint8 Look-Up Table via O(1) per-pixel NumPy indexing."""
    if lut.shape != (256,):
        raise ValueError(f"LUT must have shape (256,), got {lut.shape}")
    return lut[gray.astype(np.uint8)]


def build_negative_lut() -> np.ndarray:
    """Negative transform LUT: s = 255 - r."""
    return (255 - np.arange(256, dtype=np.int32)).astype(np.uint8)


def build_log_lut(c: float | None = None) -> np.ndarray:
    """Logarithmic transform LUT: s = c * log(1 + r)."""
    r = np.arange(256, dtype=np.float64)
    scale = (255.0 / np.log1p(255.0)) if c is None else float(c)
    return np.clip(np.rint(scale * np.log1p(r)), 0, 255).astype(np.uint8)


def build_gamma_lut(gamma: float) -> np.ndarray:
    """Power-law (Gamma) transform LUT: s = 255 * (r / 255)^gamma."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    r = np.arange(256, dtype=np.float64) / 255.0
    return np.clip(np.rint(255.0 * np.power(r, float(gamma))), 0, 255).astype(np.uint8)


def build_contrast_stretch_lut(
    gray: np.ndarray,
    p_low: float = 2.0,
    p_high: float = 98.0,
    valid_mask: np.ndarray | None = None,
    ignore_dark_border: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Build piecewise-linear Contrast Stretching LUT mapping [r_low, r_high] -> [0, 255]."""
    if valid_mask is not None and np.sum(valid_mask > 0) > 100:
        sample = gray[valid_mask > 0]
    elif ignore_dark_border:
        valid = gray[gray >= 15]
        sample = valid if valid.size > 100 else gray.ravel()
    else:
        sample = gray.ravel()

    r_low = float(np.percentile(sample, p_low))
    r_high = float(np.percentile(sample, p_high))
    r = np.arange(256, dtype=np.float64)
    if r_high <= r_low:
        return r.astype(np.uint8), r_low, r_high

    s = (r - r_low) * (255.0 / (r_high - r_low))
    return np.clip(np.rint(s), 0, 255).astype(np.uint8), r_low, r_high


def build_intensity_slice_lut(
    low: int,
    high: int,
    mode: int = 1,
    highlight_val: int = 255,
) -> np.ndarray:
    """Intensity-Level Slicing LUT:
    - mode=1 (Type 1 - binary): s = highlight_val if low <= r <= high else 0
    - mode=2 (Type 2 - preserve background): s = highlight_val if low <= r <= high else r
    """
    r = np.arange(256, dtype=np.uint8)
    mask = (r >= int(low)) & (r <= int(high))
    if mode == 1:
        s = np.where(mask, np.uint8(highlight_val), np.uint8(0))
    elif mode == 2:
        s = np.where(mask, np.uint8(highlight_val), r)
    else:
        raise ValueError("mode must be 1 or 2")
    return s.astype(np.uint8)


def negative_transform(gray: np.ndarray) -> np.ndarray:
    return apply_lut_whitebox(gray, build_negative_lut())


def log_transform(gray: np.ndarray, c: float | None = None) -> np.ndarray:
    return apply_lut_whitebox(gray, build_log_lut(c=c))


def gamma_transform(gray: np.ndarray, gamma: float) -> np.ndarray:
    return apply_lut_whitebox(gray, build_gamma_lut(gamma))


def contrast_stretch(
    gray: np.ndarray,
    p_low: float = 2.0,
    p_high: float = 98.0,
    valid_mask: np.ndarray | None = None,
    ignore_dark_border: bool = False,
) -> tuple[np.ndarray, float, float]:
    lut, r_low, r_high = build_contrast_stretch_lut(
        gray, p_low=p_low, p_high=p_high, valid_mask=valid_mask, ignore_dark_border=ignore_dark_border
    )
    return apply_lut_whitebox(gray, lut), r_low, r_high


def intensity_slice(gray: np.ndarray, low: int, high: int, mode: int = 1) -> np.ndarray:
    return apply_lut_whitebox(gray, build_intensity_slice_lut(low, high, mode=mode))


# ---------------------------------------------------------------------------
# 2. Pure NumPy Classical Otsu, Morphology & Connected Components
# ---------------------------------------------------------------------------

def gaussian_smooth_5x5_whitebox(gray: np.ndarray) -> np.ndarray:
    """Pure NumPy 5x5 binomial Gaussian approximation for pre-thresholding noise suppression."""
    k1d = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
    k2d = np.outer(k1d, k1d)
    return np.clip(np.rint(conv2d_same_reflect_whitebox(gray, k2d)), 0, 255).astype(np.uint8)


def otsu_threshold_whitebox(gray: np.ndarray, valid_mask: np.ndarray | None = None) -> int:
    """Pure NumPy Otsu thresholding maximizing between-class variance inside valid_mask."""
    vals = gray[valid_mask > 0] if (valid_mask is not None and np.any(valid_mask > 0)) else gray.ravel()
    hist = np.bincount(vals.astype(np.uint8), minlength=256).astype(np.float64)
    total = float(np.sum(hist))
    if total == 0:
        return 128

    probs = hist / total
    bins = np.arange(256, dtype=np.float64)
    omega0 = np.cumsum(probs)
    omega1 = 1.0 - omega0
    mu_cum = np.cumsum(probs * bins)
    mu_total = mu_cum[-1]

    valid = (omega0 > 1e-12) & (omega1 > 1e-12)
    sigma_b2 = np.zeros(256, dtype=np.float64)
    mu0 = np.zeros(256, dtype=np.float64)
    mu1 = np.zeros(256, dtype=np.float64)
    mu0[valid] = mu_cum[valid] / omega0[valid]
    mu1[valid] = (mu_total - mu_cum[valid]) / omega1[valid]
    sigma_b2[valid] = omega0[valid] * omega1[valid] * ((mu0[valid] - mu1[valid]) ** 2)

    return int(np.argmax(sigma_b2))


def binary_erode_whitebox(mask_u8: np.ndarray, ksize: int = 3) -> np.ndarray:
    r = ksize // 2
    m = mask_u8 > 0
    h, w = m.shape
    padded = np.pad(m, ((r, r), (r, r)), mode="constant", constant_values=False)
    out = np.ones((h, w), dtype=bool)
    for dy in range(ksize):
        for dx in range(ksize):
            out &= padded[dy:dy + h, dx:dx + w]
    return np.where(out, np.uint8(255), np.uint8(0))


def binary_dilate_whitebox(mask_u8: np.ndarray, ksize: int = 3) -> np.ndarray:
    r = ksize // 2
    m = mask_u8 > 0
    h, w = m.shape
    padded = np.pad(m, ((r, r), (r, r)), mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    for dy in range(ksize):
        for dx in range(ksize):
            out |= padded[dy:dy + h, dx:dx + w]
    return np.where(out, np.uint8(255), np.uint8(0))


def binary_open_whitebox(mask_u8: np.ndarray, ksize: int = 3) -> np.ndarray:
    return binary_dilate_whitebox(binary_erode_whitebox(mask_u8, ksize), ksize)


def binary_close_whitebox(mask_u8: np.ndarray, ksize: int = 5) -> np.ndarray:
    return binary_erode_whitebox(binary_dilate_whitebox(mask_u8, ksize), ksize)


def fill_holes_whitebox(mask_u8: np.ndarray) -> np.ndarray:
    """Fill internal holes in binary mask via border-seeded background BFS."""
    fg = mask_u8 > 0
    h, w = fg.shape
    bg_ext = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            if not fg[y, x] and not bg_ext[y, x]:
                bg_ext[y, x] = True
                q.append((y, x))
    for y in range(1, h - 1):
        for x in (0, w - 1):
            if not fg[y, x] and not bg_ext[y, x]:
                bg_ext[y, x] = True
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not fg[ny, nx] and not bg_ext[ny, nx]:
                bg_ext[ny, nx] = True
                q.append((ny, nx))
    return np.where(~bg_ext, np.uint8(255), np.uint8(0))


def connected_components_whitebox(mask_u8: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """4-connected component labeling via pure Python/NumPy BFS."""
    fg = mask_u8 > 0
    h, w = fg.shape
    labels = np.zeros((h, w), dtype=np.int32)
    stats: list[dict[str, Any]] = []
    cid = 0

    for y in range(h):
        for x in range(w):
            if fg[y, x] and labels[y, x] == 0:
                cid += 1
                q: deque[tuple[int, int]] = deque([(y, x)])
                labels[y, x] = cid
                area = 0
                sum_y = 0.0
                sum_x = 0.0
                border_px = 0
                while q:
                    cy, cx = q.popleft()
                    area += 1
                    sum_y += cy
                    sum_x += cx
                    if cy == 0 or cy == h - 1 or cx == 0 or cx == w - 1:
                        border_px += 1
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and fg[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = cid
                            q.append((ny, nx))
                stats.append({
                    "id": cid,
                    "area": area,
                    "cy": sum_y / area,
                    "cx": sum_x / area,
                    "border_px": border_px,
                })
    return labels, stats


def select_best_lesion_component(
    mask_u8: np.ndarray,
    photo: np.ndarray,
    valid_mask: np.ndarray,
    pre_morph_mask: np.ndarray | None = None,
    rim_width_px: int = 7,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Method D candidate scoring (border-aware): select the most plausible lesion component
    using local skin-ring contrast, pre- and post-morphology boundary-contact penalty (wider
    rim band so Closing 5x5 padding shrinkage cannot mask border-hugging regions), area
    plausibility, and gentle interior prior. Emits roi_confidence ('HIGH' / 'LOW_CONFIDENCE').
    """
    h, w = mask_u8.shape
    valid_bool = valid_mask > 0
    valid_area = max(int(np.sum(valid_bool)), 1)

    # Wide boundary band (rim_width_px=7 -> ksize=15) catches regions pushed 2px inward by Closing 5x5
    rim_k = 2 * int(rim_width_px) + 1
    valid_inner = binary_erode_whitebox(valid_mask, ksize=rim_k) > 0
    fov_rim_wide = valid_bool & (~valid_inner)
    # Also include 7-px outer image border strip directly
    img_border_band = np.zeros((h, w), dtype=bool)
    img_border_band[:rim_width_px, :] = True
    img_border_band[-rim_width_px:, :] = True
    img_border_band[:, :rim_width_px] = True
    img_border_band[:, -rim_width_px:] = True
    border_zone = fov_rim_wide | img_border_band

    pre_border_bool = None
    if pre_morph_mask is not None:
        pre_border_bool = (pre_morph_mask > 0) & border_zone

    labels, stats = connected_components_whitebox(mask_u8)
    if not stats:
        return np.zeros_like(mask_u8), {
            "num_candidates": 0, "selected_id": 0, "score": 0.0, "roi_confidence": "LOW_CONFIDENCE"
        }

    min_area = max(int(0.005 * valid_area), 25)
    max_area = int(0.75 * valid_area)
    best_id = 0
    best_score = -1e9
    best_detail: dict[str, Any] = {}

    cy0, cx0 = h / 2.0, w / 2.0
    max_dist = float(np.hypot(cy0, cx0))

    for st in stats:
        area = st["area"]
        if area < min_area or area > max_area:
            continue
        comp_bool = labels == st["id"]
        comp_u8 = np.where(comp_bool, np.uint8(255), np.uint8(0))
        ys, xs = np.where(comp_bool)
        min_border_dist = int(min(ys.min(), h - 1 - ys.max(), xs.min(), w - 1 - xs.max()))

        # 1. Local contrast against surrounding skin ring (dilate 15x15 minus comp)
        ring = (binary_dilate_whitebox(comp_u8, ksize=15) > 0) & (~comp_bool) & valid_bool
        mu_in = float(np.mean(photo[comp_bool]))
        mu_ring = float(np.mean(photo[ring])) if np.any(ring) else float(np.mean(photo[valid_bool]))
        local_contrast = max(mu_ring - mu_in, 0.0) / 255.0

        # 2. Border-hugging ratio (post-morphology inside 7-px zone + pre-morphology overlap)
        post_rim_ratio = float(np.sum(comp_bool & border_zone) / area)
        if pre_border_bool is not None:
            comp_dil = binary_dilate_whitebox(comp_u8, ksize=7) > 0
            pre_rim_ratio = float(np.sum(comp_dil & pre_border_bool) / area)
        else:
            pre_rim_ratio = post_rim_ratio
        rim_touch_ratio = max(post_rim_ratio, min(pre_rim_ratio, 1.0))

        # 3. Gentle centrality score (allows off-center lesions while penalizing corner artifacts)
        dist_norm = float(np.hypot(st["cy"] - cy0, st["cx"] - cx0) / max_dist)
        center_score = max(1.0 - 0.85 * dist_norm, 0.1)

        # 4. Area plausibility
        area_ratio = area / valid_area
        area_score = float(np.sqrt(min(area_ratio, 0.45) / 0.45))

        score = (
            1.60 * local_contrast
            + 0.70 * center_score
            + 0.45 * area_score
            - 2.20 * rim_touch_ratio
            - (0.35 if min_border_dist <= 3 else 0.0)
        )
        if score > best_score:
            best_score = score
            best_id = st["id"]
            confidence = "LOW_CONFIDENCE" if (score < 0.45 or rim_touch_ratio > 0.25 or area_ratio < 0.01) else "HIGH"
            best_detail = {
                "selected_id": best_id,
                "score": round(score, 4),
                "roi_confidence": confidence,
                "local_contrast": round(local_contrast * 255.0, 2),
                "rim_touch_ratio": round(rim_touch_ratio, 4),
                "min_border_dist_px": min_border_dist,
                "dist_center_norm": round(dist_norm, 3),
                "num_candidates_raw": len(stats),
            }

    if best_id == 0:
        largest = max(stats, key=lambda d: d["area"])
        best_id = largest["id"]
        best_detail = {
            "selected_id": best_id, "score": 0.0, "roi_confidence": "LOW_CONFIDENCE",
            "num_candidates_raw": len(stats), "fallback": "largest",
        }

    out_mask = np.where(labels == best_id, np.uint8(255), np.uint8(0))
    return out_mask, best_detail


# ---------------------------------------------------------------------------
# 3. Adaptive Dermoscopy Enhancement & 4-Method ROI Ablation (A, B, C, D)
# ---------------------------------------------------------------------------

def select_adaptive_gamma(qa_baseline: dict[str, Any]) -> float:
    """Choose gamma automatically from Module 1 VALID-FOV diagnosis (not distorted by black vignette)."""
    tags = qa_baseline.get("diagnosis", {}).get("status_tags", [])
    mu_valid = float(qa_baseline.get("metrics", {}).get("mu", 128.0))

    if "qua_toi" in tags:
        return 0.65 if mu_valid < 65.0 else 0.75
    if "qua_sang" in tags:
        return 1.80 if mu_valid > 210.0 else 1.50
    return 1.00


def estimate_lesion_slice_bounds(
    photo: np.ndarray,
    valid_mask: np.ndarray | None = None,
    has_vignette: bool = False,
) -> tuple[int, int]:
    """Estimate [A, B] intensity range of darker lesion tissue for textbook Intensity Slicing."""
    if valid_mask is not None and np.sum(valid_mask > 0) > 100:
        valid = photo[valid_mask > 0]
        a = 0
    elif has_vignette:
        valid = photo[photo >= 15]
        a = 15
    else:
        valid = photo.ravel()
        a = 0
    if valid.size < 100:
        return a, 110
    b = int(np.clip(np.percentile(valid, 25.0), a + 15, 140))
    return a, b


def compute_roi_area_stats(
    roi_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
    raw_gray: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute ROI area percentage (%) and connected component count from binary mask."""
    roi_pixels = int(np.sum(roi_mask > 0))
    total_pixels = int(roi_mask.size)
    roi_pct_total = float(roi_pixels / total_pixels * 100.0) if total_pixels > 0 else 0.0

    if valid_mask is not None and np.sum(valid_mask > 0) > 0:
        valid_pixels = int(np.sum(valid_mask > 0))
        roi_pct_valid = float(roi_pixels / valid_pixels * 100.0)
    elif raw_gray is not None and np.sum(raw_gray >= 15) > 0:
        roi_pct_valid = float(roi_pixels / int(np.sum(raw_gray >= 15)) * 100.0)
    else:
        roi_pct_valid = roi_pct_total

    _, cc_stats = connected_components_whitebox(roi_mask)
    return {
        "roi_pixels": roi_pixels,
        "total_pixels": total_pixels,
        "roi_area_pct_total": round(roi_pct_total, 2),
        "roi_area_pct_valid_skin": round(roi_pct_valid, 2),
        "num_connected_components": len(cc_stats),
    }


def run_roi_ablation_abcd(
    gray: np.ndarray,
    valid_mask: np.ndarray,
    qa_base: dict[str, Any],
    gamma_override: float | None = None,
    p_low: float = 2.0,
    p_high: float = 98.0,
    slice_low: int | None = None,
    slice_high: int | None = None,
) -> dict[str, Any]:
    """Run all 4 ROI strategies (A, B, C, D) for transparent ablation & defense."""
    has_vignette = bool(qa_base.get("vignette_info", {}).get("has_vignette", False))

    # --- Method A (Legacy): Full-image dark_pct >= 20% heuristic, gamma on full mu, percentile 25% ---
    full_m = qa_base.get("metrics_full_image", qa_base["metrics"])
    legacy_gamma = 0.75 if (full_m["mu"] < 85.0 and full_m["dark_pixel_pct"] >= 30.0) else (
        0.60 if full_m["mu"] < 85.0 else (1.50 if full_m["mu"] > 185.0 else 1.00)
    )
    photo_a, _, _ = contrast_stretch(
        gamma_transform(gray, legacy_gamma), p_low=p_low, p_high=p_high, ignore_dark_border=(full_m["dark_pixel_pct"] >= 20.0)
    )
    if full_m["dark_pixel_pct"] >= 20.0:
        photo_a = np.where(gray < 15, np.uint8(0), photo_a).astype(np.uint8)
    a_lo, a_hi = estimate_lesion_slice_bounds(photo_a, valid_mask=None, has_vignette=(full_m["dark_pixel_pct"] >= 20.0))
    mask_a = intensity_slice(photo_a, a_lo, a_hi, mode=1)
    if full_m["dark_pixel_pct"] >= 20.0:
        mask_a = np.where(gray < 15, np.uint8(0), mask_a).astype(np.uint8)

    # --- Method B (Valid-FOV + Valid-FOV Adaptive Gamma + Stretch + Slicing) ---
    gamma_used = select_adaptive_gamma(qa_base) if gamma_override is None else float(gamma_override)
    img_gamma = gamma_transform(gray, gamma=gamma_used)
    img_photo, r_low, r_high = contrast_stretch(
        img_gamma, p_low=p_low, p_high=p_high, valid_mask=valid_mask
    )
    img_photo = np.where(valid_mask > 0, img_photo, np.uint8(0)).astype(np.uint8)

    auto_b_lo, auto_b_hi = estimate_lesion_slice_bounds(img_photo, valid_mask=valid_mask)
    b_lo = auto_b_lo if slice_low is None else int(slice_low)
    b_hi = auto_b_hi if slice_high is None else int(slice_high)
    mask_b = intensity_slice(img_photo, b_lo, b_hi, mode=1)
    mask_b = np.where(valid_mask > 0, mask_b, np.uint8(0)).astype(np.uint8)

    # --- Method C (Method B enhanced photo + Gaussian 5x5 + Pure-NumPy Otsu inside valid_mask) ---
    smooth_photo = gaussian_smooth_5x5_whitebox(img_photo)
    otsu_t = otsu_threshold_whitebox(smooth_photo, valid_mask=valid_mask)
    mask_c = np.where((valid_mask > 0) & (smooth_photo <= otsu_t), np.uint8(255), np.uint8(0))

    # --- Method D (Primary: Method C + Morphology Opening 3x3 & Closing 5x5 + Hole Fill + Candidate Scoring) ---
    morph_d = binary_open_whitebox(mask_c, ksize=3)
    morph_d = binary_close_whitebox(morph_d, ksize=5)
    morph_d = fill_holes_whitebox(morph_d)
    morph_d = np.where(valid_mask > 0, morph_d, np.uint8(0)).astype(np.uint8)
    mask_d, scoring_info = select_best_lesion_component(morph_d, img_photo, valid_mask, pre_morph_mask=mask_c)

    return {
        "photo": img_photo,
        "gamma_used": round(gamma_used, 3),
        "stretch_r_bounds": [round(r_low, 2), round(r_high, 2)],
        "slice_bounds_AB": [b_lo, b_hi],
        "otsu_threshold": int(otsu_t),
        "scoring_info_D": scoring_info,
        "masks": {"A": mask_a, "B": mask_b, "C": mask_c, "D": mask_d},
        "ablation_stats": {
            "A_legacy_percentile": compute_roi_area_stats(mask_a, valid_mask=valid_mask),
            "B_valid_fov_slicing": compute_roi_area_stats(mask_b, valid_mask=valid_mask),
            "C_valid_fov_otsu": compute_roi_area_stats(mask_c, valid_mask=valid_mask),
            "D_otsu_morph_scored": compute_roi_area_stats(mask_d, valid_mask=valid_mask),
        },
    }


# ---------------------------------------------------------------------------
# 4. White-box Textbook Verification & LUT Speed Benchmark
# ---------------------------------------------------------------------------

def verify_m02_whitebox_small_matrices() -> list[dict[str, Any]]:
    """Verify Negative, Log, Gamma, Contrast Stretch, Slicing Type 1 & 2, and Otsu on small matrices."""
    m = np.array([
        [  0,  50, 100, 150],
        [ 20,  80, 120, 200],
        [ 40,  90, 160, 220],
        [ 60, 110, 180, 255],
    ], dtype=np.uint8)

    checks = []

    # 1. Negative
    neg = negative_transform(m)
    neg_exp = (255 - m.astype(np.int32)).astype(np.uint8)
    checks.append({"transform": "Negative (255 - r)", "max_abs_err": int(np.max(np.abs(neg.astype(int) - neg_exp.astype(int)))), "passed": bool(np.array_equal(neg, neg_exp))})

    # 2. Log
    lg = log_transform(m)
    lg_exp = np.clip(np.rint((255.0 / np.log1p(255.0)) * np.log1p(m.astype(np.float64))), 0, 255).astype(np.uint8)
    checks.append({"transform": "Logarithmic (c*log(1+r))", "max_abs_err": int(np.max(np.abs(lg.astype(int) - lg_exp.astype(int)))), "passed": bool(np.array_equal(lg, lg_exp))})

    # 3. Gamma (gamma=0.5)
    gm = gamma_transform(m, gamma=0.5)
    gm_exp = np.clip(np.rint(255.0 * np.power(m.astype(np.float64) / 255.0, 0.5)), 0, 255).astype(np.uint8)
    checks.append({"transform": "Gamma (gamma=0.5, LUT vs direct)", "max_abs_err": int(np.max(np.abs(gm.astype(int) - gm_exp.astype(int)))), "passed": bool(np.array_equal(gm, gm_exp))})

    # 4. Contrast Stretch ([50..150]->[0..255]: 70->51, 110->153 exact)
    m_lowc = np.array([[50, 70], [110, 150]], dtype=np.uint8)
    cs, _, _ = contrast_stretch(m_lowc, p_low=0.0, p_high=100.0)
    cs_exp = np.array([[0, 51], [153, 255]], dtype=np.uint8)
    checks.append({"transform": "Contrast Stretch ([50..150]->[0..255])", "max_abs_err": int(np.max(np.abs(cs.astype(int) - cs_exp.astype(int)))), "passed": bool(np.array_equal(cs, cs_exp))})

    # 5. Intensity Slicing Type 1 & Type 2
    s1 = intensity_slice(m, 80, 150, mode=1)
    s1_exp = np.where((m >= 80) & (m <= 150), 255, 0).astype(np.uint8)
    s2 = intensity_slice(m, 80, 150, mode=2)
    s2_exp = np.where((m >= 80) & (m <= 150), 255, m).astype(np.uint8)
    checks.append({"transform": "Intensity Slicing Type 1 & Type 2", "max_abs_err": int(max(np.max(np.abs(s1.astype(int) - s1_exp.astype(int))), np.max(np.abs(s2.astype(int) - s2_exp.astype(int))))), "passed": bool(np.array_equal(s1, s1_exp) and np.array_equal(s2, s2_exp))})

    # 6. Pure NumPy Otsu vs OpenCV Otsu on bimodal 4x4 matrix
    m_bimodal = np.array([
        [ 30,  35, 200, 210],
        [ 32,  40, 205, 215],
        [ 28,  38, 195, 220],
        [ 35,  42, 202, 218],
    ], dtype=np.uint8)
    t_wb = otsu_threshold_whitebox(m_bimodal)
    t_cv, _ = cv2.threshold(m_bimodal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Both must cleanly separate [28..42] from [195..220]
    ok_otsu = (42 <= t_wb < 195) and bool(np.array_equal(m_bimodal <= t_wb, m_bimodal <= int(t_cv)))
    checks.append({"transform": "Otsu Thresholding (White-box vs OpenCV)", "max_abs_err": abs(int(t_wb) - int(t_cv)), "passed": ok_otsu})

    # 7. Exact 5x5 Textbook Intensity Slicing [4, 5] (Dinh Phu Hung 2020, pp. 77-78, 3-bit levels 0..7)
    m_tb5 = np.array([
        [1, 2, 5, 2, 3],
        [4, 3, 6, 5, 3],
        [6, 5, 4, 6, 6],
        [1, 4, 4, 7, 4],
        [3, 5, 6, 7, 2],
    ], dtype=np.uint8)
    s_tb1 = apply_lut_whitebox(m_tb5, build_intensity_slice_lut(4, 5, mode=1, highlight_val=7))
    s_tb1_exp = np.array([
        [0, 0, 7, 0, 0],
        [7, 0, 0, 7, 0],
        [0, 7, 7, 0, 0],
        [0, 7, 7, 0, 7],
        [0, 7, 0, 0, 0],
    ], dtype=np.uint8)
    s_tb2 = apply_lut_whitebox(m_tb5, build_intensity_slice_lut(4, 5, mode=2, highlight_val=7))
    s_tb2_exp = np.where((m_tb5 >= 4) & (m_tb5 <= 5), 7, m_tb5).astype(np.uint8)
    checks.append({
        "transform": "Textbook 5x5 Intensity Slicing [4,5] (pp.77-78)",
        "max_abs_err": int(max(np.max(np.abs(s_tb1.astype(int) - s_tb1_exp.astype(int))), np.max(np.abs(s_tb2.astype(int) - s_tb2_exp.astype(int))))),
        "passed": bool(np.array_equal(s_tb1, s_tb1_exp) and np.array_equal(s_tb2, s_tb2_exp)),
    })

    return checks


def benchmark_lut_speedup(shape: tuple[int, int] = (512, 512), gamma: float = 0.6, repeats: int = 20) -> dict[str, float]:
    """Measure speedup of LUT-based Gamma transform vs direct per-pixel float64 computation."""
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)

    t0 = time.perf_counter()
    for _ in range(repeats):
        out_direct = np.clip(np.rint(255.0 * np.power(img.astype(np.float64) / 255.0, gamma)), 0, 255).astype(np.uint8)
    t_direct = (time.perf_counter() - t0) / repeats * 1000.0

    t1 = time.perf_counter()
    for _ in range(repeats):
        out_lut = gamma_transform(img, gamma=gamma)
    t_lut = (time.perf_counter() - t1) / repeats * 1000.0

    return {
        "shape": f"{shape[0]}x{shape[1]}",
        "direct_ms": round(t_direct, 3),
        "lut_ms": round(t_lut, 3),
        "speedup_x": round(t_direct / max(t_lut, 1e-6), 2),
        "exact_bit_match": bool(np.array_equal(out_direct, out_lut)),
    }


# ---------------------------------------------------------------------------
# 5. Module Entrypoint (Cumulative from Module 1 -> Outputs Module 2)
# ---------------------------------------------------------------------------

def run_module2(
    m1_dir: str | Path,
    output_dir: str | Path | None = None,
    gamma: float | None = None,
    p_low: float = 2.0,
    p_high: float = 98.0,
    slice_low: int | None = None,
    slice_high: int | None = None,
    roi_method: str = "D",
) -> dict[str, Any]:
    """Run Module 2 using Module 1 artifacts (01_gray.npy, 01_valid_mask.png, qa_baseline.json)
    and export:
      - 02_photo.npy
      - 02_roi_mask.png (selected method, default 'D'; or 'B' when slice_low/high are manually overridden)
      - m02_metrics.json (including full A/B/C/D ablation comparison)
    """
    in_dir = Path(m1_dir)
    out_dir = in_dir if output_dir is None else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gray = np.load(in_dir / "01_gray.npy")
    with open(in_dir / "qa_baseline.json", "r", encoding="utf-8") as f:
        qa_base = json.load(f)

    valid_mask_path = in_dir / "01_valid_mask.png"
    if valid_mask_path.exists():
        valid_mask = cv2.imread(str(valid_mask_path), cv2.IMREAD_GRAYSCALE)
    else:
        valid_mask = np.full_like(gray, 255, dtype=np.uint8)

    # If user explicitly passes --slice-low or --slice-high in Live Tuning, use Method B to reflect manual slice bounds
    method_key = "B" if (slice_low is not None or slice_high is not None) else roi_method.upper()
    if method_key not in {"A", "B", "C", "D"}:
        raise ValueError(f"roi_method must be one of A, B, C, D; got {method_key}")

    res = run_roi_ablation_abcd(
        gray=gray,
        valid_mask=valid_mask,
        qa_base=qa_base,
        gamma_override=gamma,
        p_low=p_low,
        p_high=p_high,
        slice_low=slice_low,
        slice_high=slice_high,
    )

    img_photo = res["photo"]
    roi_mask = res["masks"][method_key]

    photo_path = out_dir / "02_photo.npy"
    mask_path = out_dir / "02_roi_mask.png"
    np.save(photo_path, img_photo)
    cv2.imwrite(str(mask_path), roi_mask)

    metrics_after_valid = compute_quality_metrics(img_photo, valid_mask=valid_mask)
    metrics_before_valid = qa_base["metrics"]
    entropy_delta = round(metrics_after_valid["entropy_E"] - metrics_before_valid["entropy_E"], 4)

    roi_stats = compute_roi_area_stats(roi_mask, valid_mask=valid_mask)

    payload = {
        "module": "M02_Photometric_and_ROI",
        "input_file": qa_base["input_file"],
        "params": {
            "gamma": res["gamma_used"],
            "stretch_percentiles": [p_low, p_high],
            "stretch_r_bounds": res["stretch_r_bounds"],
            "has_vignette": bool(qa_base.get("vignette_info", {}).get("has_vignette", False)),
            "slice_bounds_AB": res["slice_bounds_AB"],
            "otsu_threshold": res["otsu_threshold"],
            "roi_method_selected": method_key,
        },
        "metrics_before_m1": metrics_before_valid,
        "metrics_after_m2": metrics_after_valid,
        "diagnostics_m2": {
            "entropy_delta_valid": entropy_delta,
            "saturated_pixel_pct_valid": metrics_after_valid["saturated_pixel_pct"],
            "roi_confidence": res["scoring_info_D"].get("roi_confidence", "N/A") if method_key == "D" else "N/A",
            "scoring_info_D": res["scoring_info_D"],
        },
        "roi_stats": roi_stats,
        "roi_ablation_abcd": res["ablation_stats"],
        "artifacts": {
            "photo_npy": photo_path.name,
            "roi_mask_png": mask_path.name,
        },
    }
    with open(out_dir / "m02_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload
