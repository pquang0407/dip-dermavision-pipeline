"""Module 2: Photometric Enhancement & ROI Slicing (White-box NumPy + LUT).

Syllabus deliverables:
- Input : 01_gray.npy, qa_baseline.json (from Module 1)
- Core  : Pure NumPy White-box implementations using 256-entry Look-Up Tables (LUT):
            1. Image Negative (s = 255 - r)
            2. Logarithmic transform (s = c * log(1 + r))
            3. Gamma / Power-law transform (s = 255 * (r / 255)^gamma)
            4. Contrast Stretching (2% - 98% percentile linear piecewise LUT)
            5. Intensity-Level Slicing Type 1 (binary mask) & Type 2 (preserve bg)
- Verify: White-box verification on small 4x4 textbook matrices + LUT speedup benchmark
- Metric: Compute ROI area percentage (%) from 02_roi_mask.png & compare (mu, var, E, G)
- Output: 02_photo.npy, 02_roi_mask.png, m02_metrics.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.m01_quality import compute_quality_metrics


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
    r = np.arange(256, dtype=np.int32)
    return (255 - r).astype(np.uint8)


def build_log_lut(c: float | None = None) -> np.ndarray:
    """Logarithmic transform LUT: s = c * log(1 + r)."""
    r = np.arange(256, dtype=np.float64)
    scale = (255.0 / np.log1p(255.0)) if c is None else float(c)
    s = scale * np.log1p(r)
    return np.clip(np.rint(s), 0, 255).astype(np.uint8)


def build_gamma_lut(gamma: float) -> np.ndarray:
    """Power-law (Gamma) transform LUT: s = 255 * (r / 255)^gamma."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    r = np.arange(256, dtype=np.float64) / 255.0
    s = 255.0 * np.power(r, float(gamma))
    return np.clip(np.rint(s), 0, 255).astype(np.uint8)


def build_contrast_stretch_lut(
    gray: np.ndarray,
    p_low: float = 2.0,
    p_high: float = 98.0,
    ignore_dark_border: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Build piecewise-linear Contrast Stretching LUT mapping [r_low, r_high] -> [0, 255].
    If ignore_dark_border=True (e.g., dermoscopy vignette), compute percentiles on valid pixels >= 15.
    """
    if ignore_dark_border:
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
    lut = np.clip(np.rint(s), 0, 255).astype(np.uint8)
    return lut, r_low, r_high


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


# Convenience wrappers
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
    ignore_dark_border: bool = False,
) -> tuple[np.ndarray, float, float]:
    lut, r_low, r_high = build_contrast_stretch_lut(
        gray, p_low=p_low, p_high=p_high, ignore_dark_border=ignore_dark_border
    )
    return apply_lut_whitebox(gray, lut), r_low, r_high


def intensity_slice(gray: np.ndarray, low: int, high: int, mode: int = 1) -> np.ndarray:
    return apply_lut_whitebox(gray, build_intensity_slice_lut(low, high, mode=mode))


# ---------------------------------------------------------------------------
# 2. Adaptive Dermoscopy Enhancement & ROI Extraction
# ---------------------------------------------------------------------------

def select_adaptive_gamma(qa_baseline: dict[str, Any]) -> float:
    """Choose gamma automatically from Module 1 qa_baseline.json tags."""
    tags = qa_baseline.get("diagnosis", {}).get("status_tags", [])
    mu = float(qa_baseline.get("metrics", {}).get("mu", 128.0))
    dark_pct = float(qa_baseline.get("metrics", {}).get("dark_pixel_pct", 0.0))

    if "qua_toi" in tags and dark_pct < 30.0:
        return 0.60
    if "qua_toi" in tags and dark_pct >= 30.0:
        # Dark vignette: moderate gamma < 1 lifts lesion details without blowing out bright skin
        return 0.75
    if "qua_sang" in tags:
        return 1.80 if mu > 210.0 else 1.50
    return 1.00


def estimate_lesion_slice_bounds(photo: np.ndarray, has_vignette: bool = False) -> tuple[int, int]:
    """Estimate [A, B] intensity range of the darker skin lesion region on the enhanced image.
    In dermoscopy, pigmented lesions are typically darker than surrounding healthy skin,
    while vignette borders sit near [0..14].
    """
    valid = photo[photo >= 15] if has_vignette else photo.ravel()
    if valid.size < 100:
        return 15, 110
    # Lower bound skips black vignette; upper bound targets darker ~25th percentile lesion tissue
    a = 15 if has_vignette else 0
    b = int(np.clip(np.percentile(valid, 25.0), a + 15, 140))
    return a, b


def compute_roi_area_stats(roi_mask: np.ndarray, raw_gray: np.ndarray | None = None) -> dict[str, float]:
    """Compute ROI area percentage (%) from binary mask 02_roi_mask.png."""
    roi_pixels = int(np.sum(roi_mask > 0))
    total_pixels = int(roi_mask.size)
    roi_pct_total = float(roi_pixels / total_pixels * 100.0) if total_pixels > 0 else 0.0

    roi_pct_valid_skin = roi_pct_total
    if raw_gray is not None:
        valid_skin = int(np.sum(raw_gray >= 15))
        if valid_skin > 0:
            roi_pct_valid_skin = float(roi_pixels / valid_skin * 100.0)

    return {
        "roi_pixels": roi_pixels,
        "total_pixels": total_pixels,
        "roi_area_pct_total": round(roi_pct_total, 2),
        "roi_area_pct_valid_skin": round(roi_pct_valid_skin, 2),
    }


# ---------------------------------------------------------------------------
# 3. White-box Textbook Verification & LUT Speed Benchmark
# ---------------------------------------------------------------------------

def verify_m02_whitebox_small_matrices() -> list[dict[str, Any]]:
    """Verify Negative, Log, Gamma, Contrast Stretch, and Slicing Type 1 & 2 on 4x4 matrices."""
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

    # 4. Contrast Stretch (0%-100% on [50..150] -> [0..255]: 70->51, 110->153 exact)
    m_lowc = np.array([[50, 70], [110, 150]], dtype=np.uint8)
    cs, rl, rh = contrast_stretch(m_lowc, p_low=0.0, p_high=100.0)
    cs_exp = np.array([[0, 51], [153, 255]], dtype=np.uint8)
    checks.append({"transform": "Contrast Stretch ([50..150]->[0..255])", "max_abs_err": int(np.max(np.abs(cs.astype(int) - cs_exp.astype(int)))), "passed": bool(np.array_equal(cs, cs_exp))})

    # 5. Intensity Slicing Type 1 & Type 2 on [80..150]
    s1 = intensity_slice(m, 80, 150, mode=1)
    s1_exp = np.where((m >= 80) & (m <= 150), 255, 0).astype(np.uint8)
    s2 = intensity_slice(m, 80, 150, mode=2)
    s2_exp = np.where((m >= 80) & (m <= 150), 255, m).astype(np.uint8)
    checks.append({"transform": "Intensity Slicing Type 1 & Type 2", "max_abs_err": int(max(np.max(np.abs(s1.astype(int) - s1_exp.astype(int))), np.max(np.abs(s2.astype(int) - s2_exp.astype(int))))), "passed": bool(np.array_equal(s1, s1_exp) and np.array_equal(s2, s2_exp))})

    return checks


def benchmark_lut_speedup(shape: tuple[int, int] = (512, 512), gamma: float = 0.6, repeats: int = 20) -> dict[str, float]:
    """Measure speedup of LUT-based Gamma transform vs direct per-pixel float64 computation."""
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)

    # Direct float64 computation
    t0 = time.perf_counter()
    for _ in range(repeats):
        out_direct = np.clip(np.rint(255.0 * np.power(img.astype(np.float64) / 255.0, gamma)), 0, 255).astype(np.uint8)
    t_direct = (time.perf_counter() - t0) / repeats * 1000.0  # ms

    # LUT computation (including LUT creation time)
    t1 = time.perf_counter()
    for _ in range(repeats):
        out_lut = gamma_transform(img, gamma=gamma)
    t_lut = (time.perf_counter() - t1) / repeats * 1000.0  # ms

    exact_match = bool(np.array_equal(out_direct, out_lut))
    return {
        "shape": f"{shape[0]}x{shape[1]}",
        "direct_ms": round(t_direct, 3),
        "lut_ms": round(t_lut, 3),
        "speedup_x": round(t_direct / max(t_lut, 1e-6), 2),
        "exact_bit_match": exact_match,
    }


# ---------------------------------------------------------------------------
# 4. Module Entrypoint (Cumulative from Module 1 -> Outputs Module 2)
# ---------------------------------------------------------------------------

def run_module2(
    m1_dir: str | Path,
    output_dir: str | Path | None = None,
    gamma: float | None = None,
    p_low: float = 2.0,
    p_high: float = 98.0,
    slice_low: int | None = None,
    slice_high: int | None = None,
) -> dict[str, Any]:
    """Run Module 2 using Module 1 artifacts (01_gray.npy, qa_baseline.json)
    and export:
      - 02_photo.npy
      - 02_roi_mask.png
      - m02_metrics.json
    """
    in_dir = Path(m1_dir)
    out_dir = in_dir if output_dir is None else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gray = np.load(in_dir / "01_gray.npy")
    with open(in_dir / "qa_baseline.json", "r", encoding="utf-8") as f:
        qa_base = json.load(f)

    dark_pct = float(qa_base["metrics"].get("dark_pixel_pct", 0.0))
    has_vignette = dark_pct >= 20.0

    # Step 1: Adaptive Gamma (or user override for Live Tuning)
    gamma_used = select_adaptive_gamma(qa_base) if gamma is None else float(gamma)
    img_gamma = gamma_transform(gray, gamma=gamma_used)

    # Step 2: Contrast Stretching (2%-98% LUT), ignoring dark vignette border if present
    img_photo, r_low, r_high = contrast_stretch(
        img_gamma, p_low=p_low, p_high=p_high, ignore_dark_border=has_vignette
    )
    # Preserve dark vignette pixels as 0 so they don't become gray noise
    if has_vignette:
        img_photo = np.where(gray < 15, np.uint8(0), img_photo).astype(np.uint8)

    # Step 3: Intensity Slicing Type 1 (binary ROI mask) & Type 2 (overlay)
    auto_a, auto_b = estimate_lesion_slice_bounds(img_photo, has_vignette=has_vignette)
    a_used = auto_a if slice_low is None else int(slice_low)
    b_used = auto_b if slice_high is None else int(slice_high)
    roi_mask = intensity_slice(img_photo, a_used, b_used, mode=1)
    if has_vignette:
        roi_mask = np.where(gray < 15, np.uint8(0), roi_mask).astype(np.uint8)

    # Save required syllabus artifacts
    photo_path = out_dir / "02_photo.npy"
    mask_path = out_dir / "02_roi_mask.png"
    np.save(photo_path, img_photo)
    cv2.imwrite(str(mask_path), roi_mask)

    metrics_after = compute_quality_metrics(img_photo)
    roi_stats = compute_roi_area_stats(roi_mask, raw_gray=gray)

    payload = {
        "module": "M02_Photometric_and_ROI",
        "input_file": qa_base["input_file"],
        "params": {
            "gamma": round(gamma_used, 3),
            "stretch_percentiles": [p_low, p_high],
            "stretch_r_bounds": [round(r_low, 2), round(r_high, 2)],
            "has_vignette": has_vignette,
            "slice_bounds_AB": [a_used, b_used],
        },
        "metrics_before_m1": qa_base["metrics"],
        "metrics_after_m2": metrics_after,
        "roi_stats": roi_stats,
        "artifacts": {
            "photo_npy": photo_path.name,
            "roi_mask_png": mask_path.name,
        },
    }
    with open(out_dir / "m02_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload
