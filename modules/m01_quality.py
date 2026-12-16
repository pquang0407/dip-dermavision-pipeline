"""Module 1: Image Quality Diagnosis (White-box NumPy Implementation).

Syllabus deliverables:
- Input : raw_img.jpg (color or grayscale dermoscopy image)
- Core  : Convert to 8-bit grayscale (BT.601) and compute 4 quality metrics
          from scratch in pure NumPy:
            1. Mean brightness (mu)
            2. Variance / contrast spread (sigma^2)
            3. Shannon Entropy (E, bits/pixel)
            4. Sharpness / Sobel Gradient Energy (G)
- Verify: White-box verification against hand-calculated small textbook matrices
- Tag   : Automatic quality diagnosis (qua_toi, qua_sang, tuong_phan_kem,
          bi_mo, thong_tin_thap, or dat_chuan) + recommended Module 2-6 hints
- Output: 01_gray.npy, qa_baseline.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# Default diagnosis thresholds calibrated for 8-bit dermoscopy images [0..255]
DEFAULT_THRESHOLDS = {
    "dark_mu_max": 85.0,           # mu < 85 -> qua_toi
    "bright_mu_min": 185.0,        # mu > 185 -> qua_sang
    "low_contrast_var_max": 400.0, # sigma^2 < 400 (sigma < 20) -> tuong_phan_kem
    "blur_grad_max": 18.0,         # G < 18 -> bi_mo
    "low_entropy_max": 5.5,        # E < 5.5 bits -> thong_tin_thap
}


# ---------------------------------------------------------------------------
# 1. White-box NumPy Core Mathematical Functions
# ---------------------------------------------------------------------------

def bgr_to_gray_whitebox(img_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR uint8 image to 8-bit grayscale using ITU-R BT.601 formula:
    Y = 0.299 * R + 0.587 * G + 0.114 * B (pure NumPy).
    """
    if img_bgr.ndim == 2:
        return img_bgr.astype(np.uint8)
    if img_bgr.ndim != 3 or img_bgr.shape[2] < 3:
        raise ValueError(f"Expected 2D or 3-channel image, got shape {img_bgr.shape}")

    b = img_bgr[:, :, 0].astype(np.float64)
    g = img_bgr[:, :, 1].astype(np.float64)
    r = img_bgr[:, :, 2].astype(np.float64)
    gray_f = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.rint(gray_f), 0, 255).astype(np.uint8)


def compute_mean_whitebox(gray: np.ndarray) -> float:
    """Mean intensity: mu = (1 / (M*N)) * sum(I(x, y))."""
    arr = gray.astype(np.float64)
    h, w = arr.shape
    return float(np.sum(arr) / (h * w))


def compute_variance_whitebox(gray: np.ndarray, mu: float | None = None) -> float:
    """Intensity variance: sigma^2 = (1 / (M*N)) * sum((I(x, y) - mu)^2)."""
    arr = gray.astype(np.float64)
    if mu is None:
        mu = compute_mean_whitebox(arr)
    h, w = arr.shape
    diff = arr - mu
    return float(np.sum(diff * diff) / (h * w))


def compute_histogram_whitebox(gray: np.ndarray) -> np.ndarray:
    """256-bin intensity histogram h[k] for k in 0..255 (pure NumPy)."""
    arr = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    return np.bincount(arr.ravel(), minlength=256).astype(np.int64)


def compute_entropy_whitebox(gray: np.ndarray) -> float:
    """Shannon Entropy (bits/pixel): E = -sum_{p_k > 0} p_k * log2(p_k)."""
    hist = compute_histogram_whitebox(gray)
    total = int(np.sum(hist))
    if total == 0:
        return 0.0
    probs = hist[hist > 0].astype(np.float64) / total
    return float(-np.sum(probs * np.log2(probs)))


def conv2d_same_reflect_whitebox(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Pure NumPy 2D convolution (with reflect-101 border padding matching OpenCV)
    using vectorized sliding-window accumulation over kernel offsets.
    """
    arr = img.astype(np.float64)
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(arr, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
    h, w = arr.shape
    out = np.zeros((h, w), dtype=np.float64)
    # Convolution flips kernel 180 deg; for correlation/Sobel we apply directly as filter2D
    for i in range(kh):
        for j in range(kw):
            weight = float(kernel[i, j])
            if weight != 0.0:
                out += weight * padded[i:i + h, j:j + w]
    return out


def compute_sharpness_whitebox(gray: np.ndarray) -> float:
    """Sharpness (Sobel Gradient Magnitude Mean):
    G = (1 / (M*N)) * sum(sqrt(Gx^2 + Gy^2))
    where Gx, Gy are computed via 3x3 Sobel kernels in pure NumPy.
    """
    sobel_x = np.array([[-1.0, 0.0, 1.0],
                        [-2.0, 0.0, 2.0],
                        [-1.0, 0.0, 1.0]], dtype=np.float64)
    sobel_y = np.array([[-1.0, -2.0, -1.0],
                        [ 0.0,  0.0,  0.0],
                        [ 1.0,  2.0,  1.0]], dtype=np.float64)
    gx = conv2d_same_reflect_whitebox(gray, sobel_x)
    gy = conv2d_same_reflect_whitebox(gray, sobel_y)
    mag = np.sqrt(gx * gx + gy * gy)
    h, w = gray.shape
    return float(np.sum(mag) / (h * w))


def compute_quality_metrics(gray: np.ndarray) -> dict[str, float]:
    """Compute all 4 required baseline metrics plus helpful diagnostics."""
    mu = compute_mean_whitebox(gray)
    var = compute_variance_whitebox(gray, mu=mu)
    std = float(np.sqrt(var))
    entropy = compute_entropy_whitebox(gray)
    sharpness = compute_sharpness_whitebox(gray)
    dark_pixel_pct = float(np.mean(gray < 15) * 100.0)
    bright_pixel_pct = float(np.mean(gray > 240) * 100.0)
    return {
        "mu": round(mu, 4),
        "sigma2": round(var, 4),
        "sigma": round(std, 4),
        "entropy_E": round(entropy, 4),
        "sharpness_G": round(sharpness, 4),
        "dark_pixel_pct": round(dark_pixel_pct, 2),
        "bright_pixel_pct": round(bright_pixel_pct, 2),
    }


# ---------------------------------------------------------------------------
# 2. Automatic Quality Diagnosis & Downstream Parameter Hints
# ---------------------------------------------------------------------------

def diagnose_quality(
    metrics: dict[str, float],
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Automatically tag image quality conditions from (mu, sigma^2, E, G)."""
    th = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    tags: list[str] = []
    hints: list[str] = []

    if metrics["mu"] < th["dark_mu_max"]:
        tags.append("qua_toi")
        hints.append("Module 2: dung Gamma < 1 (vd: gamma=0.5-0.7) hoac Logarit de nang sang")
    if metrics["mu"] > th["bright_mu_min"]:
        tags.append("qua_sang")
        hints.append("Module 2: dung Gamma > 1 (vd: gamma=1.5-2.2) de nen vung loa sang")
    if metrics["sigma2"] < th["low_contrast_var_max"]:
        tags.append("tuong_phan_kem")
        hints.append("Module 2-3: dung Keo dan tuong phan (2%-98%) va CLAHE / Histogram Matching")
    if metrics["sharpness_G"] < th["blur_grad_max"]:
        tags.append("bi_mo")
        hints.append("Module 5-6: dung loc thong cao Gaussian/Butterworth va lam net Laplacian")
    if metrics["entropy_E"] < th["low_entropy_max"]:
        tags.append("thong_tin_thap")
        hints.append("Module 3: can bang Histogram cuc bo de mo rong dai muc xam")

    if not tags:
        tags.append("dat_chuan")
        hints.append("Anh dat chuan dau vao; chay pipeline chuan voi tham so nhe")

    return {
        "status_tags": tags,
        "primary_status": tags[0],
        "is_standard_ok": tags == ["dat_chuan"],
        "recommended_actions": hints,
        "thresholds_used": th,
    }


# ---------------------------------------------------------------------------
# 3. White-box Verification on Textbook Small Matrices
# ---------------------------------------------------------------------------

def verify_whitebox_small_matrices() -> list[dict[str, Any]]:
    """Verify pure NumPy implementations against exact analytical textbook values
    on small 4x4 matrices before running on full dermoscopy images.
    """
    results: list[dict[str, Any]] = []

    # Case 1: Constant 4x4 matrix (all 100) -> mu=100, var=0, E=0, G=0
    m_const = np.full((4, 4), 100, dtype=np.uint8)
    r1 = compute_quality_metrics(m_const)
    ok1 = (
        abs(r1["mu"] - 100.0) < 1e-9
        and abs(r1["sigma2"] - 0.0) < 1e-9
        and abs(r1["entropy_E"] - 0.0) < 1e-9
        and abs(r1["sharpness_G"] - 0.0) < 1e-9
    )
    results.append({
        "case": "4x4 Constant (all 100)",
        "expected": {"mu": 100.0, "sigma2": 0.0, "E": 0.0, "G": 0.0},
        "computed": {"mu": r1["mu"], "sigma2": r1["sigma2"], "E": r1["entropy_E"], "G": r1["sharpness_G"]},
        "passed": ok1,
    })

    # Case 2: 4x4 Binary half-split (left 2 cols = 0, right 2 cols = 200)
    # Analytical: mu = 100, sigma^2 = 10000, E = 1.0 bit
    # OpenCV Sobel reflect reference for G
    m_half = np.hstack([np.zeros((4, 2), dtype=np.uint8), np.full((4, 2), 200, dtype=np.uint8)])
    r2 = compute_quality_metrics(m_half)
    g2_raw = compute_sharpness_whitebox(m_half)
    gx_cv = cv2.Sobel(m_half.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy_cv = cv2.Sobel(m_half.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    g_ref = float(np.mean(np.sqrt(gx_cv ** 2 + gy_cv ** 2)))
    ok2 = (
        abs(r2["mu"] - 100.0) < 1e-9
        and abs(r2["sigma2"] - 10000.0) < 1e-9
        and abs(r2["entropy_E"] - 1.0) < 1e-9
        and abs(g2_raw - g_ref) < 1e-9
    )
    results.append({
        "case": "4x4 Half-Split (0 | 200)",
        "expected": {"mu": 100.0, "sigma2": 10000.0, "E": 1.0, "G": round(g_ref, 4)},
        "computed": {"mu": r2["mu"], "sigma2": r2["sigma2"], "E": r2["entropy_E"], "G": r2["sharpness_G"]},
        "passed": ok2,
    })

    # Case 3: 4x4 16 distinct values (0, 10, 20, ..., 150)
    # Analytical: mu = 75.0, sigma^2 = 2125.0, E = log2(16) = 4.0 bits
    m_ramp = (np.arange(16, dtype=np.uint8).reshape(4, 4) * 10)
    r3 = compute_quality_metrics(m_ramp)
    g3_raw = compute_sharpness_whitebox(m_ramp)
    gx_cv3 = cv2.Sobel(m_ramp.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy_cv3 = cv2.Sobel(m_ramp.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    g_ref3 = float(np.mean(np.sqrt(gx_cv3 ** 2 + gy_cv3 ** 2)))
    ok3 = (
        abs(r3["mu"] - 75.0) < 1e-9
        and abs(r3["sigma2"] - 2125.0) < 1e-9
        and abs(r3["entropy_E"] - 4.0) < 1e-9
        and abs(g3_raw - g_ref3) < 1e-9
    )
    results.append({
        "case": "4x4 Linear Ramp (0..150)",
        "expected": {"mu": 75.0, "sigma2": 2125.0, "E": 4.0, "G": round(g_ref3, 4)},
        "computed": {"mu": r3["mu"], "sigma2": r3["sigma2"], "E": r3["entropy_E"], "G": r3["sharpness_G"]},
        "passed": ok3,
    })

    return results


# ---------------------------------------------------------------------------
# 4. Module Entrypoint (Run on an image and save syllabus artifacts)
# ---------------------------------------------------------------------------

def run_module1(
    image_path: str | Path,
    output_dir: str | Path,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run Module 1 end-to-end on one input image and export:
    - <output_dir>/01_gray.npy
    - <output_dir>/qa_baseline.json
    """
    img_path = Path(image_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    gray = bgr_to_gray_whitebox(img_bgr)
    metrics = compute_quality_metrics(gray)
    diagnosis = diagnose_quality(metrics, thresholds=thresholds)

    gray_out_path = out_dir / "01_gray.npy"
    json_out_path = out_dir / "qa_baseline.json"
    np.save(gray_out_path, gray)

    payload = {
        "module": "M01_Quality_Diagnosis",
        "input_file": img_path.name,
        "shape_hw": [int(gray.shape[0]), int(gray.shape[1])],
        "dtype": str(gray.dtype),
        "metrics": metrics,
        "diagnosis": diagnosis,
        "artifacts": {
            "gray_npy": str(gray_out_path.name),
            "baseline_json": str(json_out_path.name),
        },
    }
    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload
