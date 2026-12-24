"""Module 1: Image Quality Diagnosis (White-box NumPy Implementation).

Upgraded to align strictly with Textbook (Dinh Phu Hung, 2020, pp. 32-34):
- Input : raw_img.jpg (color or grayscale dermoscopy image)
- Core  :
    1. Convert RGB/BGR to 8-bit grayscale (ITU-R BT.601, pure NumPy)
    2. Detect border-connected dark vignette -> valid FOV mask (01_valid_mask.png)
       so dark lesions in the center are NOT misclassified as black borders.
    3. Compute 4 quality metrics on BOTH full image and valid FOV region:
       - Mean brightness (mu on [0..255] and mu_norm on [0..1])
       - Variance / contrast spread (sigma^2 on [0..255] and sigma2_norm on [0..1])
       - Shannon Entropy (E, bits/pixel)
       - Sharpness G_textbook (primary, textbook forward-difference gradient on [0..1])
         and G_sobel (reference, 3x3 Sobel gradient on [0..255])
- Verify: White-box verification on the exact 3x3 textbook matrix (p. 32-34) + 3 small 4x4 matrices
- Tag   : Automatic quality diagnosis based on valid skin FOV metrics + vignette detection
- Output: 01_gray.npy, 01_valid_mask.png, qa_baseline.json
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# Default diagnosis thresholds calibrated for 8-bit dermoscopy images
DEFAULT_THRESHOLDS = {
    "dark_mu_max": 85.0,             # mu_valid < 85 -> qua_toi
    "bright_mu_min": 185.0,          # mu_valid > 185 -> qua_sang
    "low_contrast_var_max": 400.0,   # sigma2_valid < 400 (sigma < 20) -> tuong_phan_kem
    "blur_g_textbook_max": 0.014,    # G_textbook_valid < 0.014 (normalized [0..1]) -> bi_mo
    "blur_grad_max": 0.014,          # Backward-compatible alias for G_textbook threshold
    "blur_grad_sobel_max": 18.0,     # Reference Sobel threshold on [0..255]
    "low_entropy_max": 5.5,          # E_valid < 5.5 bits -> thong_tin_thap
    "vignette_border_pct_min": 1.5,  # >= 1.5% border-connected dark pixels -> co_vien_den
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


def binary_erode_square_whitebox(mask_bool: np.ndarray, radius: int) -> np.ndarray:
    """Pure NumPy binary erosion with a (2*radius+1)x(2*radius+1) square kernel."""
    if radius <= 0:
        return mask_bool.copy()
    k = 2 * radius + 1
    h, w = mask_bool.shape
    padded = np.pad(mask_bool, ((radius, radius), (radius, radius)), mode="constant", constant_values=False)
    out = np.ones((h, w), dtype=bool)
    for dy in range(k):
        for dx in range(k):
            out &= padded[dy:dy + h, dx:dx + w]
    return out


def detect_valid_fov_mask_whitebox(
    gray: np.ndarray,
    dark_thresh: int = 25,
    erode_margin: int = 5,
    min_vignette_pct: float = 1.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect border-connected dark dermatoscope vignette via pure-Python/NumPy BFS flood-fill.

    Only dark pixels (gray < dark_thresh) connected to the 4 outer image borders are marked
    as vignette, preventing dark pigmented lesions in the center from being removed.
    If vignette area >= min_vignette_pct, erode valid mask by erode_margin pixels to exclude
    the soft optical transition ring between lens rim and skin.
    """
    h, w = gray.shape
    is_dark = gray < int(dark_thresh)
    border_dark = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    # Seed BFS from dark pixels on the 4 image borders
    for x in range(w):
        if is_dark[0, x] and not border_dark[0, x]:
            border_dark[0, x] = True
            q.append((0, x))
        if is_dark[h - 1, x] and not border_dark[h - 1, x]:
            border_dark[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(1, h - 1):
        if is_dark[y, 0] and not border_dark[y, 0]:
            border_dark[y, 0] = True
            q.append((y, 0))
        if is_dark[y, w - 1] and not border_dark[y, w - 1]:
            border_dark[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and is_dark[ny, nx] and not border_dark[ny, nx]:
                border_dark[ny, nx] = True
                q.append((ny, nx))

    vignette_pct = float(np.mean(border_dark) * 100.0)
    has_vignette = vignette_pct >= min_vignette_pct

    if has_vignette:
        valid_raw = ~border_dark
        # Erode only around the detected vignette boundary (not around normal image edges)
        # Pad valid_raw with True on outer edges so only internal vignette rim gets eroded
        pad_r = max(int(erode_margin), 0)
        if pad_r > 0:
            padded = np.pad(valid_raw, ((pad_r, pad_r), (pad_r, pad_r)), mode="constant", constant_values=True)
            k = 2 * pad_r + 1
            valid_eroded = np.ones((h, w), dtype=bool)
            for dy in range(k):
                for dx in range(k):
                    valid_eroded &= padded[dy:dy + h, dx:dx + w]
            # Fallback if erosion wipes out too much
            valid_bool = valid_eroded if np.sum(valid_eroded) > 0.10 * h * w else valid_raw
        else:
            valid_bool = valid_raw
    else:
        valid_bool = np.ones((h, w), dtype=bool)

    valid_u8 = np.where(valid_bool, np.uint8(255), np.uint8(0))
    info = {
        "has_vignette": has_vignette,
        "vignette_border_pct": round(vignette_pct, 2),
        "valid_fov_pct": round(float(np.mean(valid_bool) * 100.0), 2),
        "dark_thresh": int(dark_thresh),
        "erode_margin_px": int(erode_margin) if has_vignette else 0,
    }
    return valid_u8, info


def compute_mean_whitebox(gray: np.ndarray, valid_mask: np.ndarray | None = None) -> float:
    """Mean intensity: mu = (1 / N_valid) * sum(I(x, y))."""
    arr = gray.astype(np.float64)
    if valid_mask is not None:
        m = valid_mask > 0
        vals = arr[m]
        return float(np.sum(vals) / vals.size) if vals.size > 0 else 0.0
    return float(np.sum(arr) / arr.size)


def compute_variance_whitebox(
    gray: np.ndarray,
    mu: float | None = None,
    valid_mask: np.ndarray | None = None,
) -> float:
    """Population variance: sigma^2 = (1 / N_valid) * sum((I(x, y) - mu)^2)."""
    arr = gray.astype(np.float64)
    if valid_mask is not None:
        vals = arr[valid_mask > 0]
    else:
        vals = arr.ravel()
    if vals.size == 0:
        return 0.0
    if mu is None:
        mu = float(np.sum(vals) / vals.size)
    diff = vals - mu
    return float(np.sum(diff * diff) / vals.size)


def compute_histogram_whitebox(gray: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """256-bin intensity histogram h[k] for k in 0..255 (pure NumPy)."""
    arr = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    vals = arr[valid_mask > 0] if valid_mask is not None else arr.ravel()
    return np.bincount(vals, minlength=256).astype(np.int64)


def compute_entropy_whitebox(gray: np.ndarray, valid_mask: np.ndarray | None = None) -> float:
    """Shannon Entropy (bits/pixel): E = -sum_{p_k > 0} p_k * log2(p_k)."""
    hist = compute_histogram_whitebox(gray, valid_mask=valid_mask)
    total = int(np.sum(hist))
    if total == 0:
        return 0.0
    probs = hist[hist > 0].astype(np.float64) / total
    return float(-np.sum(probs * np.log2(probs)))


def conv2d_same_reflect_whitebox(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Pure NumPy 2D convolution/correlation with reflect border padding."""
    arr = img.astype(np.float64)
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(arr, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
    h, w = arr.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            weight = float(kernel[i, j])
            if weight != 0.0:
                out += weight * padded[i:i + h, j:j + w]
    return out


def compute_sharpness_textbook_whitebox(
    gray: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> float:
    """Textbook Sharpness G (Dinh Phu Hung, 2020, pp. 32-34) on normalized [0, 1] image:
      Gx(i, j) = I(i+1, j) - I(i, j)   (0 at i = M-1)
      Gy(i, j) = I(i, j+1) - I(i, j)   (0 at j = N-1)
      G = (1 / (M*N)) * sum_{i,j} sqrt(Gx(i,j)^2 + Gy(i,j)^2)
    When valid_mask is given, averages over interior valid pixels (mask[i,j] & mask[i+1,j] & mask[i,j+1])
    to avoid artificial gradient spikes along the vignette rim.
    """
    arr = gray.astype(np.float64) / 255.0
    gx = np.zeros_like(arr)
    gy = np.zeros_like(arr)
    gx[:-1, :] = arr[1:, :] - arr[:-1, :]
    gy[:, :-1] = arr[:, 1:] - arr[:, :-1]
    mag = np.sqrt(gx * gx + gy * gy)

    if valid_mask is not None:
        m = valid_mask > 0
        interior = m.copy()
        interior[:-1, :] &= m[1:, :]
        interior[:, :-1] &= m[:, 1:]
        vals = mag[interior]
        return float(np.mean(vals)) if vals.size > 0 else float(np.mean(mag[m])) if np.any(m) else 0.0
    return float(np.sum(mag) / arr.size)


def compute_sharpness_sobel_whitebox(
    gray: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> float:
    """Reference Sharpness (3x3 Sobel Gradient Magnitude Mean on [0..255])."""
    sobel_x = np.array([[-1.0, 0.0, 1.0],
                        [-2.0, 0.0, 2.0],
                        [-1.0, 0.0, 1.0]], dtype=np.float64)
    sobel_y = np.array([[-1.0, -2.0, -1.0],
                        [ 0.0,  0.0,  0.0],
                        [ 1.0,  2.0,  1.0]], dtype=np.float64)
    gx = conv2d_same_reflect_whitebox(gray, sobel_x)
    gy = conv2d_same_reflect_whitebox(gray, sobel_y)
    mag = np.sqrt(gx * gx + gy * gy)
    if valid_mask is not None:
        m = valid_mask > 0
        # Exclude 1-px rim of valid_mask so Sobel doesn't bleed across vignette border
        m_in = binary_erode_square_whitebox(m, radius=1)
        vals = mag[m_in] if np.any(m_in) else mag[m]
        return float(np.mean(vals)) if vals.size > 0 else 0.0
    return float(np.sum(mag) / gray.size)


# Backward-compatible alias
def compute_sharpness_whitebox(gray: np.ndarray, valid_mask: np.ndarray | None = None) -> float:
    return compute_sharpness_sobel_whitebox(gray, valid_mask=valid_mask)


def compute_quality_metrics(
    gray: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute all 4 required baseline metrics (both [0..255] and normalized [0..1] textbook scales)."""
    mu = compute_mean_whitebox(gray, valid_mask=valid_mask)
    var = compute_variance_whitebox(gray, mu=mu, valid_mask=valid_mask)
    std = float(np.sqrt(var))
    mu_norm = mu / 255.0
    var_norm = var / (255.0 * 255.0)
    entropy = compute_entropy_whitebox(gray, valid_mask=valid_mask)
    g_textbook = compute_sharpness_textbook_whitebox(gray, valid_mask=valid_mask)
    g_sobel = compute_sharpness_sobel_whitebox(gray, valid_mask=valid_mask)

    vals = gray[valid_mask > 0] if valid_mask is not None else gray.ravel()
    dark_pixel_pct = float(np.mean(vals < 15) * 100.0) if vals.size > 0 else 0.0
    bright_pixel_pct = float(np.mean(vals > 240) * 100.0) if vals.size > 0 else 0.0
    sat_pixel_pct = float(np.mean((vals == 0) | (vals == 255)) * 100.0) if vals.size > 0 else 0.0

    return {
        "mu": round(mu, 4),
        "mu_norm": round(mu_norm, 4),
        "sigma2": round(var, 4),
        "sigma2_norm": round(var_norm, 4),
        "sigma": round(std, 4),
        "entropy_E": round(entropy, 4),
        "G_textbook": round(g_textbook, 6),
        "G_sobel": round(g_sobel, 4),
        "sharpness_G": round(g_textbook, 6),
        "dark_pixel_pct": round(dark_pixel_pct, 2),
        "bright_pixel_pct": round(bright_pixel_pct, 2),
        "saturated_pixel_pct": round(sat_pixel_pct, 2),
    }


# ---------------------------------------------------------------------------
# 2. Automatic Quality Diagnosis & Downstream Parameter Hints
# ---------------------------------------------------------------------------

def diagnose_quality(
    metrics: dict[str, float],
    vignette_info: dict[str, Any] | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Automatically tag image quality conditions from valid-FOV metrics + vignette status."""
    th = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    tags: list[str] = []
    hints: list[str] = []

    if vignette_info is not None and vignette_info.get("has_vignette", False):
        tags.append("co_vien_den_ong_kinh")
        hints.append(
            f"Module 2-3: dung 01_valid_mask.png loai vien den ({vignette_info['vignette_border_pct']:.1f}%) "
            "truoc khi tinh Gamma, Stretch va Histogram"
        )

    if metrics["mu"] < th["dark_mu_max"]:
        tags.append("qua_toi")
        hints.append("Module 2: dung Gamma < 1 (vd: gamma=0.55-0.75) hoac Logarit de nang sang vung da")
    if metrics["mu"] > th["bright_mu_min"]:
        tags.append("qua_sang")
        hints.append("Module 2: dung Gamma > 1 (vd: gamma=1.5-2.0) de nen vung loa sang")
    if metrics["sigma2"] < th["low_contrast_var_max"]:
        tags.append("tuong_phan_kem")
        hints.append("Module 2-3: dung Keo dan tuong phan (2%-98%) va Masked Histogram / CLAHE")

    # Primary blur check uses textbook G_textbook on [0, 1]; fall back to sharpness_G if legacy dict
    g_val = metrics.get("G_textbook", metrics.get("sharpness_G", 1.0))
    if g_val < th["blur_g_textbook_max"]:
        tags.append("bi_mo")
        hints.append("Module 5-6: dung loc thong cao Gaussian/Butterworth va lam net Laplacian")
    if metrics["entropy_E"] < th["low_entropy_max"]:
        tags.append("thong_tin_thap")
        hints.append("Module 3: can bang Histogram cuc bo trong vung hop le de mo rong dai muc xam")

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
    """Verify pure NumPy implementations against exact analytical textbook values:
    - Case 0: Exact 3x3 matrix from Dinh Phu Hung (2020, pp. 32-34)
    - Cases 1-3: Analytical 4x4 sanity matrices
    """
    results: list[dict[str, Any]] = []

    # Case 0: Exact 3x3 textbook matrix (Dinh Phu Hung, 2020, pp. 32-34)
    # Expected on [0, 1]: Mean = 0.4889, Var = 0.0899, Entropy = 2.4194, G_textbook = 0.4979
    m_tb = np.array([
        [255, 102,  51],
        [ 51, 153, 204],
        [153,   0, 153],
    ], dtype=np.uint8)
    r0 = compute_quality_metrics(m_tb)
    ok0 = (
        abs(r0["mu_norm"] - 0.4889) < 1e-4
        and abs(r0["sigma2_norm"] - 0.0899) < 1e-4
        and abs(r0["entropy_E"] - 2.4194) < 1e-4
        and abs(r0["G_textbook"] - 0.4979) < 1e-4
    )
    results.append({
        "case": "3x3 Textbook [0,1] (Dinh Phu Hung 2020, pp.32-34)",
        "expected": {"mu": 0.4889, "sigma2": 0.0899, "E": 2.4194, "G": 0.4979},
        "computed": {"mu": r0["mu_norm"], "sigma2": r0["sigma2_norm"], "E": r0["entropy_E"], "G": round(r0["G_textbook"], 4)},
        "passed": ok0,
    })

    # Case 1: Constant 4x4 matrix (all 100) -> mu=100, var=0, E=0, G_textbook=0, G_sobel=0
    m_const = np.full((4, 4), 100, dtype=np.uint8)
    r1 = compute_quality_metrics(m_const)
    ok1 = (
        abs(r1["mu"] - 100.0) < 1e-9
        and abs(r1["sigma2"] - 0.0) < 1e-9
        and abs(r1["entropy_E"] - 0.0) < 1e-9
        and abs(r1["G_textbook"] - 0.0) < 1e-9
        and abs(r1["G_sobel"] - 0.0) < 1e-9
    )
    results.append({
        "case": "4x4 Constant (all 100)",
        "expected": {"mu": 100.0, "sigma2": 0.0, "E": 0.0, "G": 0.0},
        "computed": {"mu": r1["mu"], "sigma2": r1["sigma2"], "E": r1["entropy_E"], "G": r1["G_textbook"]},
        "passed": ok1,
    })

    # Case 2: 4x4 Binary half-split (left 2 cols = 0, right 2 cols = 200)
    # Analytical: mu=100, var=10000, E=1.0 bit; G_textbook = 4*(200/255)/16 = 50/255 = 0.196078
    m_half = np.hstack([np.zeros((4, 2), dtype=np.uint8), np.full((4, 2), 200, dtype=np.uint8)])
    r2 = compute_quality_metrics(m_half)
    g2_tb_exp = (4.0 * (200.0 / 255.0)) / 16.0
    gx_cv = cv2.Sobel(m_half.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy_cv = cv2.Sobel(m_half.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    g2_sobel_ref = float(np.mean(np.sqrt(gx_cv ** 2 + gy_cv ** 2)))
    ok2 = (
        abs(r2["mu"] - 100.0) < 1e-9
        and abs(r2["sigma2"] - 10000.0) < 1e-9
        and abs(r2["entropy_E"] - 1.0) < 1e-9
        and abs(compute_sharpness_textbook_whitebox(m_half) - g2_tb_exp) < 1e-9
        and abs(compute_sharpness_sobel_whitebox(m_half) - g2_sobel_ref) < 1e-9
    )
    results.append({
        "case": "4x4 Half-Split (0 | 200)",
        "expected": {"mu": 100.0, "sigma2": 10000.0, "E": 1.0, "G": round(g2_tb_exp, 6)},
        "computed": {"mu": r2["mu"], "sigma2": r2["sigma2"], "E": r2["entropy_E"], "G": r2["G_textbook"]},
        "passed": ok2,
    })

    # Case 3: 4x4 Linear Ramp (0, 10, ..., 150) -> mu=75, var=2125, E=4.0 bits
    m_ramp = (np.arange(16, dtype=np.uint8).reshape(4, 4) * 10)
    r3 = compute_quality_metrics(m_ramp)
    g3_tb_raw = compute_sharpness_textbook_whitebox(m_ramp)
    gx_cv3 = cv2.Sobel(m_ramp.astype(np.float64), cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy_cv3 = cv2.Sobel(m_ramp.astype(np.float64), cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    g3_sobel_ref = float(np.mean(np.sqrt(gx_cv3 ** 2 + gy_cv3 ** 2)))
    ok3 = (
        abs(r3["mu"] - 75.0) < 1e-9
        and abs(r3["sigma2"] - 2125.0) < 1e-9
        and abs(r3["entropy_E"] - 4.0) < 1e-9
        and abs(compute_sharpness_sobel_whitebox(m_ramp) - g3_sobel_ref) < 1e-9
    )
    results.append({
        "case": "4x4 Linear Ramp (0..150)",
        "expected": {"mu": 75.0, "sigma2": 2125.0, "E": 4.0, "G": round(g3_tb_raw, 6)},
        "computed": {"mu": r3["mu"], "sigma2": r3["sigma2"], "E": r3["entropy_E"], "G": r3["G_textbook"]},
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
    - <output_dir>/01_valid_mask.png
    - <output_dir>/qa_baseline.json
    """
    img_path = Path(image_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    gray = bgr_to_gray_whitebox(img_bgr)
    valid_mask, vignette_info = detect_valid_fov_mask_whitebox(gray)

    metrics_full = compute_quality_metrics(gray, valid_mask=None)
    metrics_valid = compute_quality_metrics(gray, valid_mask=valid_mask)
    # Diagnose strictly on valid skin FOV + vignette status (avoids false dark-image diagnosis!)
    diagnosis = diagnose_quality(metrics_valid, vignette_info=vignette_info, thresholds=thresholds)

    gray_out_path = out_dir / "01_gray.npy"
    valid_mask_path = out_dir / "01_valid_mask.png"
    json_out_path = out_dir / "qa_baseline.json"

    np.save(gray_out_path, gray)
    cv2.imwrite(str(valid_mask_path), valid_mask)

    payload = {
        "module": "M01_Quality_Diagnosis",
        "input_file": img_path.name,
        "shape_hw": [int(gray.shape[0]), int(gray.shape[1])],
        "dtype": str(gray.dtype),
        "vignette_info": vignette_info,
        "metrics": metrics_valid,          # Primary metrics (valid FOV, used downstream)
        "metrics_full_image": metrics_full, # Full-image metrics for transparent comparison
        "diagnosis": diagnosis,
        "artifacts": {
            "gray_npy": gray_out_path.name,
            "valid_mask_png": valid_mask_path.name,
            "baseline_json": json_out_path.name,
        },
    }
    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload
