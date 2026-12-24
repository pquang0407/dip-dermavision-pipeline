"""Module 4: Spatial Filtering, Separable Gaussian Speedup & Cosine Template Matching (White-box NumPy).

Syllabus deliverables:
- Input : 03_norm_local.npy, 01_valid_mask.png, data/template.png
- Core  : Pure NumPy White-box implementations:
            1. 4 Spatial Filters (k = 3x3, 5x5, 7x7):
               Mean (Box), Binomial (Pascal), Gaussian (2D & Separable 1D x 1D), Median
            2. Separable Gaussian speedup verification: theoretical C = m*n/(m+n) vs actual ms
            3. Controlled Noise Injection (Salt & Pepper + Gaussian noise, fixed seed=42)
               and quantitative evaluation via pure-NumPy MSE, PSNR (dB), SSIM & runtime (ms)
            4. Normalized Cosine Correlation Template Matching (template.png 96x96)
               with (x, y) localization and low-similarity rejection threshold
- Verify: White-box verification on small textbook matrices (5/5 checks)
- Output: 04_spatial_clean.npy, m04_metrics.json
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.m01_quality import compute_quality_metrics, conv2d_same_reflect_whitebox


# ---------------------------------------------------------------------------
# 1. Pure NumPy Spatial Filters (Mean, Binomial, Gaussian 2D/Separable, Median)
# ---------------------------------------------------------------------------

def conv1d_axis_reflect_whitebox(arr: np.ndarray, k1d: np.ndarray, axis: int) -> np.ndarray:
    """Pure NumPy 1D convolution along axis 0 (vertical) or axis 1 (horizontal) with reflect padding."""
    f = arr.astype(np.float64)
    k = len(k1d)
    pad = k // 2
    h, w = f.shape
    out = np.zeros((h, w), dtype=np.float64)
    if axis == 1:
        padded = np.pad(f, ((0, 0), (pad, pad)), mode="reflect")
        for j in range(k):
            out += float(k1d[j]) * padded[:, j:j + w]
    elif axis == 0:
        padded = np.pad(f, ((pad, pad), (0, 0)), mode="reflect")
        for i in range(k):
            out += float(k1d[i]) * padded[i:i + h, :]
    else:
        raise ValueError("axis must be 0 or 1")
    return out


def mean_filter_whitebox(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Mean (Box) filter via separable 1D averaging (exact same math as 2D uniform kernel)."""
    k1d = np.full(ksize, 1.0 / ksize, dtype=np.float64)
    tmp = conv1d_axis_reflect_whitebox(gray, k1d, axis=1)
    out = conv1d_axis_reflect_whitebox(tmp, k1d, axis=0)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def binomial_kernel_1d_whitebox(ksize: int) -> np.ndarray:
    """Exact 1D Pascal triangle binomial kernel of odd length ksize."""
    n = ksize - 1
    row = np.array([math.comb(n, i) for i in range(ksize)], dtype=np.float64)
    return row / np.sum(row)


def binomial_filter_whitebox(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Binomial filter using separable Pascal 1D kernel."""
    k1d = binomial_kernel_1d_whitebox(ksize)
    tmp = conv1d_axis_reflect_whitebox(gray, k1d, axis=1)
    out = conv1d_axis_reflect_whitebox(tmp, k1d, axis=0)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def gaussian_kernel_1d_whitebox(ksize: int, sigma: float | None = None) -> np.ndarray:
    """Exact 1D Gaussian kernel normalized to sum = 1."""
    if sigma is None or sigma <= 0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8
    r = ksize // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return g / np.sum(g)


def gaussian_filter_2d_whitebox(gray: np.ndarray, ksize: int = 5, sigma: float | None = None) -> np.ndarray:
    """Direct 2D Gaussian convolution (O(H*W*k^2))."""
    k1d = gaussian_kernel_1d_whitebox(ksize, sigma=sigma)
    k2d = np.outer(k1d, k1d)
    out = conv2d_same_reflect_whitebox(gray, k2d)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def gaussian_filter_separable_whitebox(gray: np.ndarray, ksize: int = 5, sigma: float | None = None) -> np.ndarray:
    """Separable 1D x 1D Gaussian convolution (O(H*W*2k)), mathematically identical to 2D."""
    k1d = gaussian_kernel_1d_whitebox(ksize, sigma=sigma)
    tmp = conv1d_axis_reflect_whitebox(gray, k1d, axis=1)
    out = conv1d_axis_reflect_whitebox(tmp, k1d, axis=0)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def median_filter_whitebox(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Pure NumPy vectorized Median filter via sliding-window stack."""
    arr = gray.astype(np.uint8)
    pad = ksize // 2
    padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="reflect")
    h, w = arr.shape
    stack = np.empty((ksize * ksize, h, w), dtype=np.uint8)
    idx = 0
    for dy in range(ksize):
        for dx in range(ksize):
            stack[idx] = padded[dy:dy + h, dx:dx + w]
            idx += 1
    return np.median(stack, axis=0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Noise Simulation & Pure-NumPy Quality Metrics (MSE, PSNR, SSIM)
# ---------------------------------------------------------------------------

def add_salt_pepper_noise(gray: np.ndarray, amount: float = 0.05, seed: int = 42) -> np.ndarray:
    """Add reproducible Salt & Pepper impulse noise (50% salt=255, 50% pepper=0)."""
    rng = np.random.default_rng(seed)
    out = gray.copy()
    u = rng.random(gray.shape)
    out[u < (amount / 2.0)] = 0
    out[(u >= (amount / 2.0)) & (u < amount)] = 255
    return out


def add_gaussian_noise(gray: np.ndarray, sigma: float = 15.0, seed: int = 42) -> np.ndarray:
    """Add reproducible zero-mean additive Gaussian noise N(0, sigma^2)."""
    rng = np.random.default_rng(seed)
    noisy = gray.astype(np.float64) + rng.normal(0.0, sigma, size=gray.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def compute_mse_psnr_whitebox(clean: np.ndarray, test: np.ndarray, valid_mask: np.ndarray | None = None) -> tuple[float, float]:
    """Pure NumPy MSE and PSNR (dB) on [0..255]."""
    c = clean.astype(np.float64)
    t = test.astype(np.float64)
    diff = (c - t)[valid_mask > 0] if (valid_mask is not None and np.any(valid_mask > 0)) else (c - t).ravel()
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 0.0, float("inf")
    psnr = float(10.0 * np.log10((255.0 * 255.0) / mse))
    return mse, psnr


def compute_ssim_whitebox(clean: np.ndarray, test: np.ndarray, valid_mask: np.ndarray | None = None) -> float:
    """Pure NumPy SSIM (Wang et al., 2004) with standard constants C1=(0.01*255)^2, C2=(0.03*255)^2."""
    x = clean.astype(np.float64)
    y = test.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    k1d = gaussian_kernel_1d_whitebox(7, sigma=1.5)
    def gblur(a):
        return conv1d_axis_reflect_whitebox(conv1d_axis_reflect_whitebox(a, k1d, axis=1), k1d, axis=0)

    mu_x = gblur(x)
    mu_y = gblur(y)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = np.maximum(gblur(x * x) - mu_x2, 0.0)
    sig_y2 = np.maximum(gblur(y * y) - mu_y2, 0.0)
    sig_xy = gblur(x * y) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    if valid_mask is not None and np.any(valid_mask > 0):
        return float(np.mean(ssim_map[valid_mask > 0]))
    return float(np.mean(ssim_map))


# ---------------------------------------------------------------------------
# 3. Separable Gaussian Speedup Benchmark & Cosine Template Matching
# ---------------------------------------------------------------------------

def benchmark_gaussian_separable(
    shape: tuple[int, int] = (224, 224),
    ksizes: tuple[int, ...] = (3, 5, 7, 15),
    repeats: int = 5,
) -> list[dict[str, Any]]:
    """Benchmark 2D vs Separable 1D x 1D Gaussian runtime against theoretical C = mn/(m+n)."""
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    rows = []
    for k in ksizes:
        t0 = time.perf_counter()
        for _ in range(repeats):
            out2d = gaussian_filter_2d_whitebox(img, ksize=k)
        ms_2d = (time.perf_counter() - t0) / repeats * 1000.0

        t1 = time.perf_counter()
        for _ in range(repeats):
            out1d = gaussian_filter_separable_whitebox(img, ksize=k)
        ms_sep = (time.perf_counter() - t1) / repeats * 1000.0

        rows.append({
            "ksize": f"{k}x{k}",
            "ops_2d": k * k,
            "ops_sep": 2 * k,
            "theoretical_speedup_x": round((k * k) / (2.0 * k), 2),
            "ms_2d": round(ms_2d, 3),
            "ms_separable": round(ms_sep, 3),
            "measured_speedup_x": round(ms_2d / max(ms_sep, 1e-6), 2),
            "max_abs_err": int(np.max(np.abs(out2d.astype(int) - out1d.astype(int)))),
        })
    return rows


def cosine_template_matching_whitebox(
    gray: np.ndarray,
    template: np.ndarray,
    stride: int = 2,
    min_corr_threshold: float = 0.85,
    zero_mean: bool = False,
    min_patch_std: float = 1e-3,
) -> dict[str, Any]:
    """Pure NumPy Template Matching supporting both:
    - zero_mean=False: Raw Cosine Correlation (syllabus baseline)
    - zero_mean=True : Zero-Mean Normalized Cross-Correlation (ZNCC, immune to flat/DC bias!)
    Gracefully returns status='TEMPLATE_TOO_LARGE' when template > image (no crash on unseen small images).
    """
    img = gray.astype(np.float64)
    tpl = template.astype(np.float64)
    h, w = img.shape
    th, tw = tpl.shape
    if th > h or tw > w:
        return {
            "status": "TEMPLATE_TOO_LARGE",
            "mode": "ZNCC" if zero_mean else "Cosine",
            "best_x": None, "best_y": None,
            "template_hw": [int(th), int(tw)],
            "image_hw": [int(h), int(w)],
            "max_corr": 0.0,
            "max_cosine_corr": 0.0,
            "threshold": float(min_corr_threshold),
            "accepted": False,
            "corr_map": np.zeros((1, 1), dtype=np.float64),
        }

    tpl_v = (tpl - float(np.mean(tpl))) if zero_mean else tpl
    t_norm = float(np.linalg.norm(tpl_v))
    if t_norm < 1e-12:
        return {
            "status": "DEGENERATE_TEMPLATE",
            "mode": "ZNCC" if zero_mean else "Cosine",
            "best_x": 0, "best_y": 0, "template_hw": [int(th), int(tw)],
            "max_corr": 0.0, "max_cosine_corr": 0.0, "threshold": float(min_corr_threshold),
            "accepted": False, "corr_map": np.zeros((1, 1), dtype=np.float64),
        }

    ys = list(range(0, h - th + 1, stride))
    xs = list(range(0, w - tw + 1, stride))
    corr_map = np.zeros((len(ys), len(xs)), dtype=np.float64)

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            patch = img[y:y + th, x:x + tw]
            if zero_mean:
                if float(np.std(patch)) < min_patch_std:
                    corr_map[iy, ix] = 0.0
                    continue
                patch_v = patch - float(np.mean(patch))
            else:
                patch_v = patch
            p_norm = float(np.linalg.norm(patch_v))
            if p_norm > 1e-12:
                corr_map[iy, ix] = float(np.sum(patch_v * tpl_v) / (p_norm * t_norm))

    best_flat = int(np.argmax(corr_map))
    by_i, bx_i = np.unravel_index(best_flat, corr_map.shape)
    best_y, best_x = ys[int(by_i)], xs[int(bx_i)]
    max_corr = float(corr_map[by_i, bx_i])

    return {
        "status": "OK",
        "mode": "ZNCC" if zero_mean else "Cosine",
        "best_x": int(best_x),
        "best_y": int(best_y),
        "template_hw": [int(th), int(tw)],
        "max_corr": round(max_corr, 4),
        "max_cosine_corr": round(max_corr, 4),
        "threshold": float(min_corr_threshold),
        "accepted": bool(max_corr >= min_corr_threshold),
        "corr_map": corr_map,
    }


def zncc_template_matching_whitebox(
    gray: np.ndarray,
    template: np.ndarray,
    stride: int = 2,
    min_corr_threshold: float = 0.85,
) -> dict[str, Any]:
    """Zero-Mean Normalized Cross-Correlation (ZNCC) wrapper."""
    return cosine_template_matching_whitebox(
        gray, template, stride=stride, min_corr_threshold=min_corr_threshold, zero_mean=True
    )


# ---------------------------------------------------------------------------
# 4. White-box Textbook Verification
# ---------------------------------------------------------------------------

def verify_m04_whitebox_small_matrices() -> list[dict[str, Any]]:
    """Verify M4 White-box filters, metrics, and template matching (5/5 checks)."""
    checks = []

    # 1. Mean & Binomial preserve constant image exactly
    c_img = np.full((9, 9), 110, dtype=np.uint8)
    ok1 = bool(np.array_equal(mean_filter_whitebox(c_img, 3), c_img) and np.array_equal(binomial_filter_whitebox(c_img, 5), c_img))
    checks.append({"case": "Mean 3x3 & Binomial 5x5 Constant Preservation", "passed": ok1})

    # 2. Gaussian 2D == Separable 1D x 1D (max_abs_err == 0)
    rng = np.random.default_rng(12)
    r_img = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
    g2d = gaussian_filter_2d_whitebox(r_img, ksize=5, sigma=1.2)
    gsep = gaussian_filter_separable_whitebox(r_img, ksize=5, sigma=1.2)
    checks.append({"case": "Gaussian 5x5 2D vs Separable 1D x 1D Exactness", "passed": bool(np.array_equal(g2d, gsep))})

    # 3. Median 3x3 completely removes single salt impulse spike
    sp_img = np.full((9, 9), 50, dtype=np.uint8)
    sp_img[4, 4] = 255
    med_out = median_filter_whitebox(sp_img, ksize=3)
    checks.append({"case": "Median 3x3 Impulse Noise Elimination (255 -> 50)", "passed": bool(int(med_out[4, 4]) == 50)})

    # 4. MSE, PSNR, SSIM sanity on identical images
    mse, psnr = compute_mse_psnr_whitebox(r_img, r_img)
    ssim = compute_ssim_whitebox(r_img, r_img)
    checks.append({"case": "MSE=0, PSNR=inf, SSIM=1.0 on Identical Images", "passed": bool(mse == 0.0 and math.isinf(psnr) and abs(ssim - 1.0) < 1e-6)})

    # 5. Cosine Template Matching finds exact planted patch with corr = 1.0
    bg = rng.integers(20, 200, size=(32, 32), dtype=np.uint8)
    tpl = bg[10:18, 12:20].copy()
    tm = cosine_template_matching_whitebox(bg, tpl, stride=1, min_corr_threshold=0.95)
    ok5 = (tm["best_y"] == 10) and (tm["best_x"] == 12) and (abs(tm["max_cosine_corr"] - 1.0) < 1e-4) and tm["accepted"]
    checks.append({"case": "Cosine Template Matching Exact Localization (corr=1.0)", "passed": ok5})

    return checks


# ---------------------------------------------------------------------------
# 5. Module Entrypoint (Cumulative from M3 -> Outputs M4)
# ---------------------------------------------------------------------------

def run_module4(
    m3_dir: str | Path,
    output_dir: str | Path | None = None,
    template_path: str | Path | None = None,
    filter_name: str = "median",
    ksize: int = 3,
    sigma: float = 1.0,
    run_noise_benchmark: bool = True,
) -> dict[str, Any]:
    """Run Module 4 on Module 3 output (03_norm_local.npy):
      - Apply selected clean spatial filter (default: median 3x3) -> 04_spatial_clean.npy
      - Run controlled Salt&Pepper + Gaussian noise denoising benchmark across 4 filters
      - Run Separable Gaussian speedup benchmark
      - Run Cosine Template Matching with data/template.png
    """
    in_dir = Path(m3_dir)
    out_dir = in_dir if output_dir is None else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_in = np.load(in_dir / "03_norm_local.npy")
    vmask_path = in_dir / "01_valid_mask.png"
    valid_mask = cv2.imread(str(vmask_path), cv2.IMREAD_GRAYSCALE) if vmask_path.exists() else np.full_like(img_in, 255)

    filter_fns = {
        "mean": lambda a, k: mean_filter_whitebox(a, ksize=k),
        "binomial": lambda a, k: binomial_filter_whitebox(a, ksize=k),
        "gaussian": lambda a, k: gaussian_filter_separable_whitebox(a, ksize=k, sigma=sigma),
        "median": lambda a, k: median_filter_whitebox(a, ksize=k),
    }
    if filter_name not in filter_fns:
        raise ValueError(f"Unsupported filter_name: {filter_name}")

    t_sel = time.perf_counter()
    clean_out = filter_fns[filter_name](img_in, ksize)
    sel_ms = (time.perf_counter() - t_sel) * 1000.0
    clean_out = np.where(valid_mask > 0, clean_out, np.uint8(0)).astype(np.uint8)

    out_npy = out_dir / "04_spatial_clean.npy"
    np.save(out_npy, clean_out)

    # Controlled noise benchmark (same clean image & fixed seed=42)
    noise_bench = []
    if run_noise_benchmark:
        noisy_sp = add_salt_pepper_noise(img_in, amount=0.05, seed=42)
        noisy_gn = add_gaussian_noise(img_in, sigma=15.0, seed=42)
        for n_label, n_img in [("salt_pepper_5pct", noisy_sp), ("gaussian_sigma15", noisy_gn)]:
            mse0, psnr0 = compute_mse_psnr_whitebox(img_in, n_img, valid_mask=valid_mask)
            ssim0 = compute_ssim_whitebox(img_in, n_img, valid_mask=valid_mask)
            noise_bench.append({
                "noise": n_label, "filter": "noisy_input", "ksize": "-",
                "mse": round(mse0, 2), "psnr_db": round(psnr0, 2), "ssim": round(ssim0, 4), "time_ms": 0.0,
            })
            for fname, fn in filter_fns.items():
                for k in (3, 5):
                    t0 = time.perf_counter()
                    den = fn(n_img, k)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    mse, psnr = compute_mse_psnr_whitebox(img_in, den, valid_mask=valid_mask)
                    ssim = compute_ssim_whitebox(img_in, den, valid_mask=valid_mask)
                    noise_bench.append({
                        "noise": n_label, "filter": fname, "ksize": f"{k}x{k}",
                        "mse": round(mse, 2), "psnr_db": round(psnr, 2), "ssim": round(ssim, 4), "time_ms": round(dt_ms, 2),
                    })

    # Template Matching: run BOTH raw Cosine (syllabus) and ZNCC (zero-mean structural improvement)
    if template_path is None:
        template_path = Path(__file__).resolve().parents[1] / "data" / "template.png"
    tpl_gray = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
    if tpl_gray is not None:
        tm_cos = cosine_template_matching_whitebox(clean_out, tpl_gray, stride=4, min_corr_threshold=0.85, zero_mean=False)
        tm_zncc = zncc_template_matching_whitebox(clean_out, tpl_gray, stride=4, min_corr_threshold=0.85)
        tm_summary = {
            "cosine_baseline": {k: v for k, v in tm_cos.items() if k != "corr_map"},
            "zncc_improved": {k: v for k, v in tm_zncc.items() if k != "corr_map"},
            # Top-level convenience fields point to ZNCC
            "status": tm_zncc["status"],
            "best_x": tm_zncc["best_x"],
            "best_y": tm_zncc["best_y"],
            "max_cosine_corr": tm_cos["max_corr"],
            "max_zncc_corr": tm_zncc["max_corr"],
            "accepted": tm_zncc["accepted"],
        }
    else:
        tm_summary = {"status": "TEMPLATE_NOT_FOUND", "error": f"Template not found: {template_path}", "accepted": False}

    payload = {
        "module": "M04_Spatial_Filtering_and_Template_Matching",
        "params": {"filter_name": filter_name, "ksize": ksize, "sigma": sigma, "runtime_ms": round(sel_ms, 2)},
        "metrics_before_m4": compute_quality_metrics(img_in, valid_mask=valid_mask),
        "metrics_after_m4": compute_quality_metrics(clean_out, valid_mask=valid_mask),
        "template_matching": tm_summary,
        "noise_benchmark": noise_bench,
        "artifacts": {"spatial_clean_npy": out_npy.name},
    }
    with open(out_dir / "m04_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload
