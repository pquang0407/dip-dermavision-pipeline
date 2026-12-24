"""Module 5: 2D Frequency-Domain Filtering (Fourier 2D, Ideal/Gaussian/Butterworth & Ringing).

Syllabus 6-step frequency-domain filtering pipeline (White-box NumPy):
  1. Zero-padding (M, N) -> (P=2M, Q=2N)
  2. Centering via (-1)^(x+y)
  3. 2D Fourier Transform (manual DFT2 verified on 8x8 -> FFT2 on full image)
  4. Transfer function H(u, v): Ideal, Gaussian, Butterworth (Low-Pass & High-Pass)
  5. Inverse 2D Fourier Transform + real part + un-centering (-1)^(x+y)
  6. Crop back to original (M, N)
- Output: 05_freq_clean.npy, spectrum.png, m05_metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.m01_quality import compute_quality_metrics


# ---------------------------------------------------------------------------
# 1. Manual 2D DFT (White-box Verification) & Log Spectrum
# ---------------------------------------------------------------------------

def dft2_manual_whitebox(mat: np.ndarray) -> np.ndarray:
    """Exact 2D Discrete Fourier Transform via textbook separable DFT matrices:
        F = W_M @ f @ W_N^T,  where W_M[u, x] = exp(-j * 2*pi * u * x / M).
    Used for White-box verification on small matrices (e.g., 8x8) against np.fft.fft2.
    """
    f = mat.astype(np.complex128)
    m, n = f.shape
    u = np.arange(m, dtype=np.float64)[:, None]
    x = np.arange(m, dtype=np.float64)[None, :]
    wm = np.exp(-2j * np.pi * (u @ x) / m)

    v = np.arange(n, dtype=np.float64)[:, None]
    y = np.arange(n, dtype=np.float64)[None, :]
    wn = np.exp(-2j * np.pi * (v @ y) / n)

    return wm @ f @ wn.T


def compute_log_spectrum_u8(gray: np.ndarray) -> np.ndarray:
    """Compute centered log-magnitude Fourier spectrum normalized to uint8 [0..255]."""
    f = np.fft.fft2(gray.astype(np.float64))
    f_shift = np.fft.fftshift(f)
    mag = np.log1p(np.abs(f_shift))
    m_min, m_max = float(mag.min()), float(mag.max())
    if m_max <= m_min:
        return np.zeros_like(gray, dtype=np.uint8)
    norm = (mag - m_min) / (m_max - m_min) * 255.0
    return np.clip(np.rint(norm), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Transfer Functions H(u, v) & 6-Step Frequency-Domain Pipeline
# ---------------------------------------------------------------------------

def build_frequency_filter_whitebox(
    shape_pq: tuple[int, int],
    filter_type: str = "gaussian_lp",
    d0: float = 40.0,
    order: int = 2,
) -> np.ndarray:
    """Build centered 2D frequency transfer function H(u, v) of size (P, Q):
    Supported filter_type:
      'ideal_lp', 'ideal_hp', 'gaussian_lp', 'gaussian_hp', 'butterworth_lp', 'butterworth_hp'
    """
    p, q = shape_pq
    u = np.arange(p, dtype=np.float64)[:, None] - (p / 2.0)
    v = np.arange(q, dtype=np.float64)[None, :] - (q / 2.0)
    d = np.sqrt(u * u + v * v)
    d0_safe = max(float(d0), 1e-6)

    if filter_type == "ideal_lp":
        h = (d <= d0_safe).astype(np.float64)
    elif filter_type == "ideal_hp":
        h = (d > d0_safe).astype(np.float64)
    elif filter_type == "gaussian_lp":
        h = np.exp(-(d * d) / (2.0 * d0_safe * d0_safe))
    elif filter_type == "gaussian_hp":
        h = 1.0 - np.exp(-(d * d) / (2.0 * d0_safe * d0_safe))
    elif filter_type == "butterworth_lp":
        h = 1.0 / (1.0 + np.power(d / d0_safe, 2 * int(order)))
    elif filter_type == "butterworth_hp":
        # Avoid division by zero at DC (d=0 -> H=0)
        h = np.zeros_like(d)
        nz = d > 0
        h[nz] = 1.0 / (1.0 + np.power(d0_safe / d[nz], 2 * int(order)))
    else:
        raise ValueError(f"Unsupported filter_type: {filter_type}")
    return h


def frequency_filter_6step_whitebox(
    gray: np.ndarray,
    filter_type: str = "gaussian_lp",
    d0: float = 40.0,
    order: int = 2,
    hp_boost: float = 0.0,
    pad_mode: str = "reflect",
) -> np.ndarray:
    """Exact 6-step frequency-domain filtering:
    1. Padding (M, N) -> (2M, 2N): supports 'zero' (textbook) and 'reflect' (eliminates false border edges!)
    2. Centering (-1)^(x+y)
    3. 2D FFT
    4. Multiply by H(u, v)
    5. Inverse 2D FFT + real part + un-centering (-1)^(x+y)
    6. Crop back to (M, N)
    """
    m, n = gray.shape
    p, q = 2 * m, 2 * n

    # Step 1: Padding
    f = gray.astype(np.float64)
    if pad_mode == "zero":
        padded = np.zeros((p, q), dtype=np.float64)
        padded[:m, :n] = f
    elif pad_mode == "reflect":
        # Symmetric reflect padding on bottom & right eliminates step discontinuity at (m, n)
        padded = np.pad(f, ((0, m), (0, n)), mode="reflect")
    else:
        raise ValueError("pad_mode must be 'zero' or 'reflect'")

    # Step 2: Centering (-1)^(x+y)
    y_idx = np.arange(p, dtype=np.int64)[:, None]
    x_idx = np.arange(q, dtype=np.int64)[None, :]
    sign = np.where(((y_idx + x_idx) & 1) == 0, 1.0, -1.0)
    centered = padded * sign

    # Step 3: 2D FFT
    f_uv = np.fft.fft2(centered)

    # Step 4: Filter H(u, v)
    h_uv = build_frequency_filter_whitebox((p, q), filter_type=filter_type, d0=2.0 * d0, order=order)
    if hp_boost > 0.0 and filter_type.endswith("_hp"):
        h_uv = 1.0 + float(hp_boost) * h_uv
    g_uv = f_uv * h_uv

    # Step 5: Inverse FFT + real part + un-center
    g_spatial = np.real(np.fft.ifft2(g_uv)) * sign

    # Step 6: Crop back to (M, N)
    cropped = g_spatial[:m, :n]
    return np.clip(np.rint(cropped), 0, 255).astype(np.uint8)


def demonstrate_ringing_1d(size: int = 128, d0: float = 15.0) -> dict[str, Any]:
    """Demonstrate Gibbs ringing artifact on a sharp synthetic square (200 on 40 background):
    Compares 1D center-row intensity profile of Ideal LPF vs Butterworth (n=2) vs Gaussian LPF.
    """
    synth = np.full((size, size), 40, dtype=np.uint8)
    s0, s1 = size // 4, 3 * size // 4
    synth[s0:s1, s0:s1] = 200

    out_ideal = frequency_filter_6step_whitebox(synth, "ideal_lp", d0=d0)
    out_butter = frequency_filter_6step_whitebox(synth, "butterworth_lp", d0=d0, order=2)
    out_gauss = frequency_filter_6step_whitebox(synth, "gaussian_lp", d0=d0)

    mid = size // 2
    p_orig = synth[mid, :]
    p_ideal = out_ideal[mid, :]
    p_butter = out_butter[mid, :]
    p_gauss = out_gauss[mid, :]

    # Overshoot above plateau 200 directly quantifies Gibbs ringing
    return {
        "synthetic_image": synth,
        "ideal_lp": out_ideal,
        "butterworth_lp": out_butter,
        "gaussian_lp": out_gauss,
        "profile_orig": p_orig,
        "profile_ideal": p_ideal,
        "profile_butter": p_butter,
        "profile_gauss": p_gauss,
        "overshoot_ideal": int(np.max(p_ideal)) - 200,
        "overshoot_butter": int(np.max(p_butter)) - 200,
        "overshoot_gauss": int(np.max(p_gauss)) - 200,
    }


# ---------------------------------------------------------------------------
# 3. White-box Verification
# ---------------------------------------------------------------------------

def verify_m05_whitebox_small_matrices() -> list[dict[str, Any]]:
    """Verify M5 White-box DFT2, Filter Symmetry, Parseval/DC, and Ringing detection (4/4 checks)."""
    checks = []

    # 1. Manual 2D DFT on 8x8 matrix == np.fft.fft2 (< 1e-10)
    rng = np.random.default_rng(42)
    m8 = rng.integers(0, 256, size=(8, 8), dtype=np.uint8)
    f_manual = dft2_manual_whitebox(m8)
    f_fft = np.fft.fft2(m8.astype(np.float64))
    err_dft = float(np.max(np.abs(f_manual - f_fft)))
    checks.append({"case": "8x8 Manual 2D DFT vs np.fft.fft2 (<1e-10)", "max_abs_err": err_dft, "passed": err_dft < 1e-10})

    # 2. Low-pass + High-pass complementarity: H_lp + H_hp == 1.0
    h_glp = build_frequency_filter_whitebox((32, 32), "gaussian_lp", d0=8.0)
    h_ghp = build_frequency_filter_whitebox((32, 32), "gaussian_hp", d0=8.0)
    err_comp = float(np.max(np.abs((h_glp + h_ghp) - 1.0)))
    checks.append({"case": "Gaussian LP + HP Complementarity (H_lp + H_hp == 1)", "max_abs_err": err_comp, "passed": err_comp < 1e-12})

    # 3. 6-step Gaussian LPF with Reflect Padding preserves constant DC image EXACTLY (0 border artifact!)
    c_img = np.full((32, 32), 130, dtype=np.uint8)
    out_c_ref = frequency_filter_6step_whitebox(c_img, "gaussian_lp", d0=10.0, pad_mode="reflect")
    err_dc_ref = int(np.max(np.abs(out_c_ref.astype(int) - 130)))
    checks.append({"case": "6-Step Reflect-Padded Gaussian LPF Exact DC Preservation (0 artifact)", "max_abs_err": err_dc_ref, "passed": err_dc_ref == 0})

    # 4. Ringing demonstration: Ideal LPF shows overshoot > 0 while Gaussian LPF has overshoot == 0
    ring = demonstrate_ringing_1d(size=128, d0=15.0)
    ok_ring = (ring["overshoot_ideal"] > 5) and (ring["overshoot_gauss"] <= 0)
    checks.append({
        "case": f"Gibbs Ringing Check (Ideal overshoot={ring['overshoot_ideal']} > 5, Gauss={ring['overshoot_gauss']} <= 0)",
        "max_abs_err": 0 if ok_ring else 1,
        "passed": ok_ring,
    })

    return checks


# ---------------------------------------------------------------------------
# 4. Module Entrypoint (Cumulative from M4 -> Outputs M5)
# ---------------------------------------------------------------------------

def run_module5(
    m4_dir: str | Path,
    output_dir: str | Path | None = None,
    filter_type: str = "gaussian_lp",
    d0: float = 40.0,
    order: int = 2,
    pad_mode: str = "reflect",
) -> dict[str, Any]:
    """Run Module 5 on Module 4 output (04_spatial_clean.npy) with Reflect Padding (default)
    and Zero Padding comparison, exporting 05_freq_clean.npy, spectrum.png, m05_metrics.json.
    """
    in_dir = Path(m4_dir)
    out_dir = in_dir if output_dir is None else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_in = np.load(in_dir / "04_spatial_clean.npy")
    vmask_path = in_dir / "01_valid_mask.png"
    valid_mask = cv2.imread(str(vmask_path), cv2.IMREAD_GRAYSCALE) if vmask_path.exists() else np.full_like(img_in, 255)

    spectrum_u8 = compute_log_spectrum_u8(img_in)
    out_img = frequency_filter_6step_whitebox(img_in, filter_type=filter_type, d0=d0, order=order, pad_mode=pad_mode)
    out_img = np.where(valid_mask > 0, out_img, np.uint8(0)).astype(np.uint8)

    # Compare Zero vs Reflect padding border gradient drop
    out_zero = frequency_filter_6step_whitebox(img_in, filter_type=filter_type, d0=d0, order=order, pad_mode="zero")
    out_zero = np.where(valid_mask > 0, out_zero, np.uint8(0)).astype(np.uint8)
    qm_zero = compute_quality_metrics(out_zero, valid_mask=valid_mask)
    qm_ref = compute_quality_metrics(out_img, valid_mask=valid_mask)

    out_npy = out_dir / "05_freq_clean.npy"
    spec_png = out_dir / "spectrum.png"
    np.save(out_npy, out_img)
    cv2.imwrite(str(spec_png), spectrum_u8)

    sweep = []
    for ftype in ("ideal_lp", "gaussian_lp", "butterworth_lp"):
        for d_val in (20.0, 40.0, 60.0):
            tmp = frequency_filter_6step_whitebox(img_in, filter_type=ftype, d0=d_val, order=order, pad_mode=pad_mode)
            tmp = np.where(valid_mask > 0, tmp, np.uint8(0)).astype(np.uint8)
            qm = compute_quality_metrics(tmp, valid_mask=valid_mask)
            sweep.append({
                "filter_type": ftype, "d0": d_val, "order": order if "butterworth" in ftype else "-",
                "G_textbook": qm["G_textbook"], "entropy_E": qm["entropy_E"], "sigma2": qm["sigma2"],
            })

    payload = {
        "module": "M05_Frequency_Domain_Fourier2D",
        "params": {"filter_type": filter_type, "d0": d0, "order": order, "pad_mode": pad_mode},
        "metrics_before_m5": compute_quality_metrics(img_in, valid_mask=valid_mask),
        "metrics_after_m5": qm_ref,
        "padding_comparison": {"zero_pad_G_tb": qm_zero["G_textbook"], "reflect_pad_G_tb": qm_ref["G_textbook"]},
        "cutoff_sweep": sweep,
        "artifacts": {"freq_clean_npy": out_npy.name, "spectrum_png": spec_png.name},
    }
    with open(out_dir / "m05_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload
