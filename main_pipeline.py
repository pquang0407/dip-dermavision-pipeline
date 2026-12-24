"""DermaVision (Nhom02) — Complete 7-Module Classical Image Processing Pipeline Orchestrator.

End-to-End Cumulative Pipeline (M1 -> M2 -> M3 -> M4 -> M5 -> M6 -> M7):
- M1: Quality Diagnosis & Valid FOV Mask (01_gray.npy, 01_valid_mask.png, qa_baseline.json)
- M2: Photometric LUT & Border-Aware ROI A-B-C-D (02_photo.npy, 02_roi_mask.png, m02_metrics.json)
- M3: Histogram Processing & Masked Matching (03_norm_local.npy, m03_metrics.json)
- M4: Spatial Filtering, Separable Gaussian & Cosine/ZNCC Matching (04_spatial_clean.npy, m04_metrics.json)
- M5: Frequency-Domain 6-Step Fourier 2D Filtering (05_freq_clean.npy, spectrum.png, m05_metrics.json)
- M6: Laplacian Sharpening, 6 Edge Detectors (incl. Canny) & Overlay (06_sharpened.npy, 06_edges.png, 06_lesion_overlay.png)
- M7: Lossless Compression RLE/Huffman/LZW + Exact Verification (07_archive.bin, m07_metrics.json)

Supports full Live Tuning CLI flags across all modules for oral defense.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modules.m01_quality import run_module1, verify_whitebox_small_matrices
from modules.m02_point_piecewise import run_module2, verify_m02_whitebox_small_matrices
from modules.m03_histogram import run_module3, verify_m03_whitebox_small_matrices
from modules.m04_spatial_filter import run_module4, verify_m04_whitebox_small_matrices
from modules.m05_frequency import run_module5, verify_m05_whitebox_small_matrices
from modules.m06_edge_sharpen import run_module6, verify_m06_whitebox_small_matrices
from modules.m07_compression import run_module7, verify_m07_whitebox_small_matrices


ROOT = Path(__file__).resolve().parent


def run_pipeline_single(
    img_path: Path,
    out_dir: Path,
    gamma: float | None = None,
    slice_low: int | None = None,
    slice_high: int | None = None,
    roi_method: str = "D",
    m3_method: str = "masked_matching",
    m3_rule: str = "textbook",
    clip_limit: float = 2.0,
    m4_filter: str = "median",
    m4_ksize: int = 3,
    m4_sigma: float = 1.0,
    m5_filter: str = "gaussian_lp",
    m5_d0: float = 40.0,
    m5_order: int = 2,
    m6_alpha: float = 0.4,
    run_noise_benchmark: bool = True,
) -> dict:
    r1 = run_module1(img_path, out_dir)
    r2 = run_module2(
        out_dir, out_dir,
        gamma=gamma, slice_low=slice_low, slice_high=slice_high, roi_method=roi_method,
    )
    r3 = run_module3(
        out_dir, out_dir,
        ref_path=ROOT / "data" / "golden_ref.png",
        method=m3_method, matching_rule=m3_rule, clip_limit=clip_limit,
    )
    r4 = run_module4(
        out_dir, out_dir,
        template_path=ROOT / "data" / "template.png",
        filter_name=m4_filter, ksize=m4_ksize, sigma=m4_sigma,
        run_noise_benchmark=run_noise_benchmark,
    )
    r5 = run_module5(out_dir, out_dir, filter_type=m5_filter, d0=m5_d0, order=m5_order)
    r6 = run_module6(out_dir, out_dir, raw_img_path=img_path, sharp_alpha=m6_alpha)
    r7 = run_module7(out_dir, out_dir)
    return {"m01": r1, "m02": r2, "m03": r3, "m04": r4, "m05": r5, "m06": r6, "m07": r7}


def run_all_raw(raw_dir: Path, out_root: Path, **kwargs) -> list[dict]:
    imgs = sorted([p for p in raw_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not imgs:
        raise FileNotFoundError(f"No images found in {raw_dir}")

    summary = []
    for idx, img_path in enumerate(imgs):
        sub_out = out_root / img_path.stem
        res = run_pipeline_single(img_path, sub_out, **kwargs)
        summary.append(res)
        if idx == 0:
            run_pipeline_single(img_path, out_root, **kwargs)

    with open(out_root / "pipeline_summary_m01_m07.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DermaVision Full 7-Module Pipeline Runner (Nhom02)")
    parser.add_argument("--input", type=str, default=None, help="Single input image (default: all data/raw/)")
    parser.add_argument("--output", type=str, default=str(ROOT / "outputs"), help="Output directory")
    parser.add_argument("--gamma", type=float, default=None, help="M2 Live Tuning: override gamma")
    parser.add_argument("--slice-low", type=int, default=None, help="M2 Live Tuning: slice A (switches to method B)")
    parser.add_argument("--slice-high", type=int, default=None, help="M2 Live Tuning: slice B (switches to method B)")
    parser.add_argument("--roi-method", type=str, default="D", choices=["A", "B", "C", "D"])
    parser.add_argument("--m3-method", type=str, default="masked_matching",
                        choices=["global_he", "masked_he", "hist_matching", "masked_matching", "local_stat", "masked_matching_local", "clahe"])
    parser.add_argument("--m3-rule", type=str, default="textbook", choices=["textbook", "nearest_cdf"])
    parser.add_argument("--clip-limit", type=float, default=2.0)
    parser.add_argument("--m4-filter", type=str, default="median", choices=["mean", "binomial", "gaussian", "median"])
    parser.add_argument("--m4-ksize", type=int, default=3, choices=[3, 5, 7])
    parser.add_argument("--m4-sigma", type=float, default=1.0)
    parser.add_argument("--m5-filter", type=str, default="gaussian_lp",
                        choices=["ideal_lp", "ideal_hp", "gaussian_lp", "gaussian_hp", "butterworth_lp", "butterworth_hp"])
    parser.add_argument("--m5-d0", type=float, default=40.0)
    parser.add_argument("--m5-order", type=int, default=2)
    parser.add_argument("--m6-alpha", type=float, default=0.4)
    args = parser.parse_args()

    all_wb = [
        ("M1", verify_whitebox_small_matrices()),
        ("M2", verify_m02_whitebox_small_matrices()),
        ("M3", verify_m03_whitebox_small_matrices()),
        ("M4", verify_m04_whitebox_small_matrices()),
        ("M5", verify_m05_whitebox_small_matrices()),
        ("M6", verify_m06_whitebox_small_matrices()),
        ("M7", verify_m07_whitebox_small_matrices()),
    ]
    for name, checks in all_wb:
        if not all(c["passed"] for c in checks):
            raise RuntimeError(f"{name} White-box verification failed: {checks}")
    wb_str = ", ".join(f"{n}:{len(c)}/{len(c)}" for n, c in all_wb)
    print(f"[OK] All 7-Module White-box textbook checks passed ({wb_str}).")

    effective_roi = "B" if (args.slice_low is not None or args.slice_high is not None) else args.roi_method
    out_root = Path(args.output)
    kw = dict(
        gamma=args.gamma, slice_low=args.slice_low, slice_high=args.slice_high,
        roi_method=args.roi_method, m3_method=args.m3_method, m3_rule=args.m3_rule,
        clip_limit=args.clip_limit, m4_filter=args.m4_filter, m4_ksize=args.m4_ksize,
        m4_sigma=args.m4_sigma, m5_filter=args.m5_filter, m5_d0=args.m5_d0,
        m5_order=args.m5_order, m6_alpha=args.m6_alpha,
    )

    if args.input:
        res = run_pipeline_single(Path(args.input), out_root, **kw)
        m1, m6, m7 = res["m01"]["metrics"], res["m06"]["metrics_after_m6_sharpened"], res["m07"]["compression_results"]
        roi = res["m02"]["roi_stats"]
        conf = res["m02"]["diagnostics_m2"]["roi_confidence"]
        tm = res["m04"]["template_matching"]
        print(f"[M1->M7] {res['m01']['input_file']} | ROI={roi['roi_area_pct_valid_skin']:.2f}%({effective_roi},{conf}) | ZNCC={tm.get('max_zncc_corr')}({tm.get('accepted')})")
        print(f"  G_tb: M1={m1['G_textbook']:.5f} -> M6_sharp={m6['G_textbook']:.5f} | Canny edge={res['m06']['edge_detectors_summary']['canny']['edge_density_pct']:.2f}%")
        print(f"  M7 Lossless ({res['m07']['all_lossless_verified']}): ROI_RLE Cr={m7['roi_mask_rle_row']['Cr']}x | Edge_RLE Cr={m7['edge_map_rle_row']['Cr']}x | Huff Cr={m7['sharpened_huffman']['Cr']}x | LZW Cr={m7['sharpened_lzw']['Cr']}x")
    else:
        summary = run_all_raw(ROOT / "data" / "raw", out_root, **kw)
        print(f"\n[M1 -> M7] Processed {len(summary)} raw images (ROI={effective_roi}, M3={args.m3_method}, M4={args.m4_filter}, M5={args.m5_filter} D0={args.m5_d0}):")
        for item in summary:
            fn = item["m01"]["input_file"]
            roi = item["m02"]["roi_stats"]
            conf = item["m02"]["diagnostics_m2"]["roi_confidence"]
            tm = item["m04"]["template_matching"]
            m6 = item["m06"]["metrics_after_m6_sharpened"]
            m7 = item["m07"]["compression_results"]
            print(
                f"  - {fn:22s} | ROI={roi['roi_area_pct_valid_skin']:5.2f}%({conf:14s}) | "
                f"ZNCC={tm.get('max_zncc_corr', 0):5.3f}({str(tm.get('accepted')):5s}) | "
                f"M6_G={m6['G_textbook']:.5f} | "
                f"Cr[ROI_RLE={m7['roi_mask_rle_row']['Cr']:5.1f}x, Huff={m7['sharpened_huffman']['Cr']:.2f}x, LZW={m7['sharpened_lzw']['Cr']:.2f}x]"
            )


if __name__ == "__main__":
    main()
