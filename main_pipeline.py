"""DermaVision (Nhom02) — End-to-End Classical Image Processing Pipeline Orchestrator.

Active Modules (M1 -> M2 -> M3 -> M4):
- Module 1: Quality Diagnosis (modules/m01_quality.py)
  -> 01_gray.npy, 01_valid_mask.png, qa_baseline.json
- Module 2: Photometric Enhancement & ROI Extraction (modules/m02_point_piecewise.py)
  -> 02_photo.npy, 02_roi_mask.png, m02_metrics.json (A-B-C-D ablation)
- Module 3: Histogram Processing (modules/m03_histogram.py)
  -> 03_norm_local.npy, m03_metrics.json (Global/Masked HE, Matching, Local, CLAHE)
- Module 4: Spatial Filtering & Cosine Template Matching (modules/m04_spatial_filter.py)
  -> 04_spatial_clean.npy, m04_metrics.json (4 filters, Separable speedup, PSNR/SSIM, Template Match)

Supports full Live Tuning CLI flags for oral defense.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modules.m01_quality import run_module1, verify_whitebox_small_matrices
from modules.m02_point_piecewise import run_module2, verify_m02_whitebox_small_matrices
from modules.m03_histogram import run_module3, verify_m03_whitebox_small_matrices
from modules.m04_spatial_filter import run_module4, verify_m04_whitebox_small_matrices


ROOT = Path(__file__).resolve().parent


def run_pipeline_single(
    img_path: Path,
    out_dir: Path,
    gamma: float | None = None,
    slice_low: int | None = None,
    slice_high: int | None = None,
    roi_method: str = "D",
    m3_method: str = "masked_matching",
    clip_limit: float = 2.0,
    m4_filter: str = "median",
    m4_ksize: int = 3,
    m4_sigma: float = 1.0,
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
        method=m3_method, clip_limit=clip_limit,
    )
    r4 = run_module4(
        out_dir, out_dir,
        template_path=ROOT / "data" / "template.png",
        filter_name=m4_filter, ksize=m4_ksize, sigma=m4_sigma,
        run_noise_benchmark=run_noise_benchmark,
    )
    return {"m01": r1, "m02": r2, "m03": r3, "m04": r4}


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

    with open(out_root / "pipeline_summary_m01_m04.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DermaVision Pipeline Runner M1->M4 (Nhom02)")
    parser.add_argument("--input", type=str, default=None, help="Single input image (default: all data/raw/)")
    parser.add_argument("--output", type=str, default=str(ROOT / "outputs"), help="Output directory")
    parser.add_argument("--gamma", type=float, default=None, help="M2 Live Tuning: override gamma")
    parser.add_argument("--slice-low", type=int, default=None, help="M2 Live Tuning: slice lower bound A (switches to method B)")
    parser.add_argument("--slice-high", type=int, default=None, help="M2 Live Tuning: slice upper bound B (switches to method B)")
    parser.add_argument("--roi-method", type=str, default="D", choices=["A", "B", "C", "D"], help="M2 ROI strategy")
    parser.add_argument("--m3-method", type=str, default="masked_matching", choices=["global_he", "masked_he", "hist_matching", "masked_matching", "local_stat", "clahe"], help="M3 Histogram method")
    parser.add_argument("--clip-limit", type=float, default=2.0, help="M3 CLAHE clip limit")
    parser.add_argument("--m4-filter", type=str, default="median", choices=["mean", "binomial", "gaussian", "median"], help="M4 spatial filter")
    parser.add_argument("--m4-ksize", type=int, default=3, choices=[3, 5, 7], help="M4 kernel size")
    parser.add_argument("--m4-sigma", type=float, default=1.0, help="M4 Gaussian sigma")
    args = parser.parse_args()

    m1_c = verify_whitebox_small_matrices()
    m2_c = verify_m02_whitebox_small_matrices()
    m3_c = verify_m03_whitebox_small_matrices()
    m4_c = verify_m04_whitebox_small_matrices()
    for name, checks in [("M1", m1_c), ("M2", m2_c), ("M3", m3_c), ("M4", m4_c)]:
        if not all(c["passed"] for c in checks):
            raise RuntimeError(f"{name} White-box verification failed: {checks}")
    print(f"[OK] White-box textbook verification passed (M1:{len(m1_c)}/{len(m1_c)}, M2:{len(m2_c)}/{len(m2_c)}, M3:{len(m3_c)}/{len(m3_c)}, M4:{len(m4_c)}/{len(m4_c)}).")

    effective_roi = "B" if (args.slice_low is not None or args.slice_high is not None) else args.roi_method
    out_root = Path(args.output)
    kw = dict(
        gamma=args.gamma, slice_low=args.slice_low, slice_high=args.slice_high,
        roi_method=args.roi_method, m3_method=args.m3_method, clip_limit=args.clip_limit,
        m4_filter=args.m4_filter, m4_ksize=args.m4_ksize, m4_sigma=args.m4_sigma,
    )

    if args.input:
        res = run_pipeline_single(Path(args.input), out_root, **kw)
        m1, m2, m3, m4 = res["m01"]["metrics"], res["m02"]["metrics_after_m2"], res["m03"]["metrics_selected"], res["m04"]["metrics_after_m4"]
        roi = res["m02"]["roi_stats"]
        conf = res["m02"]["diagnostics_m2"]["roi_confidence"]
        tm = res["m04"]["template_matching"]
        print(f"[M1->M4] {res['m01']['input_file']} | ROI_method={effective_roi} (conf={conf}) | M3={args.m3_method} | M4={args.m4_filter} {args.m4_ksize}x{args.m4_ksize}")
        print(f"  M1->M2->M3->M4 Valid mu : {m1['mu']:.2f} -> {m2['mu']:.2f} -> {m3['mu']:.2f} -> {m4['mu']:.2f}")
        print(f"  M1->M2->M3->M4 G_tb     : {m1['G_textbook']:.5f} -> {m2['G_textbook']:.5f} -> {m3['G_textbook']:.5f} -> {m4['G_textbook']:.5f}")
        print(f"  ROI={roi['roi_area_pct_valid_skin']:.2f}% (CC={roi['num_connected_components']}) | TemplateMatch: ({tm.get('best_x')},{tm.get('best_y')}) cos={tm.get('max_cosine_corr')} acc={tm.get('accepted')}")
    else:
        summary = run_all_raw(ROOT / "data" / "raw", out_root, **kw)
        print(f"\n[M1 -> M4] Processed {len(summary)} raw images (ROI={effective_roi}, M3={args.m3_method}, M4={args.m4_filter} {args.m4_ksize}x{args.m4_ksize}):")
        for item in summary:
            fn = item["m01"]["input_file"]
            m1, m2, m3, m4 = item["m01"]["metrics"], item["m02"]["metrics_after_m2"], item["m03"]["metrics_selected"], item["m04"]["metrics_after_m4"]
            roi = item["m02"]["roi_stats"]
            conf = item["m02"]["diagnostics_m2"]["roi_confidence"]
            tm = item["m04"]["template_matching"]
            print(
                f"  - {fn:22s} | ROI={roi['roi_area_pct_valid_skin']:5.2f}%({conf:14s}) | "
                f"E:{m1['entropy_E']:.3f}->{m3['entropy_E']:.3f}->{m4['entropy_E']:.3f} | "
                f"G_tb:{m1['G_textbook']:.5f}->{m3['G_textbook']:.5f}->{m4['G_textbook']:.5f} | "
                f"TM_cos={tm.get('max_cosine_corr', 0):.4f}({tm.get('accepted')})"
            )


if __name__ == "__main__":
    main()
