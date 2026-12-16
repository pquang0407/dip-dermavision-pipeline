"""DermaVision (Nhom02) — End-to-End Classical Image Processing Pipeline Orchestrator.

Currently active:
- Module 1: Quality Diagnosis (modules/m01_quality.py)
  -> Produces 01_gray.npy and qa_baseline.json
- Module 2: Photometric Enhancement & ROI Slicing (modules/m02_point_piecewise.py)
  -> Produces 02_photo.npy, 02_roi_mask.png, m02_metrics.json

Supports Live Tuning CLI flags (--gamma, --slice-low, --slice-high) for oral defense.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modules.m01_quality import run_module1, verify_whitebox_small_matrices
from modules.m02_point_piecewise import (
    run_module2,
    verify_m02_whitebox_small_matrices,
)


ROOT = Path(__file__).resolve().parent


def run_pipeline_single(
    img_path: Path,
    out_dir: Path,
    gamma: float | None = None,
    slice_low: int | None = None,
    slice_high: int | None = None,
) -> dict:
    r1 = run_module1(img_path, out_dir)
    r2 = run_module2(
        out_dir,
        out_dir,
        gamma=gamma,
        slice_low=slice_low,
        slice_high=slice_high,
    )
    return {"m01": r1, "m02": r2}


def run_all_raw(
    raw_dir: Path,
    out_root: Path,
    gamma: float | None = None,
    slice_low: int | None = None,
    slice_high: int | None = None,
) -> list[dict]:
    imgs = sorted([p for p in raw_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not imgs:
        raise FileNotFoundError(f"No images found in {raw_dir}")

    summary = []
    for idx, img_path in enumerate(imgs):
        sub_out = out_root / img_path.stem
        res = run_pipeline_single(
            img_path, sub_out, gamma=gamma, slice_low=slice_low, slice_high=slice_high
        )
        summary.append(res)
        # Mirror primary image artifacts at outputs/ root for syllabus quick-check
        if idx == 0:
            run_pipeline_single(
                img_path, out_root, gamma=gamma, slice_low=slice_low, slice_high=slice_high
            )

    with open(out_root / "pipeline_summary_m01_m02.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DermaVision Pipeline Runner (Nhom02)")
    parser.add_argument("--input", type=str, default=None, help="Path to a single input image (default: run all data/raw/)")
    parser.add_argument("--output", type=str, default=str(ROOT / "outputs"), help="Output directory")
    parser.add_argument("--gamma", type=float, default=None, help="Override gamma for Module 2 Live Tuning")
    parser.add_argument("--slice-low", type=int, default=None, help="Override slicing lower bound A")
    parser.add_argument("--slice-high", type=int, default=None, help="Override slicing upper bound B")
    args = parser.parse_args()

    # White-box verification for all active modules
    if not all(c["passed"] for c in verify_whitebox_small_matrices()):
        raise RuntimeError("Module 1 White-box verification failed!")
    if not all(c["passed"] for c in verify_m02_whitebox_small_matrices()):
        raise RuntimeError("Module 2 White-box verification failed!")
    print("[OK] White-box textbook verification passed (M1: 3/3, M2: 5/5).")

    out_root = Path(args.output)
    if args.input:
        res = run_pipeline_single(
            Path(args.input), out_root,
            gamma=args.gamma, slice_low=args.slice_low, slice_high=args.slice_high,
        )
        m1 = res["m01"]["metrics"]
        m2 = res["m02"]["metrics_after_m2"]
        roi = res["m02"]["roi_stats"]
        p2 = res["m02"]["params"]
        print(f"[M1->M2] {res['m01']['input_file']} | gamma={p2['gamma']} | A,B={p2['slice_bounds_AB']}")
        print(f"  Before: mu={m1['mu']:.2f}, var={m1['sigma2']:.1f}, E={m1['entropy_E']:.3f}, G={m1['sharpness_G']:.2f}")
        print(f"  After : mu={m2['mu']:.2f}, var={m2['sigma2']:.1f}, E={m2['entropy_E']:.3f}, G={m2['sharpness_G']:.2f} | ROI={roi['roi_area_pct_valid_skin']:.2f}% (valid skin)")
    else:
        summary = run_all_raw(
            ROOT / "data" / "raw", out_root,
            gamma=args.gamma, slice_low=args.slice_low, slice_high=args.slice_high,
        )
        print(f"\n[M1 -> M2] Processed {len(summary)} raw dermoscopy images:")
        for item in summary:
            f_name = item["m01"]["input_file"]
            m1 = item["m01"]["metrics"]
            m2 = item["m02"]["metrics_after_m2"]
            p2 = item["m02"]["params"]
            roi = item["m02"]["roi_stats"]
            print(
                f"  - {f_name:22s} | g={p2['gamma']:.2f} | "
                f"mu: {m1['mu']:5.1f}->{m2['mu']:5.1f} | "
                f"var: {m1['sigma2']:6.1f}->{m2['sigma2']:6.1f} | "
                f"G: {m1['sharpness_G']:4.1f}->{m2['sharpness_G']:5.1f} | "
                f"ROI={roi['roi_area_pct_valid_skin']:5.2f}%"
            )


if __name__ == "__main__":
    main()
