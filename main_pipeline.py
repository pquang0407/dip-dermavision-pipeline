"""DermaVision (Nhom02) — End-to-End Classical Image Processing Pipeline Orchestrator.

Currently active:
- Module 1: Quality Diagnosis (modules/m01_quality.py)
  -> Produces 01_gray.npy, 01_valid_mask.png, qa_baseline.json
  -> G_textbook (primary, Dinh Phu Hung 2020 pp. 32-34) + G_sobel (reference)
- Module 2: Photometric Enhancement & ROI Extraction (modules/m02_point_piecewise.py)
  -> Produces 02_photo.npy, 02_roi_mask.png, m02_metrics.json (with A/B/C/D ROI ablation)

Supports Live Tuning CLI flags (--gamma, --slice-low, --slice-high, --roi-method) for oral defense.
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
    roi_method: str = "D",
) -> dict:
    r1 = run_module1(img_path, out_dir)
    r2 = run_module2(
        out_dir,
        out_dir,
        gamma=gamma,
        slice_low=slice_low,
        slice_high=slice_high,
        roi_method=roi_method,
    )
    return {"m01": r1, "m02": r2}


def run_all_raw(
    raw_dir: Path,
    out_root: Path,
    gamma: float | None = None,
    slice_low: int | None = None,
    slice_high: int | None = None,
    roi_method: str = "D",
) -> list[dict]:
    imgs = sorted([p for p in raw_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not imgs:
        raise FileNotFoundError(f"No images found in {raw_dir}")

    summary = []
    for idx, img_path in enumerate(imgs):
        sub_out = out_root / img_path.stem
        res = run_pipeline_single(
            img_path, sub_out, gamma=gamma, slice_low=slice_low, slice_high=slice_high, roi_method=roi_method
        )
        summary.append(res)
        if idx == 0:
            run_pipeline_single(
                img_path, out_root, gamma=gamma, slice_low=slice_low, slice_high=slice_high, roi_method=roi_method
            )

    with open(out_root / "pipeline_summary_m01_m02.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DermaVision Pipeline Runner (Nhom02)")
    parser.add_argument("--input", type=str, default=None, help="Path to a single input image (default: run all data/raw/)")
    parser.add_argument("--output", type=str, default=str(ROOT / "outputs"), help="Output directory")
    parser.add_argument("--gamma", type=float, default=None, help="Override gamma for Module 2 Live Tuning")
    parser.add_argument("--slice-low", type=int, default=None, help="Override slicing lower bound A (forces ROI method B)")
    parser.add_argument("--slice-high", type=int, default=None, help="Override slicing upper bound B (forces ROI method B)")
    parser.add_argument("--roi-method", type=str, default="D", choices=["A", "B", "C", "D"], help="ROI extraction strategy (default: D)")
    args = parser.parse_args()

    m1_checks = verify_whitebox_small_matrices()
    m2_checks = verify_m02_whitebox_small_matrices()
    if not all(c["passed"] for c in m1_checks):
        raise RuntimeError(f"Module 1 White-box verification failed: {m1_checks}")
    if not all(c["passed"] for c in m2_checks):
        raise RuntimeError(f"Module 2 White-box verification failed: {m2_checks}")
    print(f"[OK] White-box textbook verification passed (M1: {len(m1_checks)}/{len(m1_checks)}, M2: {len(m2_checks)}/{len(m2_checks)}).")

    effective_method = "B" if (args.slice_low is not None or args.slice_high is not None) else args.roi_method
    out_root = Path(args.output)
    if args.input:
        res = run_pipeline_single(
            Path(args.input), out_root,
            gamma=args.gamma, slice_low=args.slice_low, slice_high=args.slice_high, roi_method=args.roi_method,
        )
        m1 = res["m01"]["metrics"]
        m1_full = res["m01"]["metrics_full_image"]
        vig = res["m01"]["vignette_info"]
        m2 = res["m02"]["metrics_after_m2"]
        roi = res["m02"]["roi_stats"]
        p2 = res["m02"]["params"]
        conf = res["m02"]["diagnostics_m2"]["scoring_info_D"].get("roi_confidence", "-")
        print(f"[M1->M2] {res['m01']['input_file']} | method={p2['roi_method_selected']} | gamma={p2['gamma']} | A,B={p2['slice_bounds_AB']} | otsu={p2['otsu_threshold']} | vig={vig['vignette_border_pct']}%")
        print(f"  M1 Full : mu={m1_full['mu']:.2f}, var={m1_full['sigma2']:.1f}, E={m1_full['entropy_E']:.3f}, G_tb={m1_full['G_textbook']:.5f}, G_sobel={m1_full['G_sobel']:.2f}")
        print(f"  M1 Valid: mu={m1['mu']:.2f}, var={m1['sigma2']:.1f}, E={m1['entropy_E']:.3f}, G_tb={m1['G_textbook']:.5f}, G_sobel={m1['G_sobel']:.2f} | tags={res['m01']['diagnosis']['status_tags']}")
        print(f"  M2 Valid: mu={m2['mu']:.2f}, var={m2['sigma2']:.1f}, E={m2['entropy_E']:.3f}, G_tb={m2['G_textbook']:.5f} | ROI={roi['roi_area_pct_valid_skin']:.2f}% (CC={roi['num_connected_components']}, conf={conf})")
    else:
        summary = run_all_raw(
            ROOT / "data" / "raw", out_root,
            gamma=args.gamma, slice_low=args.slice_low, slice_high=args.slice_high, roi_method=args.roi_method,
        )
        print(f"\n[M1 -> M2] Processed {len(summary)} raw dermoscopy images (ROI method={effective_method}):")
        for item in summary:
            f_name = item["m01"]["input_file"]
            m1 = item["m01"]["metrics"]
            m2 = item["m02"]["metrics_after_m2"]
            p2 = item["m02"]["params"]
            roi = item["m02"]["roi_stats"]
            abl = item["m02"]["roi_ablation_abcd"]
            tags = ",".join(item["m01"]["diagnosis"]["status_tags"])
            conf = item["m02"]["diagnostics_m2"]["scoring_info_D"].get("roi_confidence", "-")
            print(
                f"  - {f_name:22s} | tags=[{tags}] | g={p2['gamma']:.2f} | "
                f"mu_v:{m1['mu']:5.1f}->{m2['mu']:5.1f} | G_tb:{m1['G_textbook']:.5f}->{m2['G_textbook']:.5f} | "
                f"ROI(A->{p2['roi_method_selected']}): A={abl['A_legacy_percentile']['roi_area_pct_valid_skin']:5.1f}%(CC={abl['A_legacy_percentile']['num_connected_components']:3d}) -> "
                f"{p2['roi_method_selected']}={roi['roi_area_pct_valid_skin']:5.1f}%(CC={roi['num_connected_components']}, {conf})"
            )


if __name__ == "__main__":
    main()
