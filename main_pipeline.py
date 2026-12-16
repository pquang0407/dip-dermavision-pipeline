"""DermaVision (Nhom02) — End-to-End Classical Image Processing Pipeline Orchestrator.

Currently active:
- Module 1: Quality Diagnosis (modules/m01_quality.py)
  -> Produces 01_gray.npy and qa_baseline.json for each input image.

Modules 2-7 will plug in cumulatively in subsequent weeks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modules.m01_quality import run_module1, verify_whitebox_small_matrices


ROOT = Path(__file__).resolve().parent


def run_all_raw(raw_dir: Path, out_root: Path) -> list[dict]:
    imgs = sorted([p for p in raw_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not imgs:
        raise FileNotFoundError(f"No images found in {raw_dir}")

    summary = []
    for idx, img_path in enumerate(imgs):
        sub_out = out_root / img_path.stem
        res = run_module1(img_path, sub_out)
        summary.append(res)
        # Also mirror the first image at outputs/ root for syllabus quick-check
        if idx == 0:
            run_module1(img_path, out_root)

    with open(out_root / "m01_summary_all.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DermaVision Pipeline Runner (Nhom02)")
    parser.add_argument("--input", type=str, default=None, help="Path to a single input image (default: run all data/raw/)")
    parser.add_argument("--output", type=str, default=str(ROOT / "outputs"), help="Output directory")
    args = parser.parse_args()

    # Always verify White-box textbook matrices first
    checks = verify_whitebox_small_matrices()
    if not all(c["passed"] for c in checks):
        raise RuntimeError(f"White-box verification failed: {checks}")
    print("[OK] White-box textbook matrix verification passed (3/3 cases).")

    out_root = Path(args.output)
    if args.input:
        res = run_module1(Path(args.input), out_root)
        print(f"[M01] {res['input_file']} -> {res['metrics']} | Tags: {res['diagnosis']['status_tags']}")
    else:
        summary = run_all_raw(ROOT / "data" / "raw", out_root)
        print(f"\n[M01] Processed {len(summary)} raw dermoscopy images:")
        for r in summary:
            m = r["metrics"]
            tags = ", ".join(r["diagnosis"]["status_tags"])
            print(f"  - {r['input_file']:22s} | mu={m['mu']:6.2f} | var={m['sigma2']:7.1f} | E={m['entropy_E']:.3f} | G={m['sharpness_G']:5.2f} | [{tags}]")


if __name__ == "__main__":
    main()
