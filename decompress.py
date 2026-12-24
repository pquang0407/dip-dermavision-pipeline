"""Standalone lossless decompressor & bit-for-bit verifier for DermaVision 07_archive.bin.

Supports two modes:
1. Standalone restore (only 07_archive.bin needed):
     python decompress.py --input 07_archive.bin --output restored/
   Restores 06_sharpened.npy, 06_sharpened.png, 06_edges.png, and 06_roi_refined.png.
2. Bit-for-bit verification against original outputs:
     python decompress.py --input outputs/07_archive.bin --verify-dir outputs/
"""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np

from modules.m07_compression import unpack_dermavision_archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Decompress and optionally verify DermaVision 07_archive.bin")
    parser.add_argument("--input", type=str, default="outputs/07_archive.bin", help="Path to 07_archive.bin")
    parser.add_argument("--output", type=str, default=None, help="Directory to save restored images/npy (standalone mode)")
    parser.add_argument("--verify-dir", type=str, default=None, help="Directory containing original files for bit-for-bit verification")
    args = parser.parse_args()

    arch_path = Path(args.input)
    if not arch_path.exists():
        raise FileNotFoundError(f"Archive not found: {arch_path}")

    res = unpack_dermavision_archive(arch_path)
    print(f"[UNPACK] {arch_path} ({res['archive_bytes']:,} bytes) | gray_codec={res['gray_codec']}")
    print(f"  Decoded shapes: roi_mask={res['roi_mask'].shape}, edge_map={res['edge_map'].shape}, sharpened={res['sharpened'].shape}")

    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "06_sharpened.npy", res["sharpened"])
        cv2.imwrite(str(out_dir / "06_sharpened.png"), res["sharpened"])
        cv2.imwrite(str(out_dir / "06_edges.png"), res["edge_map"])
        cv2.imwrite(str(out_dir / "06_roi_refined.png"), res["roi_mask"])
        print(f"[RESTORED] Saved 06_sharpened.npy/.png, 06_edges.png, 06_roi_refined.png -> {out_dir}")

    # Verify if --verify-dir is specified, OR if --output is omitted and original files sit beside the archive
    vdir = Path(args.verify_dir) if args.verify_dir else (None if args.output else arch_path.parent)
    if vdir is not None and (vdir / "06_sharpened.npy").exists():
        orig_sharp = np.load(vdir / "06_sharpened.npy")
        orig_edges = cv2.imread(str(vdir / "06_edges.png"), cv2.IMREAD_GRAYSCALE)
        roi_file = vdir / "06_roi_refined.png" if (vdir / "06_roi_refined.png").exists() else vdir / "02_roi_mask.png"
        orig_roi = cv2.imread(str(roi_file), cv2.IMREAD_GRAYSCALE)

        ok_s = bool(np.array_equal(orig_sharp, res["sharpened"]))
        ok_e = bool(np.array_equal(orig_edges, res["edge_map"]))
        ok_r = bool(np.array_equal(orig_roi, res["roi_mask"]))
        print(f"  Exact match: sharpened={ok_s} | edge_map={ok_e} | roi_mask={ok_r}")
        if not (ok_s and ok_e and ok_r):
            raise SystemExit(1)
        print("[PASS] 100% bit-for-bit lossless archive verification succeeded!")
    elif args.verify_dir:
        raise FileNotFoundError(f"Original 06_sharpened.npy not found in verify-dir: {vdir}")


if __name__ == "__main__":
    main()
