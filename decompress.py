"""Standalone lossless decompressor & bit-for-bit verifier for DermaVision 07_archive.bin."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np

from modules.m07_compression import unpack_dermavision_archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Decompress and verify DermaVision 07_archive.bin")
    parser.add_argument("--input", type=str, default="outputs/07_archive.bin", help="Path to 07_archive.bin")
    parser.add_argument("--verify-dir", type=str, default=None, help="Directory with original 06_sharpened.npy, 06_edges.png, 06_roi_refined.png")
    args = parser.parse_args()

    arch_path = Path(args.input)
    res = unpack_dermavision_archive(arch_path)
    print(f"[UNPACK] {arch_path} ({res['archive_bytes']:,} bytes) | gray_codec={res['gray_codec']}")
    print(f"  Decoded shapes: roi_mask={res['roi_mask'].shape}, edge_map={res['edge_map'].shape}, sharpened={res['sharpened'].shape}")

    vdir = Path(args.verify_dir) if args.verify_dir else arch_path.parent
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


if __name__ == "__main__":
    main()
