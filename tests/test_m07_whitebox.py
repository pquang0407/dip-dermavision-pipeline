"""Unit tests verifying Module 7 White-box Lossless Compression (RLE, Huffman, LZW & Disk Archive Roundtrip)."""

from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m07_compression import (
    verify_m07_whitebox_small_matrices,
    rle_encode_whitebox,
    huffman_encode_whitebox,
    pack_dermavision_archive,
    unpack_dermavision_archive,
)


def test_m07_whitebox_all():
    checks = verify_m07_whitebox_small_matrices()
    assert len(checks) == 4
    for c in checks:
        assert c["passed"], f"Failed Module 7 white-box check: {c}"


def test_multi_block_archive_disk_roundtrip():
    rng = np.random.default_rng(99)
    roi = np.zeros((32, 32), dtype=np.uint8); roi[8:24, 8:24] = 255
    edges = np.zeros((32, 32), dtype=np.uint8); edges[8, 8:24] = 255; edges[23, 8:24] = 255
    sharp = rng.integers(30, 220, size=(32, 32), dtype=np.uint8)

    blob = pack_dermavision_archive(
        rle_encode_whitebox(roi, "C"),
        rle_encode_whitebox(edges, "C"),
        huffman_encode_whitebox(sharp),
        "Huffman",
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_archive.bin"
        p.write_bytes(blob)
        out = unpack_dermavision_archive(p)
        assert np.array_equal(roi, out["roi_mask"])
        assert np.array_equal(edges, out["edge_map"])
        assert np.array_equal(sharp, out["sharpened"])


if __name__ == "__main__":
    test_m07_whitebox_all()
    test_multi_block_archive_disk_roundtrip()
    print("[PASS] All Module 7 White-box unit tests passed (2/2).")
