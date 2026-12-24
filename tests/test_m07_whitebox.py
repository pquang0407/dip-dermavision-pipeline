"""Unit tests verifying Module 7 White-box Lossless Compression (RLE, Huffman, LZW exact roundtrip)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m07_compression import verify_m07_whitebox_small_matrices


def test_m07_whitebox_all():
    checks = verify_m07_whitebox_small_matrices()
    assert len(checks) == 4
    for c in checks:
        assert c["passed"], f"Failed Module 7 white-box check: {c}"


if __name__ == "__main__":
    test_m07_whitebox_all()
    print("[PASS] All Module 7 White-box unit tests passed (4/4).")
