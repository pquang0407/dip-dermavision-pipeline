"""Unit tests verifying Module 4 White-box Spatial Filters, Separable Gaussian Speedup, PSNR/SSIM & Cosine Matching."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m04_spatial_filter import (
    verify_m04_whitebox_small_matrices,
    benchmark_gaussian_separable,
)


def test_m04_whitebox_all():
    checks = verify_m04_whitebox_small_matrices()
    assert len(checks) == 5
    for c in checks:
        assert c["passed"], f"Failed Module 4 white-box check: {c}"


def test_gaussian_separable_speedup_and_exactness():
    rows = benchmark_gaussian_separable(shape=(224, 224), ksizes=(5, 15), repeats=3)
    for r in rows:
        assert r["max_abs_err"] == 0, f"Separable mismatch: {r}"
    r15 = [r for r in rows if r["ksize"] == "15x15"][0]
    assert r15["measured_speedup_x"] > 2.5, f"Expected >2.5x speedup at 15x15, got {r15['measured_speedup_x']}x"


if __name__ == "__main__":
    test_m04_whitebox_all()
    test_gaussian_separable_speedup_and_exactness()
    print("[PASS] All Module 4 White-box unit tests passed (2/2).")
