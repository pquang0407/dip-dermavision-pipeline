"""Unit tests verifying Module 3 White-box NumPy Histogram Equalization, Matching, Masked HE & Local Enhancement."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m03_histogram import (
    verify_m03_whitebox_small_matrices,
    compute_cdf_whitebox,
    global_hist_equalize_whitebox,
    histogram_matching_whitebox,
)


def test_m03_whitebox_all():
    checks = verify_m03_whitebox_small_matrices()
    assert len(checks) == 5
    for c in checks:
        assert c["passed"], f"Failed Module 3 white-box check: {c}"


def test_cdf_monotonic_and_ends_at_one():
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    hist, pdf, cdf = compute_cdf_whitebox(img)
    assert int(np.sum(hist)) == 64 * 64
    assert abs(float(np.sum(pdf)) - 1.0) < 1e-9
    assert np.all(np.diff(cdf) >= -1e-12)
    assert abs(float(cdf[-1]) - 1.0) < 1e-9


def test_histogram_matching_identity_on_same_image():
    rng = np.random.default_rng(7)
    img = rng.integers(30, 220, size=(64, 64), dtype=np.uint8)
    out_nc, _ = histogram_matching_whitebox(img, img, rule="nearest_cdf")
    assert np.array_equal(out_nc, img), "Nearest-CDF matching to itself must be exact identity"
    out_tb, _ = histogram_matching_whitebox(img, img, rule="textbook")
    assert int(np.max(np.abs(out_tb.astype(int) - img.astype(int)))) <= 2, "Textbook matching to itself must be within <=2 levels"


if __name__ == "__main__":
    test_m03_whitebox_all()
    test_cdf_monotonic_and_ends_at_one()
    test_histogram_matching_identity_on_same_image()
    print("[PASS] All Module 3 White-box unit tests passed (3/3).")
