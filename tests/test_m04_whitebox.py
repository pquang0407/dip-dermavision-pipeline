"""Unit tests verifying Module 4 White-box Spatial Filters, Separable Gaussian, ZNCC & Unseen-Image Safety."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m04_spatial_filter import (
    verify_m04_whitebox_small_matrices,
    benchmark_gaussian_separable,
    cosine_template_matching_whitebox,
    zncc_template_matching_whitebox,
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


def test_zncc_rejects_flat_constant_image():
    rng = np.random.default_rng(42)
    tpl = rng.integers(50, 200, size=(32, 32), dtype=np.uint8)
    flat = np.full((64, 64), 128, dtype=np.uint8)
    res_zncc = zncc_template_matching_whitebox(flat, tpl, stride=4, min_corr_threshold=0.85)
    assert res_zncc["accepted"] is False
    assert res_zncc["max_corr"] == 0.0


def test_template_larger_than_image_no_crash():
    small_img = np.full((80, 80), 120, dtype=np.uint8)
    big_tpl = np.full((96, 96), 120, dtype=np.uint8)
    res = zncc_template_matching_whitebox(small_img, big_tpl, stride=4)
    assert res["status"] == "TEMPLATE_TOO_LARGE"
    assert res["accepted"] is False


if __name__ == "__main__":
    test_m04_whitebox_all()
    test_gaussian_separable_speedup_and_exactness()
    test_zncc_rejects_flat_constant_image()
    test_template_larger_than_image_no_crash()
    print("[PASS] All Module 4 White-box unit tests passed (4/4).")
