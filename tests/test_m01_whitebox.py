"""Unit tests verifying White-box NumPy Module 1 against analytical textbook formulas
and OpenCV references.
"""

from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m01_quality import (
    bgr_to_gray_whitebox,
    compute_quality_metrics,
    verify_whitebox_small_matrices,
    diagnose_quality,
)


def test_whitebox_small_matrices():
    cases = verify_whitebox_small_matrices()
    assert len(cases) == 3
    for c in cases:
        assert c["passed"], f"Failed whitebox test: {c}"


def test_gray_conversion_matches_opencv():
    rng = np.random.default_rng(42)
    img_bgr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    g_wb = bgr_to_gray_whitebox(img_bgr)
    g_cv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Allow <= 1 intensity level rounding difference between float64 and OpenCV integer LUT
    assert np.max(np.abs(g_wb.astype(int) - g_cv.astype(int))) <= 1


def test_diagnose_quality_tags():
    dark_m = {"mu": 55.0, "sigma2": 300.0, "sigma": 17.32, "entropy_E": 4.2, "sharpness_G": 10.0}
    diag = diagnose_quality(dark_m)
    assert "qua_toi" in diag["status_tags"]
    assert "tuong_phan_kem" in diag["status_tags"]
    assert "bi_mo" in diag["status_tags"]
    assert "thong_tin_thap" in diag["status_tags"]

    ok_m = {"mu": 140.0, "sigma2": 1200.0, "sigma": 34.64, "entropy_E": 7.1, "sharpness_G": 40.0}
    assert diagnose_quality(ok_m)["status_tags"] == ["dat_chuan"]


if __name__ == "__main__":
    test_whitebox_small_matrices()
    test_gray_conversion_matches_opencv()
    test_diagnose_quality_tags()
    print("[PASS] All Module 1 White-box unit tests passed (3/3).")
