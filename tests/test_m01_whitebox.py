"""Unit tests verifying White-box NumPy Module 1 against exact textbook formulas
(Dinh Phu Hung, 2020, pp. 32-34), vignette valid-FOV detection, and OpenCV references.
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
    detect_valid_fov_mask_whitebox,
    verify_whitebox_small_matrices,
    diagnose_quality,
)


def test_whitebox_small_matrices():
    cases = verify_whitebox_small_matrices()
    assert len(cases) == 4
    for c in cases:
        assert c["passed"], f"Failed whitebox test: {c}"


def test_exact_textbook_3x3_matrix():
    m_tb = np.array([
        [255, 102,  51],
        [ 51, 153, 204],
        [153,   0, 153],
    ], dtype=np.uint8)
    r = compute_quality_metrics(m_tb)
    assert abs(r["mu_norm"] - 0.4889) < 1e-4
    assert abs(r["sigma2_norm"] - 0.0899) < 1e-4
    assert abs(r["entropy_E"] - 2.4194) < 1e-4
    assert abs(r["G_textbook"] - 0.4979) < 1e-4


def test_gray_conversion_matches_opencv():
    rng = np.random.default_rng(42)
    img_bgr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    g_wb = bgr_to_gray_whitebox(img_bgr)
    g_cv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    assert np.max(np.abs(g_wb.astype(int) - g_cv.astype(int))) <= 1


def test_border_connected_vignette_preserves_dark_center_lesion():
    # Synthetic 64x64: bright skin (180), black outer corners (0), dark central lesion (5)
    img = np.full((64, 64), 180, dtype=np.uint8)
    img[:10, :10] = 0
    img[:10, -10:] = 0
    img[-10:, :10] = 0
    img[-10:, -10:] = 0
    img[26:38, 26:38] = 5  # dark lesion NOT connected to border!

    valid_mask, info = detect_valid_fov_mask_whitebox(img, dark_thresh=20, erode_margin=2)
    assert info["has_vignette"] is True
    assert valid_mask[0, 0] == 0, "Black vignette corner must be excluded"
    assert valid_mask[32, 32] == 255, "Dark lesion in center must NOT be excluded as vignette"


def test_diagnose_quality_tags():
    dark_m = {"mu": 55.0, "sigma2": 300.0, "sigma": 17.32, "entropy_E": 4.2, "G_textbook": 0.008}
    diag = diagnose_quality(dark_m, vignette_info={"has_vignette": True, "vignette_border_pct": 25.0})
    assert "co_vien_den_ong_kinh" in diag["status_tags"]
    assert "qua_toi" in diag["status_tags"]
    assert "tuong_phan_kem" in diag["status_tags"]
    assert "bi_mo" in diag["status_tags"]
    assert "thong_tin_thap" in diag["status_tags"]

    ok_m = {"mu": 140.0, "sigma2": 1200.0, "sigma": 34.64, "entropy_E": 7.1, "G_textbook": 0.040}
    assert diagnose_quality(ok_m)["status_tags"] == ["dat_chuan"]


if __name__ == "__main__":
    test_whitebox_small_matrices()
    test_exact_textbook_3x3_matrix()
    test_gray_conversion_matches_opencv()
    test_border_connected_vignette_preserves_dark_center_lesion()
    test_diagnose_quality_tags()
    print("[PASS] All Module 1 White-box unit tests passed (5/5).")
