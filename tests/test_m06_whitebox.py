"""Unit tests verifying Module 6 White-box Sharpening, 6 Edge Detectors, 4-Dir Canny NMS & Circle/Flat."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m06_edge_sharpen import verify_m06_whitebox_small_matrices, canny_edge_whitebox


def test_m06_whitebox_all():
    checks = verify_m06_whitebox_small_matrices()
    assert len(checks) == 4
    for c in checks:
        assert c["passed"], f"Failed Module 6 white-box check: {c}"


def test_canny_circle_and_flat_image():
    # Flat image -> 0 edges
    flat = np.full((64, 64), 128, dtype=np.uint8)
    assert int(np.sum(canny_edge_whitebox(flat) > 0)) == 0

    # Synthetic circle -> closed thin ring of edges around radius 20
    yy, xx = np.indices((64, 64))
    circ = np.where((xx - 32) ** 2 + (yy - 32) ** 2 <= 20 ** 2, 200, 40).astype(np.uint8)
    e_circ = canny_edge_whitebox(circ)
    n_edge = int(np.sum(e_circ > 0))
    # Circumference 2*pi*20 ~ 125 px; thin edge should be ~100..260 px (not thick blob > 500)
    assert 90 <= n_edge <= 280, f"Expected thin circle edge (~125 px), got {n_edge}"


if __name__ == "__main__":
    test_m06_whitebox_all()
    test_canny_circle_and_flat_image()
    print("[PASS] All Module 6 White-box unit tests passed (2/2).")
