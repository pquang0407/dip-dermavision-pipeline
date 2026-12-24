"""Unit tests verifying Module 5 White-box 2D DFT, Reflect vs Zero Padding & Gibbs Ringing."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m05_frequency import verify_m05_whitebox_small_matrices, frequency_filter_6step_whitebox
from modules.m06_edge_sharpen import canny_edge_whitebox


def test_m05_whitebox_all():
    checks = verify_m05_whitebox_small_matrices()
    assert len(checks) == 4
    for c in checks:
        assert c["passed"], f"Failed Module 5 white-box check: {c}"


def test_reflect_padding_eliminates_false_border_edges_on_flat_image():
    flat = np.full((128, 128), 128, dtype=np.uint8)
    out_ref = frequency_filter_6step_whitebox(flat, "gaussian_lp", d0=25.0, pad_mode="reflect")
    out_zero = frequency_filter_6step_whitebox(flat, "gaussian_lp", d0=25.0, pad_mode="zero")
    edges_ref = int(np.sum(canny_edge_whitebox(out_ref) > 0))
    edges_zero = int(np.sum(canny_edge_whitebox(out_zero) > 0))
    assert edges_ref == 0, f"Reflect padding must yield 0 false edges on flat image, got {edges_ref}"
    assert edges_zero > 100, "Zero padding should demonstrate false border edges on flat image"


if __name__ == "__main__":
    test_m05_whitebox_all()
    test_reflect_padding_eliminates_false_border_edges_on_flat_image()
    print("[PASS] All Module 5 White-box unit tests passed (2/2).")
