"""Unit tests verifying Module 6 White-box Sharpening, 6 Edge Detectors (incl. Canny) & Dice/IoU."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m06_edge_sharpen import verify_m06_whitebox_small_matrices


def test_m06_whitebox_all():
    checks = verify_m06_whitebox_small_matrices()
    assert len(checks) == 4
    for c in checks:
        assert c["passed"], f"Failed Module 6 white-box check: {c}"


if __name__ == "__main__":
    test_m06_whitebox_all()
    print("[PASS] All Module 6 White-box unit tests passed (4/4).")
