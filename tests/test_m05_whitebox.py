"""Unit tests verifying Module 5 White-box 2D DFT, 6-step Frequency Filters & Gibbs Ringing."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m05_frequency import verify_m05_whitebox_small_matrices


def test_m05_whitebox_all():
    checks = verify_m05_whitebox_small_matrices()
    assert len(checks) == 4
    for c in checks:
        assert c["passed"], f"Failed Module 5 white-box check: {c}"


if __name__ == "__main__":
    test_m05_whitebox_all()
    print("[PASS] All Module 5 White-box unit tests passed (4/4).")
