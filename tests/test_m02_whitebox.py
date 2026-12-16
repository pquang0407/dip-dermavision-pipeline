"""Unit tests verifying Module 2 White-box NumPy LUT transforms and speedup."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m02_point_piecewise import (
    verify_m02_whitebox_small_matrices,
    benchmark_lut_speedup,
)


def test_m02_whitebox_all():
    checks = verify_m02_whitebox_small_matrices()
    assert len(checks) == 5
    for c in checks:
        assert c["passed"], f"Failed Module 2 white-box check: {c}"


def test_lut_speedup_and_exactness():
    bench = benchmark_lut_speedup(shape=(512, 512), gamma=0.6, repeats=15)
    assert bench["exact_bit_match"], "LUT output must match direct float64 bit-for-bit"
    assert bench["speedup_x"] > 2.0, f"Expected LUT speedup > 2x, got {bench['speedup_x']}x"
    print(f"[BENCH] 512x512 Gamma: Direct={bench['direct_ms']} ms | LUT={bench['lut_ms']} ms | Speedup={bench['speedup_x']}x")


if __name__ == "__main__":
    test_m02_whitebox_all()
    test_lut_speedup_and_exactness()
    print("[PASS] All Module 2 White-box unit tests passed (5/5 transforms + LUT benchmark).")
