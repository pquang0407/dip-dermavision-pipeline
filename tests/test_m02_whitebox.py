"""Unit tests verifying Module 2 White-box NumPy LUT transforms, Otsu, Morphology & LUT speedup."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m02_point_piecewise import (
    verify_m02_whitebox_small_matrices,
    benchmark_lut_speedup,
    binary_open_whitebox,
    fill_holes_whitebox,
    connected_components_whitebox,
)


def test_m02_whitebox_all():
    checks = verify_m02_whitebox_small_matrices()
    assert len(checks) == 6
    for c in checks:
        assert c["passed"], f"Failed Module 2 white-box check: {c}"


def test_lut_speedup_and_exactness():
    bench = benchmark_lut_speedup(shape=(512, 512), gamma=0.6, repeats=15)
    assert bench["exact_bit_match"], "LUT output must match direct float64 bit-for-bit"
    assert bench["speedup_x"] > 2.0, f"Expected LUT speedup > 2x, got {bench['speedup_x']}x"


def test_morphology_and_connected_components():
    # 15x15 mask: one 7x7 square with a 1-px hole inside + one 1-px isolated noise speck
    mask = np.zeros((15, 15), dtype=np.uint8)
    mask[4:11, 4:11] = 255
    mask[7, 7] = 0     # internal hole
    mask[1, 1] = 255   # isolated noise pixel

    opened = binary_open_whitebox(mask, ksize=3)
    assert opened[1, 1] == 0, "Opening 3x3 must remove isolated 1-px speck"

    filled = fill_holes_whitebox(opened)
    assert filled[7, 7] == 255, "Hole filling must close internal hole"

    _, stats = connected_components_whitebox(filled)
    assert len(stats) == 1, f"Expected 1 clean connected component, got {len(stats)}"


if __name__ == "__main__":
    test_m02_whitebox_all()
    test_lut_speedup_and_exactness()
    test_morphology_and_connected_components()
    print("[PASS] All Module 2 White-box unit tests passed (3/3).")
