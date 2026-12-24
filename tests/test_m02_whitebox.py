"""Unit tests verifying Module 2 White-box NumPy LUT transforms, Otsu, Gaussian 5x5,
Morphology (Erosion/Dilation/Opening/Closing/Hole Fill), Connected Components, and
Border-Aware Candidate Scoring.
"""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.m02_point_piecewise import (
    verify_m02_whitebox_small_matrices,
    benchmark_lut_speedup,
    gaussian_smooth_5x5_whitebox,
    binary_erode_whitebox,
    binary_dilate_whitebox,
    binary_open_whitebox,
    binary_close_whitebox,
    fill_holes_whitebox,
    connected_components_whitebox,
    select_best_lesion_component,
)


def test_m02_whitebox_all():
    checks = verify_m02_whitebox_small_matrices()
    assert len(checks) == 7
    for c in checks:
        assert c["passed"], f"Failed Module 2 white-box check: {c}"


def test_lut_speedup_and_exactness():
    bench = benchmark_lut_speedup(shape=(512, 512), gamma=0.6, repeats=15)
    assert bench["exact_bit_match"], "LUT output must match direct float64 bit-for-bit"
    assert bench["speedup_x"] > 2.0, f"Expected LUT speedup > 2x, got {bench['speedup_x']}x"


def test_gaussian_5x5_preserves_constant_and_reduces_noise():
    const_img = np.full((32, 32), 120, dtype=np.uint8)
    assert np.array_equal(gaussian_smooth_5x5_whitebox(const_img), const_img)

    rng = np.random.default_rng(7)
    noisy = np.clip(120 + rng.normal(0, 20, size=(64, 64)), 0, 255).astype(np.uint8)
    smoothed = gaussian_smooth_5x5_whitebox(noisy)
    assert float(np.var(smoothed)) < float(np.var(noisy)) * 0.5


def test_morphology_and_connected_components():
    mask = np.zeros((17, 17), dtype=np.uint8)
    mask[5:12, 5:12] = 255
    mask[8, 8] = 0     # internal hole
    mask[1, 1] = 255   # isolated 1-px noise speck

    er = binary_erode_whitebox(mask, ksize=3)
    assert er[1, 1] == 0 and er[5, 5] == 0
    di = binary_dilate_whitebox(er, ksize=3)
    assert di[1, 1] == 0

    opened = binary_open_whitebox(mask, ksize=3)
    assert opened[1, 1] == 0, "Opening 3x3 must remove isolated speck"

    closed = binary_close_whitebox(opened, ksize=3)
    assert closed[8, 8] == 255, "Closing 3x3 must bridge 1-px internal gap"

    filled = fill_holes_whitebox(opened)
    assert filled[8, 8] == 255, "Hole filling must close internal hole"

    _, stats = connected_components_whitebox(filled)
    assert len(stats) == 1, f"Expected 1 clean connected component, got {len(stats)}"


def test_border_aware_candidate_scoring_rejects_border_artifact():
    # Synthetic 100x100: bright skin (200), dark border strip pushed 2px inward (simulating Closing 5x5),
    # and a clean dark interior lesion (60) at center [40:60, 40:60]
    photo = np.full((100, 100), 200, dtype=np.uint8)
    valid_mask = np.full((100, 100), 255, dtype=np.uint8)

    mask = np.zeros((100, 100), dtype=np.uint8)
    # Border-hugging artifact starting at col 2 (after 2px Closing shrinkage!)
    mask[10:90, 2:14] = 255
    photo[10:90, 2:14] = 55
    # Clean interior lesion
    mask[40:60, 40:60] = 255
    photo[40:60, 40:60] = 60

    selected, info = select_best_lesion_component(mask, photo, valid_mask, pre_morph_mask=mask)
    assert selected[50, 50] == 255, "Interior lesion must be selected over border-hugging strip"
    assert selected[50, 5] == 0, "Border-hugging strip must be rejected"
    assert info["roi_confidence"] == "HIGH"
    assert info["rim_touch_ratio"] == 0.0


if __name__ == "__main__":
    test_m02_whitebox_all()
    test_lut_speedup_and_exactness()
    test_gaussian_5x5_preserves_constant_and_reduces_noise()
    test_morphology_and_connected_components()
    test_border_aware_candidate_scoring_rejects_border_artifact()
    print("[PASS] All Module 2 White-box unit tests passed (5/5).")
