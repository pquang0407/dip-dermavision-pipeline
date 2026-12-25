import numpy as np
import pytest
from modules.m07_compression import (rle_encode_whitebox, huffman_encode_whitebox,
    pack_dermavision_archive, unpack_dermavision_archive)


def test_reject_invalid_container(tmp_path):
    a = np.zeros((8,8), np.uint8)
    mask = rle_encode_whitebox(a, "C")
    raw = pack_dermavision_archive(mask, mask, huffman_encode_whitebox(a), "Huffman")
    p = tmp_path / "test.bin"
    for bad in [raw[:5], raw[:-1], raw+b"x", raw[:4]+bytes([3])+raw[5:],
                raw[:22]+bytes(3)+raw[25:], raw[:17]+bytes(4)+raw[21:]]:
        p.write_bytes(bad)
        with pytest.raises(ValueError):
            unpack_dermavision_archive(p)
    p.write_bytes(raw)
    with pytest.raises(ValueError):
        unpack_dermavision_archive(p,max_pixels=63)
    assert np.array_equal(unpack_dermavision_archive(p)["sharpened"],a)
