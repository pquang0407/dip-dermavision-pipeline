"""Module 7: Lossless Image Compression (White-box RLE, Huffman & LZW with Exact Bit-for-Bit Verification).

Syllabus deliverables:
- Input : 02_roi_mask.png, 06_edges.png, 06_sharpened.npy
- Core  : Pure Python / NumPy White-box lossless encoders & decoders (real serialized bytes incl. headers):
            1. RLE (Row-major & Column-major) -> ideal for sparse binary ROI mask & edge map
            2. Huffman Coding (min-heap tree + bit-packed payload + frequency table header) -> grayscale
            3. LZW Coding (adaptive 16-bit dictionary) -> grayscale
- Metric: Real Compression Ratio Cr = orig_bytes / comp_bytes, Redundancy Dr = 1 - 1/Cr,
          encode/decode time (ms), and exact np.array_equal(original, decoded) == True
- Output: 07_archive.bin, m07_metrics.json
"""

from __future__ import annotations

import heapq
import json
import struct
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. White-box RLE Codec (Row-Major 'C' & Column-Major 'F')
# ---------------------------------------------------------------------------

def rle_encode_whitebox(arr: np.ndarray, order: str = "C") -> bytes:
    """Encode 2D uint8 array using Run-Length Encoding with 5-byte header (H, W, order_flag)."""
    h, w = arr.shape
    flat = arr.ravel(order=order).astype(np.uint8)
    out = bytearray(struct.pack(">HHB", h, w, 0 if order == "C" else 1))
    if flat.size == 0:
        return bytes(out)

    # Vectorized run boundaries in pure NumPy
    change_idx = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [flat.size]))
    vals = flat[starts]
    lengths = ends - starts

    for v, length in zip(vals, lengths):
        rem = int(length)
        vi = int(v)
        while rem > 65535:
            out.extend(struct.pack(">BH", vi, 65535))
            rem -= 65535
        out.extend(struct.pack(">BH", vi, rem))
    return bytes(out)


def rle_decode_whitebox(data: bytes) -> np.ndarray:
    """Decode RLE bytes back to exact 2D uint8 array."""
    h, w, order_flag = struct.unpack(">HHB", data[:5])
    order = "C" if order_flag == 0 else "F"
    out = np.empty(h * w, dtype=np.uint8)
    pos = 0
    for offset in range(5, len(data), 3):
        val, length = struct.unpack(">BH", data[offset:offset + 3])
        out[pos:pos + length] = val
        pos += length
    return out.reshape((h, w), order=order)


# ---------------------------------------------------------------------------
# 2. White-box Huffman Codec (Min-Heap Tree + Bit-Packed Stream + Header)
# ---------------------------------------------------------------------------

def _build_huffman_codes(freq_map: dict[int, int]) -> dict[int, str]:
    if len(freq_map) == 1:
        sym = next(iter(freq_map))
        return {sym: "0"}
    heap: list[Any] = []
    uid = 0
    for sym, f in sorted(freq_map.items()):
        heapq.heappush(heap, (f, uid, sym))
        uid += 1
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, (n1, n2)))
        uid += 1
    codes: dict[int, str] = {}
    def walk(node: Any, prefix: str) -> None:
        if isinstance(node, int):
            codes[node] = prefix
        else:
            walk(node[0], prefix + "0")
            walk(node[1], prefix + "1")
    walk(heap[0][2], "")
    return codes


def huffman_encode_whitebox(arr: np.ndarray) -> bytes:
    """Encode 2D uint8 image with pure-Python Huffman coding (includes self-contained header)."""
    h, w = arr.shape
    flat = arr.ravel().astype(np.uint8)
    hist = np.bincount(flat, minlength=256)
    freq_map = {int(s): int(c) for s, c in enumerate(hist) if c > 0}
    codes = _build_huffman_codes(freq_map)

    bit_str = "".join(codes[int(px)] for px in flat)
    pad_bits = (8 - (len(bit_str) % 8)) % 8
    bit_str_padded = bit_str + ("0" * pad_bits)
    payload = bytes(int(bit_str_padded[i:i + 8], 2) for i in range(0, len(bit_str_padded), 8))

    # Header: H(2B), W(2B), pad_bits(1B), num_syms(2B), followed by (sym:1B, freq:4B) entries
    header = bytearray(struct.pack(">HHBH", h, w, pad_bits, len(freq_map)))
    for sym, freq in sorted(freq_map.items()):
        header.extend(struct.pack(">BI", sym, freq))
    return bytes(header) + payload


def huffman_decode_whitebox(data: bytes) -> np.ndarray:
    """Decode self-contained Huffman bytes back to exact 2D uint8 image."""
    h, w, pad_bits, num_syms = struct.unpack(">HHBH", data[:7])
    offset = 7
    freq_map: dict[int, int] = {}
    for _ in range(num_syms):
        sym, freq = struct.unpack(">BI", data[offset:offset + 5])
        freq_map[sym] = freq
        offset += 5

    codes = _build_huffman_codes(freq_map)
    # Build fast decode trie
    root: dict[str, Any] = {}
    for sym, code in codes.items():
        node = root
        for ch in code:
            node = node.setdefault(ch, {})
        node["$"] = sym

    payload = data[offset:]
    bit_str = "".join(f"{b:08b}" for b in payload)
    if pad_bits > 0:
        bit_str = bit_str[:-pad_bits]

    out = np.empty(h * w, dtype=np.uint8)
    idx = 0
    node = root
    for ch in bit_str:
        node = node[ch]
        if "$" in node:
            out[idx] = node["$"]
            idx += 1
            node = root
            if idx == h * w:
                break
    return out.reshape((h, w))


# ---------------------------------------------------------------------------
# 3. White-box LZW Codec (Adaptive 16-bit Dictionary)
# ---------------------------------------------------------------------------

def lzw_encode_whitebox(arr: np.ndarray, max_dict_size: int = 65535) -> bytes:
    """Pure Python LZW lossless encoder with 8-byte header (H, W, num_codes) + uint16 codes."""
    h, w = arr.shape
    raw = arr.astype(np.uint8).tobytes()
    dictionary: dict[bytes, int] = {bytes([i]): i for i in range(256)}
    next_code = 256
    codes: list[int] = []

    buf = b""
    for b in raw:
        nb = buf + bytes([b])
        if nb in dictionary:
            buf = nb
        else:
            codes.append(dictionary[buf])
            if next_code < max_dict_size:
                dictionary[nb] = next_code
                next_code += 1
            else:
                dictionary = {bytes([i]): i for i in range(256)}
                next_code = 256
            buf = bytes([b])
    if buf:
        codes.append(dictionary[buf])

    header = struct.pack(">HHI", h, w, len(codes))
    body = np.array(codes, dtype=">u2").tobytes()
    return header + body


def lzw_decode_whitebox(data: bytes, max_dict_size: int = 65535) -> np.ndarray:
    """Pure Python LZW lossless decoder back to exact 2D uint8 image."""
    h, w, n_codes = struct.unpack(">HHI", data[:8])
    codes = np.frombuffer(data[8:8 + 2 * n_codes], dtype=">u2")
    if codes.size == 0:
        return np.zeros((h, w), dtype=np.uint8)

    dictionary: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_code = 256
    out = bytearray()

    prev = dictionary[int(codes[0])]
    out.extend(prev)
    for code_u in codes[1:]:
        c = int(code_u)
        if c in dictionary:
            entry = dictionary[c]
        elif c == next_code:
            entry = prev + prev[:1]
        else:
            raise ValueError(f"Corrupt LZW code: {c}")
        out.extend(entry)
        if next_code < max_dict_size:
            dictionary[next_code] = prev + entry[:1]
            next_code += 1
        else:
            dictionary = {i: bytes([i]) for i in range(256)}
            next_code = 256
        prev = entry

    return np.frombuffer(bytes(out), dtype=np.uint8).reshape((h, w))


# ---------------------------------------------------------------------------
# 4. Benchmark Helper & White-box Verification
# ---------------------------------------------------------------------------

def evaluate_codec(name: str, arr: np.ndarray, enc_fn, dec_fn) -> tuple[bytes, dict[str, Any]]:
    orig_bytes = int(arr.size)
    t0 = time.perf_counter()
    encoded = enc_fn(arr)
    enc_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    decoded = dec_fn(encoded)
    dec_ms = (time.perf_counter() - t1) * 1000.0

    exact = bool(np.array_equal(arr, decoded))
    comp_bytes = len(encoded)
    cr = orig_bytes / max(comp_bytes, 1)
    dr = 1.0 - (1.0 / cr)
    return encoded, {
        "codec": name,
        "orig_bytes": orig_bytes,
        "comp_bytes": comp_bytes,
        "Cr": round(cr, 3),
        "Dr_pct": round(dr * 100.0, 2),
        "encode_ms": round(enc_ms, 2),
        "decode_ms": round(dec_ms, 2),
        "lossless_exact": exact,
    }


def verify_m07_whitebox_small_matrices() -> list[dict[str, Any]]:
    """Verify exact lossless roundtrip for RLE (C/F), Huffman, and LZW on synthetic test matrices (4/4)."""
    checks = []

    # 1. RLE Row & Column on sparse binary 16x16
    b16 = np.zeros((16, 16), dtype=np.uint8)
    b16[4:12, 5:11] = 255
    _, r_c = evaluate_codec("RLE_row", b16, lambda a: rle_encode_whitebox(a, "C"), rle_decode_whitebox)
    _, r_f = evaluate_codec("RLE_col", b16, lambda a: rle_encode_whitebox(a, "F"), rle_decode_whitebox)
    checks.append({"case": "RLE Row & Col Lossless Roundtrip (Cr > 2x)", "passed": r_c["lossless_exact"] and r_f["lossless_exact"] and r_c["Cr"] > 2.0})

    # 2. Huffman on skewed 32x32 grayscale
    rng = np.random.default_rng(42)
    skew = rng.choice([50, 100, 120, 125, 200], size=(32, 32), p=[0.05, 0.15, 0.50, 0.25, 0.05]).astype(np.uint8)
    _, r_h = evaluate_codec("Huffman", skew, huffman_encode_whitebox, huffman_decode_whitebox)
    checks.append({"case": "Huffman Lossless Roundtrip (Cr > 2x on skewed)", "passed": r_h["lossless_exact"] and r_h["Cr"] > 2.0})

    # 3. LZW on repeating patterned 32x32 grayscale
    pat = np.tile(np.array([10, 20, 30, 40], dtype=np.uint8), (32, 8))
    _, r_l = evaluate_codec("LZW", pat, lzw_encode_whitebox, lzw_decode_whitebox)
    checks.append({"case": "LZW Lossless Roundtrip (Cr > 3x on pattern)", "passed": r_l["lossless_exact"] and r_l["Cr"] > 3.0})

    # 4. Edge case: single-value constant 16x16 image on all 3 codecs
    const = np.full((16, 16), 77, dtype=np.uint8)
    ok_const = (
        np.array_equal(const, rle_decode_whitebox(rle_encode_whitebox(const)))
        and np.array_equal(const, huffman_decode_whitebox(huffman_encode_whitebox(const)))
        and np.array_equal(const, lzw_decode_whitebox(lzw_encode_whitebox(const)))
    )
    checks.append({"case": "Constant Image Edge Case (RLE + Huffman + LZW)", "passed": bool(ok_const)})

    return checks


# ---------------------------------------------------------------------------
# 5. Module Entrypoint (Cumulative from M6 -> Outputs M7)
# ---------------------------------------------------------------------------

def run_module7(
    m6_dir: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Module 7 lossless compression & exact roundtrip verification on:
      - 02_roi_mask.png  : RLE (row-major & col-major)
      - 06_edges.png     : RLE (row-major & col-major)
      - 06_sharpened.npy : Huffman & LZW
    Exports:
      - 07_archive.bin (smallest verified lossless archive of 06_sharpened.npy)
      - m07_metrics.json
    """
    in_dir = Path(m6_dir)
    out_dir = in_dir if output_dir is None else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    roi_mask = cv2.imread(str(in_dir / "02_roi_mask.png"), cv2.IMREAD_GRAYSCALE)
    edge_map = cv2.imread(str(in_dir / "06_edges.png"), cv2.IMREAD_GRAYSCALE)
    sharpened = np.load(in_dir / "06_sharpened.npy")

    results = {}
    _, results["roi_mask_rle_row"] = evaluate_codec("RLE_Row", roi_mask, lambda a: rle_encode_whitebox(a, "C"), rle_decode_whitebox)
    _, results["roi_mask_rle_col"] = evaluate_codec("RLE_Col", roi_mask, lambda a: rle_encode_whitebox(a, "F"), rle_decode_whitebox)
    _, results["edge_map_rle_row"] = evaluate_codec("RLE_Row", edge_map, lambda a: rle_encode_whitebox(a, "C"), rle_decode_whitebox)
    _, results["edge_map_rle_col"] = evaluate_codec("RLE_Col", edge_map, lambda a: rle_encode_whitebox(a, "F"), rle_decode_whitebox)

    huff_bytes, results["sharpened_huffman"] = evaluate_codec("Huffman", sharpened, huffman_encode_whitebox, huffman_decode_whitebox)
    lzw_bytes, results["sharpened_lzw"] = evaluate_codec("LZW", sharpened, lzw_encode_whitebox, lzw_decode_whitebox)

    all_exact = all(v["lossless_exact"] for v in results.values())
    if not all_exact:
        raise RuntimeError(f"Lossless verification FAILED in Module 7: {results}")

    best_gray_codec = "Huffman" if len(huff_bytes) <= len(lzw_bytes) else "LZW"
    best_bytes = huff_bytes if best_gray_codec == "Huffman" else lzw_bytes
    archive_path = out_dir / "07_archive.bin"
    archive_path.write_bytes(best_bytes)

    payload = {
        "module": "M07_Lossless_Compression",
        "best_grayscale_codec": best_gray_codec,
        "all_lossless_verified": all_exact,
        "compression_results": results,
        "artifacts": {"archive_bin": archive_path.name},
    }
    with open(out_dir / "m07_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload
