"""Module 6: Laplacian Sharpening, 6 Classical Edge Detectors (incl. White-box Canny) & Lesion Boundary.

Syllabus deliverables (White-box Pure NumPy):
- Input : 05_freq_clean.npy, 01_valid_mask.png, 02_roi_mask.png
- Core  :
    1. Laplacian Sharpening (4-neighbor & 8-neighbor kernels)
    2. All 6 required Edge Detectors (100% pure NumPy):
       - Roberts (2x2 diagonal)
       - Sobel (3x3 X/Y)
       - Prewitt (3x3 X/Y)
       - Kirsch (8 directional compass 3x3 masks)
       - Laplace (|Laplacian| edge magnitude)
       - Canny (Gaussian smooth -> Sobel mag/angle -> 4-dir NMS -> Double Threshold + BFS Hysteresis)
    3. Lesion Boundary Overlay & Geometry (Area, Perimeter, Dice & IoU evaluator)
- Output: 06_sharpened.npy, 06_edges.png, 06_lesion_overlay.png, m06_metrics.json
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.m01_quality import compute_quality_metrics, conv2d_same_reflect_whitebox
from modules.m02_point_piecewise import binary_erode_whitebox, binary_dilate_whitebox, binary_close_whitebox, fill_holes_whitebox, connected_components_whitebox
from modules.m04_spatial_filter import gaussian_filter_separable_whitebox


# ---------------------------------------------------------------------------
# 1. Laplacian Sharpening (Pure NumPy)
# ---------------------------------------------------------------------------

def laplacian_sharpen_whitebox(
    gray: np.ndarray,
    alpha: float = 0.4,
    mode: str = "8-neighbor",
) -> np.ndarray:
    """Laplacian sharpening: g = clip(f - alpha * Laplacian(f), 0, 255)
    where center weight of Laplacian is negative (-4 or -8) so subtracting boosts edges.
    """
    if mode == "4-neighbor":
        k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    elif mode == "8-neighbor":
        k = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float64)
    else:
        raise ValueError("mode must be '4-neighbor' or '8-neighbor'")
    lap = conv2d_same_reflect_whitebox(gray, k)
    out = gray.astype(np.float64) - float(alpha) * lap
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. All 6 Classical Edge Detectors (Pure NumPy White-box)
# ---------------------------------------------------------------------------

def _norm_u8(mag: np.ndarray) -> np.ndarray:
    m_max = float(np.max(mag))
    if m_max <= 1e-12:
        return np.zeros(mag.shape, dtype=np.uint8)
    return np.clip(np.rint(mag / m_max * 255.0), 0, 255).astype(np.uint8)


def roberts_edge_whitebox(gray: np.ndarray) -> np.ndarray:
    """Roberts 2x2 diagonal cross-gradient operator."""
    f = gray.astype(np.float64)
    gx = np.zeros_like(f)
    gy = np.zeros_like(f)
    gx[:-1, :-1] = f[:-1, :-1] - f[1:, 1:]
    gy[:-1, :-1] = f[:-1, 1:] - f[1:, :-1]
    return _norm_u8(np.sqrt(gx * gx + gy * gy))


def sobel_edge_whitebox(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sobel 3x3 gradient magnitude and directional components (Gx, Gy)."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    gx = conv2d_same_reflect_whitebox(gray, kx)
    gy = conv2d_same_reflect_whitebox(gray, ky)
    mag = np.sqrt(gx * gx + gy * gy)
    return _norm_u8(mag), gx, gy


def prewitt_edge_whitebox(gray: np.ndarray) -> np.ndarray:
    """Prewitt 3x3 gradient magnitude."""
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
    gx = conv2d_same_reflect_whitebox(gray, kx)
    gy = conv2d_same_reflect_whitebox(gray, ky)
    return _norm_u8(np.sqrt(gx * gx + gy * gy))


def kirsch_edge_whitebox(gray: np.ndarray) -> np.ndarray:
    """Kirsch 8-direction compass edge operator (maximum magnitude across 8 rotations)."""
    base = np.array([
        [ 5,  5,  5],
        [-3,  0, -3],
        [-3, -3, -3],
    ], dtype=np.float64)
    # 8 clockwise boundary rotations of the 3x3 ring
    ring_coords = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    ring_vals = [base[y, x] for y, x in ring_coords]
    max_resp = np.zeros(gray.shape, dtype=np.float64)
    for shift in range(8):
        k = np.zeros((3, 3), dtype=np.float64)
        for idx, (y, x) in enumerate(ring_coords):
            k[y, x] = ring_vals[(idx - shift) % 8]
        resp = conv2d_same_reflect_whitebox(gray, k)
        max_resp = np.maximum(max_resp, resp)
    return _norm_u8(max_resp)


def laplace_edge_whitebox(gray: np.ndarray) -> np.ndarray:
    """Laplacian edge response (|nabla^2 f| after light Gaussian smoothing)."""
    sm = gaussian_filter_separable_whitebox(gray, ksize=3, sigma=0.8)
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    return _norm_u8(np.abs(conv2d_same_reflect_whitebox(sm, k)))


def canny_edge_whitebox(
    gray: np.ndarray,
    low_ratio: float = 0.12,
    high_ratio: float = 0.28,
    sigma: float = 1.2,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Pure NumPy White-box Canny Edge Detector:
      1. Separable Gaussian smoothing (5x5)
      2. Sobel gradient magnitude & angle
      3. Non-Maximum Suppression (4 quantized directions: 0, 45, 90, 135 deg)
      4. Double Thresholding + 8-connected BFS Hysteresis edge tracking
    """
    sm = gaussian_filter_separable_whitebox(gray, ksize=5, sigma=sigma)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    gx = conv2d_same_reflect_whitebox(sm, kx)
    gy = conv2d_same_reflect_whitebox(sm, ky)
    mag = np.sqrt(gx * gx + gy * gy)

    if valid_mask is not None:
        inner = binary_erode_whitebox(valid_mask, ksize=5) > 0
        mag = np.where(inner, mag, 0.0)

    angle = (np.degrees(np.arctan2(gy, gx)) % 180.0)
    h, w = mag.shape
    nms = np.zeros_like(mag)

    # Vectorized 4-direction NMS on interior pixels [1:-1, 1:-1]
    m_c = mag[1:-1, 1:-1]
    a_c = angle[1:-1, 1:-1]

    d0 = ((a_c < 22.5) | (a_c >= 157.5))
    d45 = ((a_c >= 22.5) & (a_c < 67.5))
    d90 = ((a_c >= 67.5) & (a_c < 112.5))
    d135 = ((a_c >= 112.5) & (a_c < 157.5))

    # Fixed NMS diagonal directions for image coordinates (+x right, +y down):
    #   45 deg  (gx>0, gy>0): Top-Left (y-1, x-1) vs Bottom-Right (y+1, x+1)
    #   135 deg (gx<0, gy>0): Top-Right (y-1, x+1) vs Bottom-Left (y+1, x-1)
    keep0 = d0 & (m_c >= mag[1:-1, :-2]) & (m_c >= mag[1:-1, 2:])
    keep45 = d45 & (m_c >= mag[:-2, :-2]) & (m_c >= mag[2:, 2:])
    keep90 = d90 & (m_c >= mag[:-2, 1:-1]) & (m_c >= mag[2:, 1:-1])
    keep135 = d135 & (m_c >= mag[:-2, 2:]) & (m_c >= mag[2:, :-2])

    nms[1:-1, 1:-1] = np.where(keep0 | keep45 | keep90 | keep135, m_c, 0.0)

    max_nms = float(np.max(nms))
    if max_nms <= 1e-12:
        return np.zeros((h, w), dtype=np.uint8)

    high_th = max_nms * float(high_ratio)
    low_th = max_nms * float(low_ratio)

    strong = nms >= high_th
    weak = (nms >= low_th) & (~strong)

    # BFS Hysteresis from strong pixels into 8-connected weak pixels
    edges = strong.copy()
    q: deque[tuple[int, int]] = deque(zip(*np.where(strong)))
    while q:
        cy, cx = q.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and weak[ny, nx] and not edges[ny, nx]:
                    edges[ny, nx] = True
                    q.append((ny, nx))

    return np.where(edges, np.uint8(255), np.uint8(0))


# ---------------------------------------------------------------------------
# 3. Segmentation Metrics (Dice & IoU) & Lesion Geometry
# ---------------------------------------------------------------------------

def compute_dice_iou_whitebox(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """Compute exact Dice and IoU (Jaccard) scores between two binary masks."""
    a = pred_mask > 0
    b = gt_mask > 0
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    denom_dice = int(np.sum(a)) + int(np.sum(b))
    dice = (2.0 * inter / denom_dice) if denom_dice > 0 else 1.0
    iou = (inter / union) if union > 0 else 1.0
    return {"dice": round(float(dice), 4), "iou": round(float(iou), 4)}


def extract_boundary_and_geometry(roi_mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract 1-px morphological boundary (mask - erode(mask, 3)) and compute area & perimeter."""
    refined = fill_holes_whitebox(binary_close_whitebox(roi_mask, ksize=5))
    eroded = binary_erode_whitebox(refined, ksize=3)
    boundary = np.where((refined > 0) & (eroded == 0), np.uint8(255), np.uint8(0))
    area_px = int(np.sum(refined > 0))
    perim_px = int(np.sum(boundary > 0))
    compactness = round(float((4.0 * np.pi * area_px) / max(perim_px * perim_px, 1)), 4) if area_px > 0 else 0.0
    return boundary, {
        "lesion_area_px": area_px,
        "lesion_perimeter_px": perim_px,
        "circularity_4piA_P2": compactness,
    }


# ---------------------------------------------------------------------------
# 4. White-box Verification
# ---------------------------------------------------------------------------

def verify_m06_whitebox_small_matrices() -> list[dict[str, Any]]:
    """Verify M6 Sharpening, Edge Detectors (incl. Canny), and Dice/IoU (4/4 checks)."""
    checks = []

    # 1. Laplacian sharpening preserves constant image exactly
    c = np.full((16, 16), 100, dtype=np.uint8)
    checks.append({"case": "Laplacian Sharpening Constant Preservation", "passed": bool(np.array_equal(laplacian_sharpen_whitebox(c), c))})

    # 2. All 6 edge detectors detect a sharp vertical step edge (left=40, right=200)
    step = np.hstack([np.full((32, 16), 40, dtype=np.uint8), np.full((32, 16), 200, dtype=np.uint8)])
    e_rob = roberts_edge_whitebox(step)
    e_sob, _, _ = sobel_edge_whitebox(step)
    e_pre = prewitt_edge_whitebox(step)
    e_kir = kirsch_edge_whitebox(step)
    e_lap = laplace_edge_whitebox(step)
    e_can = canny_edge_whitebox(step)
    ok_edges = all(int(np.max(e[:, 14:18])) > 200 and int(np.max(e[:, :10])) == 0 for e in (e_rob, e_sob, e_pre, e_kir, e_lap, e_can))
    checks.append({"case": "All 6 Edge Detectors Localize Vertical Step Edge", "passed": ok_edges})

    # 3. Canny produces clean thin edges on vertical, horizontal, 45-deg & 135-deg diagonal edges
    h_step = np.vstack([np.full((16, 32), 40, dtype=np.uint8), np.full((16, 32), 200, dtype=np.uint8)])
    yy, xx = np.indices((48, 48))
    d45_step = np.where(xx + yy >= 48, 200, 40).astype(np.uint8)
    d135_step = np.where(xx >= yy, 200, 40).astype(np.uint8)
    e_h = canny_edge_whitebox(h_step)
    e_d45 = canny_edge_whitebox(d45_step)
    e_d135 = canny_edge_whitebox(d135_step)
    avg_v = float(np.mean(np.sum(e_can[4:-4, :] > 0, axis=1)))
    avg_h = float(np.mean(np.sum(e_h[:, 4:-4] > 0, axis=0)))
    avg_45 = float(np.mean(np.sum(e_d45[6:-6, :] > 0, axis=1)))
    avg_135 = float(np.mean(np.sum(e_d135[6:-6, :] > 0, axis=1)))
    ok_thin = all(0.8 <= v <= 2.5 for v in (avg_v, avg_h, avg_45, avg_135))
    checks.append({
        "case": f"Canny 4-Dir NMS Thinness (V={avg_v:.2f}, H={avg_h:.2f}, 45={avg_45:.2f}, 135={avg_135:.2f} <= 2.5)",
        "passed": ok_thin,
    })

    # 4. Dice & IoU analytical verification (overlap 50% of two equal 10x10 squares -> Dice=0.5, IoU=1/3)
    m1 = np.zeros((20, 20), dtype=np.uint8); m1[5:15, 5:15] = 255
    m2 = np.zeros((20, 20), dtype=np.uint8); m2[5:15, 10:20] = 255
    di = compute_dice_iou_whitebox(m1, m2)
    ok_di = abs(di["dice"] - 0.5) < 1e-4 and abs(di["iou"] - 0.3333) < 1e-4
    checks.append({"case": "Dice (0.5000) & IoU (0.3333) Analytical Verification", "passed": ok_di})

    return checks


# ---------------------------------------------------------------------------
# 5. Module Entrypoint (Cumulative from M5 -> Outputs M6)
# ---------------------------------------------------------------------------

def refine_roi_with_canny_and_m4(
    roi_m2: np.ndarray,
    canny_edges: np.ndarray,
    valid_mask: np.ndarray,
    m4_tm: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Integrate M2 initial ROI, M4 ZNCC coordinates (only when accepted=True), and M6 Canny edges:
    1. Build search zone from dilated M2 ROI (+ M4 ZNCC box if accepted).
    2. Restrict Canny edges to search zone -> Morphological Closing (7x7) + Hole Filling -> largest component overlapping M2.
    3. Guardrail: keep M6 refined ROI only if plausible (0.5%-75% valid FOV and Dice vs M2 >= 0.35);
       otherwise transparently fall back to M2 initial ROI and log reason.
    """
    h, w = roi_m2.shape
    valid_b = valid_mask > 0
    valid_area = max(int(np.sum(valid_b)), 1)

    search_zone = binary_dilate_whitebox(roi_m2, ksize=15) > 0
    used_m4 = False
    if m4_tm and m4_tm.get("accepted") and m4_tm.get("best_x") is not None:
        zncc_info = m4_tm.get("zncc_improved", {})
        th, tw = zncc_info.get("template_hw", [96, 96])
        bx, by = int(m4_tm["best_x"]), int(m4_tm["best_y"])
        box_mask = np.zeros((h, w), dtype=bool)
        box_mask[by:min(h, by + th), bx:min(w, bx + tw)] = True
        search_zone = search_zone | box_mask
        used_m4 = True

    edges_in_zone = np.where((canny_edges > 0) & search_zone & valid_b, np.uint8(255), np.uint8(0))
    closed = fill_holes_whitebox(binary_close_whitebox(edges_in_zone, ksize=9))
    closed = np.where(valid_b, closed, np.uint8(0)).astype(np.uint8)

    # Pick largest component overlapping M2 ROI (or largest in zone)
    labels, stats = connected_components_whitebox(closed)
    cand_mask = np.zeros_like(roi_m2)
    if stats:
        roi_b = roi_m2 > 0
        overlapping = [st for st in stats if np.any((labels == st["id"]) & roi_b)]
        chosen = max(overlapping if overlapping else stats, key=lambda d: d["area"])
        cand_mask = np.where(labels == chosen["id"], np.uint8(255), np.uint8(0))

    cand_ratio = float(np.sum(cand_mask > 0) / valid_area)
    agreement = compute_dice_iou_whitebox(cand_mask, roi_m2)
    if 0.005 <= cand_ratio <= 0.75 and agreement["dice"] >= 0.35:
        return cand_mask, {
            "source_used": "M6_canny_refined",
            "used_m4_zncc_box": used_m4,
            "dice_m6_vs_m2": agreement["dice"],
            "iou_m6_vs_m2": agreement["iou"],
        }
    return roi_m2.copy(), {
        "source_used": "M2_initial_fallback",
        "used_m4_zncc_box": used_m4,
        "dice_m6_vs_m2": agreement["dice"],
        "iou_m6_vs_m2": agreement["iou"],
        "fallback_reason": f"canny_closed_area={cand_ratio:.3f}, dice_vs_m2={agreement['dice']:.3f}",
    }


def run_module6(
    m5_dir: str | Path,
    output_dir: str | Path | None = None,
    raw_img_path: str | Path | None = None,
    sharp_alpha: float = 0.4,
    canny_low: float = 0.12,
    canny_high: float = 0.28,
) -> dict[str, Any]:
    """Run Module 6 on Module 5 output (05_freq_clean.npy) integrating M2 ROI & M4 ZNCC:
      - 06_sharpened.npy
      - 06_edges.png (White-box Canny binary edge map with fixed 4-dir NMS)
      - 06_roi_initial.png (from M2)
      - 06_roi_refined.png (M6 Canny + M4 ZNCC refined ROI with safety fallback)
      - 06_lesion_overlay.png (RGB overlay of refined ROI boundary)
      - m06_metrics.json
    """
    in_dir = Path(m5_dir)
    out_dir = in_dir if output_dir is None else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_in = np.load(in_dir / "05_freq_clean.npy")
    vmask_path = in_dir / "01_valid_mask.png"
    valid_mask = cv2.imread(str(vmask_path), cv2.IMREAD_GRAYSCALE) if vmask_path.exists() else np.full_like(img_in, 255)
    roi_path = in_dir / "02_roi_mask.png"
    roi_initial = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE) if roi_path.exists() else np.zeros_like(img_in)

    m4_tm = None
    m4_json = in_dir / "m04_metrics.json"
    if m4_json.exists():
        with open(m4_json, "r", encoding="utf-8") as f:
            m4_tm = json.load(f).get("template_matching")

    sharpened = laplacian_sharpen_whitebox(img_in, alpha=sharp_alpha, mode="8-neighbor")
    sharpened = np.where(valid_mask > 0, sharpened, np.uint8(0)).astype(np.uint8)

    e_rob = roberts_edge_whitebox(sharpened)
    e_sob, _, _ = sobel_edge_whitebox(sharpened)
    e_pre = prewitt_edge_whitebox(sharpened)
    e_kir = kirsch_edge_whitebox(sharpened)
    e_lap = laplace_edge_whitebox(sharpened)
    e_can = canny_edge_whitebox(sharpened, low_ratio=canny_low, high_ratio=canny_high, valid_mask=valid_mask)

    roi_refined, refine_info = refine_roi_with_canny_and_m4(roi_initial, e_can, valid_mask, m4_tm=m4_tm)
    boundary, geom = extract_boundary_and_geometry(roi_refined)
    if raw_img_path is not None and Path(raw_img_path).exists():
        base_bgr = cv2.imread(str(raw_img_path), cv2.IMREAD_COLOR)
    else:
        base_bgr = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    overlay_bgr = base_bgr.copy()
    overlay_bgr[boundary > 0] = (80, 255, 0)

    sharp_npy = out_dir / "06_sharpened.npy"
    edges_png = out_dir / "06_edges.png"
    roi_init_png = out_dir / "06_roi_initial.png"
    roi_ref_png = out_dir / "06_roi_refined.png"
    overlay_png = out_dir / "06_lesion_overlay.png"
    np.save(sharp_npy, sharpened)
    cv2.imwrite(str(edges_png), e_can)
    cv2.imwrite(str(roi_init_png), roi_initial)
    cv2.imwrite(str(roi_ref_png), roi_refined)
    cv2.imwrite(str(overlay_png), overlay_bgr)

    edge_stats = {}
    for ename, emap in [("roberts", e_rob), ("sobel", e_sob), ("prewitt", e_pre), ("kirsch", e_kir), ("laplace", e_lap), ("canny", e_can)]:
        vals = emap[valid_mask > 0] if np.any(valid_mask > 0) else emap.ravel()
        edge_stats[ename] = {
            "mean_response": round(float(np.mean(vals)), 2),
            "edge_density_pct": round(float(np.mean(vals > 30) * 100.0), 2),
        }

    payload = {
        "module": "M06_Sharpening_and_Edge_Detection",
        "params": {"sharp_alpha": sharp_alpha, "canny_low": canny_low, "canny_high": canny_high},
        "metrics_before_m6": compute_quality_metrics(img_in, valid_mask=valid_mask),
        "metrics_after_m6_sharpened": compute_quality_metrics(sharpened, valid_mask=valid_mask),
        "edge_detectors_summary": edge_stats,
        "roi_refinement": refine_info,
        "lesion_geometry": geom,
        "artifacts": {
            "sharpened_npy": sharp_npy.name,
            "edges_png": edges_png.name,
            "roi_initial_png": roi_init_png.name,
            "roi_refined_png": roi_ref_png.name,
            "lesion_overlay_png": overlay_png.name,
        },
    }
    with open(out_dir / "m06_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload
