"""Debug overlay rendering (PRE-04, --debug-contours)."""

from __future__ import annotations

import colorsys
from pathlib import Path

import cv2
import numpy as np


def _hue_to_bgr(hue: float) -> tuple[int, int, int]:
    """hue in [0, 1] -> OpenCV BGR uint8 tuple."""
    r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
    return (int(b * 255), int(g * 255), int(r * 255))


def render_debug_overlay(
    image: np.ndarray,
    contours: list[np.ndarray],
    stitched_pts: np.ndarray,
    is_jump: np.ndarray,
    centroid_xy: tuple[float, float],
    output_path: Path,
) -> None:
    """Save <basename>.debug.png with multi-hue contours, dashed-gray jumps, red centroid.

    03-CONTEXT debug-overlay decision:
    - Original image as base layer
    - Each contour drawn in distinct hue (red -> orange -> yellow -> ...)
    - Jump segments drawn as dashed gray lines
    - Centroid marked with filled red circle, 4px radius
    """
    # cv2 writes BGR; if we got an RGB ndarray, swap.
    if image.ndim == 3 and image.shape[2] >= 3:
        canvas = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2BGR).copy()
    else:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    n_cnt = max(1, len(contours))
    for i, c in enumerate(contours):
        hue = i / n_cnt
        color = _hue_to_bgr(hue)
        cv2.polylines(canvas, [c.astype(np.int32)], isClosed=True, color=color, thickness=2)

    gray = (180, 180, 180)
    jump_idx = np.where(is_jump)[0]
    for j in jump_idx:
        if j == 0:
            continue
        p_prev = stitched_pts[j - 1].astype(np.int32)
        p_curr = stitched_pts[j].astype(np.int32)
        x0, y0 = int(p_prev[0]), int(p_prev[1])
        x1, y1 = int(p_curr[0]), int(p_curr[1])
        length = float(np.hypot(x1 - x0, y1 - y0))
        if length < 1.0:
            continue
        n_segs = max(1, int(length / 10))
        for s in range(0, n_segs, 2):
            t0 = s / n_segs
            t1 = min(1.0, (s + 1) / n_segs)
            pa = (int(x0 + (x1 - x0) * t0), int(y0 + (y1 - y0) * t0))
            pb = (int(x0 + (x1 - x0) * t1), int(y0 + (y1 - y0) * t1))
            cv2.line(canvas, pa, pb, gray, thickness=1, lineType=cv2.LINE_AA)

    cx, cy = int(round(centroid_xy[0])), int(round(centroid_xy[1]))
    cv2.circle(canvas, (cx, cy), 4, (0, 0, 255), thickness=-1, lineType=cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
