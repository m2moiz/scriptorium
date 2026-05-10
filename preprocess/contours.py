"""Contour extraction + multi-stroke stitching.

Implements 03-CONTEXT 'Multi-stroke handling' decision: nearest-neighbor greedy
stitching with invisible jump segments. Single-contour fast path. TS-09 closed-loop
guarantee asserted before returning.
"""

from __future__ import annotations

import cv2
import numpy as np


def extract_contours(mask: np.ndarray) -> list[np.ndarray]:
    """Returns list of (M_i, 2) int arrays in (x, y) order, longest first.

    Uses RETR_EXTERNAL (no holes) and CHAIN_APPROX_NONE (every boundary pixel)
    per 03-CONTEXT contour-extraction decision.
    """
    if mask.dtype != np.bool_:
        mask = mask.astype(bool)
    if not mask.any():
        raise RuntimeError("extract_contours: input mask is empty")

    cnts, _ = cv2.findContours(
        mask.astype(np.uint8) * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    # Pitfall 16: cv2 contours are shape (M, 1, 2). Squeeze.
    cnts = [c.reshape(-1, 2) for c in cnts if c.shape[0] >= 4]
    if not cnts:
        raise RuntimeError("extract_contours: no contours of length >= 4 found")
    cnts.sort(key=lambda c: -len(c))
    return cnts


def stitch_contours(
    contours: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy nearest-neighbor stitching with invisible jump segments.

    Returns:
        pts:     (N, 2) float64 array — full path including closing back to start.
        is_jump: (N,) bool array — True at points that are jump landings (incl. final close).

    Closed-loop guarantee: pts[0] == pts[-1] within 1e-9 (TS-09).
    """
    if not contours:
        raise RuntimeError("stitch_contours: empty contours list")

    if len(contours) == 1:
        c = contours[0].astype(np.float64)
        pts = np.vstack([c, c[:1]])
        is_jump = np.zeros(len(pts), dtype=bool)
        is_jump[-1] = True
        return pts, is_jump

    visited = [False] * len(contours)
    visited[0] = True
    walk = [contours[0].astype(np.float64)]
    flags = [np.zeros(len(contours[0]), dtype=bool)]
    current_end = walk[0][-1]
    start_pt = walk[0][0]

    while not all(visited):
        best = None
        best_dist = float("inf")
        for i, c in enumerate(contours):
            if visited[i]:
                continue
            for end_idx in (0, -1):
                d = float(np.linalg.norm(c[end_idx].astype(np.float64) - current_end))
                if d < best_dist:
                    best_dist = d
                    best = (i, end_idx)
        assert best is not None  # loop guard guarantees at least one unvisited
        i, end_idx = best
        c = contours[i].astype(np.float64)
        if end_idx == -1:
            c = c[::-1]
        walk.append(c)
        seg_flags = np.zeros(len(c), dtype=bool)
        seg_flags[0] = True  # jump landing
        flags.append(seg_flags)
        current_end = c[-1]
        visited[i] = True

    walk.append(start_pt[None, :])
    flags.append(np.array([True]))

    pts = np.vstack(walk)
    is_jump = np.concatenate(flags)

    # TS-09 closed-loop assertion (03-RESEARCH §1: assert here, BEFORE resample).
    closure = float(np.linalg.norm(pts[0] - pts[-1]))
    assert closure < 1e-9, f"stitch_contours did not close loop: {closure=}"

    return pts, is_jump
