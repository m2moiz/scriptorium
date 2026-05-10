"""Arc-length resampling via splprep + splev (TS-05)."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import splev, splprep


def arc_length_resample(points: np.ndarray, n: int = 2048) -> np.ndarray:
    """Resample a closed-loop path to N uniformly-spaced (in arc length) points.

    Args:
        points: (M, 2) float array. MUST be a closed loop (points[0] == points[-1]).
        n: target sample count (default N=2048 — matches renderer's expectation).

    Returns:
        (N, 2) float array, also closed-loop (last point implicit by periodicity).

    Raises:
        ValueError on too-short input or degenerate (zero-length) path.
    """
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"expected (M, 2) array, got shape {points.shape}")
    if len(points) < 4:
        raise ValueError(f"need >= 4 points to fit cubic spline, got {len(points)}")

    xs = points[:, 0].astype(np.float64)
    ys = points[:, 1].astype(np.float64)

    # Pitfall 2: dedupe consecutive duplicates (zero-length segments break splprep).
    diffs = np.diff(xs) ** 2 + np.diff(ys) ** 2
    keep = np.concatenate([[True], diffs > 0])
    xs = xs[keep]
    ys = ys[keep]
    if len(xs) < 4:
        raise ValueError("after dedupe, fewer than 4 distinct points remain")

    # Cumulative arc-length parametrization on the OPEN polyline (no wrap diff).
    seg = np.sqrt(np.diff(xs) ** 2 + np.diff(ys) ** 2)
    u_in = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(u_in[-1])
    if total <= 0:
        raise ValueError("path has zero total length")
    u_in = u_in / total  # in [0, 1]

    # Pitfall 1: per=1 requires xs[0] == xs[-1] AND ys[0] == ys[-1].
    # The caller (stitch_contours) guarantees this, but enforce here too.
    if abs(xs[0] - xs[-1]) > 1e-9 or abs(ys[0] - ys[-1]) > 1e-9:
        # Force-close defensively
        xs = np.append(xs, xs[0])
        ys = np.append(ys, ys[0])
        u_in = np.append(u_in, 1.0)

    tck, _ = splprep([xs, ys], u=u_in, s=0, per=1, k=3)

    # Pitfall 3: endpoint=False — FFT wants exactly N samples, no duplicate wrap point.
    u_new = np.linspace(0.0, 1.0, n, endpoint=False)
    xs_out, ys_out = splev(u_new, tck)
    return np.column_stack([np.asarray(xs_out), np.asarray(ys_out)])
