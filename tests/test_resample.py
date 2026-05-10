"""Phase 3 plan 02 — arc-length resampling."""

import numpy as np
import pytest

from preprocess.resample import arc_length_resample


def test_resample_unit_circle_uniform_spacing():
    """Closed-loop circle resampled to N=2048 should have ~uniform arc-length spacing."""
    # Deliberately uneven: cluster points on one half.
    t_uneven = np.concatenate(
        [
            np.linspace(0, np.pi, 150, endpoint=False),
            np.linspace(np.pi, 2 * np.pi, 50, endpoint=False),
        ]
    )
    t_uneven = np.append(t_uneven, 0.0)  # close the loop
    xs = np.cos(t_uneven)
    ys = np.sin(t_uneven)
    pts_in = np.column_stack([xs, ys])
    pts_out = arc_length_resample(pts_in, n=2048)
    assert pts_out.shape == (2048, 2)

    seg = np.sqrt(
        (np.diff(pts_out[:, 0], append=pts_out[0, 0])) ** 2
        + (np.diff(pts_out[:, 1], append=pts_out[0, 1])) ** 2
    )
    mean = seg.mean()
    assert seg.std() / mean < 0.01, f"resample non-uniform: std/mean={seg.std() / mean}"


def test_resample_too_few_points_raises():
    with pytest.raises(ValueError):
        arc_length_resample(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]))


def test_resample_handles_duplicate_consecutive_points():
    """Pitfall 2: duplicates must be deduped, not break splprep."""
    pts = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],  # duplicate
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ]
    )
    out = arc_length_resample(pts, n=128)
    assert out.shape == (128, 2)
    assert np.isfinite(out).all()
