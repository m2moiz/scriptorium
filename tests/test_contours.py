"""Phase 3 plan 02 — contour extraction + stitching."""

import numpy as np
import pytest

from preprocess.contours import extract_contours, stitch_contours


def test_extract_contours_single_circle():
    mask = np.zeros((128, 128), dtype=bool)
    yy, xx = np.ogrid[:128, :128]
    mask[(xx - 64) ** 2 + (yy - 64) ** 2 <= 30**2] = True
    cnts = extract_contours(mask)
    assert len(cnts) == 1
    assert cnts[0].shape[1] == 2
    assert cnts[0].shape[0] >= 50  # circle perimeter ~188 px


def test_extract_contours_returns_longest_first():
    mask = np.zeros((128, 128), dtype=bool)
    yy, xx = np.ogrid[:128, :128]
    mask[(xx - 30) ** 2 + (yy - 30) ** 2 <= 20**2] = True  # bigger
    mask[(xx - 90) ** 2 + (yy - 90) ** 2 <= 8**2] = True  # smaller
    cnts = extract_contours(mask)
    assert len(cnts) == 2
    assert len(cnts[0]) > len(cnts[1])


def test_extract_contours_empty_mask_raises():
    with pytest.raises(RuntimeError, match="empty"):
        extract_contours(np.zeros((16, 16), dtype=bool))


def test_stitch_single_contour_closes_loop():
    c = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float64)
    pts, is_jump = stitch_contours([c])
    assert pts.shape == (5, 2)
    assert np.allclose(pts[0], pts[-1])
    assert bool(is_jump[-1]) is True
    assert not is_jump[:-1].any()


def test_stitch_three_disconnected_contours_one_loop():
    c1 = np.array([[0, 0], [10, 0], [10, 10]], dtype=np.float64)
    c2 = np.array([[20, 20], [30, 20], [30, 30]], dtype=np.float64)
    c3 = np.array([[40, 40], [50, 40], [50, 50]], dtype=np.float64)
    pts, is_jump = stitch_contours([c1, c2, c3])
    assert pts.shape[0] == 3 + 3 + 3 + 1  # 10
    assert np.allclose(pts[0], pts[-1])
    # is_jump count: 2 mid-stitch landings + 1 final close = 3
    assert int(is_jump.sum()) == 3


def test_stitch_empty_raises():
    with pytest.raises(RuntimeError):
        stitch_contours([])
