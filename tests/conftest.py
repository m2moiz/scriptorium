"""Pytest synthetic fixtures.

We generate test images in-memory (no shipped PNGs) per 03-CONTEXT specifics.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def synthetic_circle_rgb() -> np.ndarray:
    """256x256 white-bg with a black hollow ring (radius 80, thickness 2) at center.

    Hollow (not filled) so that ThresholdSegmenter's skeletonization step (added in
    03-04 to fix DEMO-01) collapses the 2px ring to the original 1px circle path,
    preserving the |c_1|≈1 invariant. A filled disc would skeletonize to a single
    point, which would break the synthetic-circle pipeline tests.
    """
    import cv2

    img = np.full((256, 256, 3), 255, dtype=np.uint8)
    cv2.circle(img, (128, 128), 80, (0, 0, 0), thickness=2)
    return img


@pytest.fixture
def synthetic_signature_rgb() -> np.ndarray:
    """White paper, thin black strokes — bimodal histogram."""
    img = np.full((128, 128, 3), 240, dtype=np.uint8)
    # Diagonal "signature" stroke
    for i in range(20, 100):
        img[i, i : i + 3] = 30
        img[i, 120 - i : 123 - i] = 30
    return img


@pytest.fixture
def synthetic_alpha_rgba() -> np.ndarray:
    """Transparent background, opaque centered square."""
    img = np.zeros((64, 64, 4), dtype=np.uint8)
    img[..., :3] = 200  # gray-ish color where opaque
    img[20:44, 20:44, 3] = 255
    return img


@pytest.fixture
def synthetic_color_photo_rgb() -> np.ndarray:
    """Smooth gradient — unimodal histogram, would route to rembg in auto."""
    g = np.linspace(0, 255, 64, dtype=np.uint8)
    return np.tile(g[None, :, None], (64, 1, 3))
