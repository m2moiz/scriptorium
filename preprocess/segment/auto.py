"""AutoSegmenter — routing per 03-CONTEXT.md auto-router decision tree."""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from .alpha import AlphaSegmenter
from .threshold import ThresholdSegmenter


def is_bimodal_line_art(
    image: np.ndarray,
    concentration: float = 0.80,
    peak_window: int = 20,
) -> bool:
    """True if grayscale histogram is dominated by two narrow peaks.

    Threshold is tunable; start at 0.80 and drop to 0.65 if real signature
    inputs misroute (well-lit photos can still have bimodal histograms).
    """
    gray = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total = gray.size
    order = np.argsort(-hist)
    p1 = int(order[0])
    p2_candidates = [int(b) for b in order[1:] if abs(int(b) - p1) >= peak_window]
    if not p2_candidates:
        return False
    p2 = p2_candidates[0]
    lo1, hi1 = max(0, p1 - peak_window), min(256, p1 + peak_window + 1)
    lo2, hi2 = max(0, p2 - peak_window), min(256, p2 + peak_window + 1)
    in_peaks = int(hist[lo1:hi1].sum() + hist[lo2:hi2].sum())
    return in_peaks / total >= concentration


def _has_nontrivial_alpha(image: np.ndarray) -> bool:
    if image.ndim != 3 or image.shape[2] != 4:
        return False
    alpha = image[..., 3]
    return bool(5 < float(alpha.mean()) < 250 and float(alpha.std()) > 5)


class AutoSegmenter:
    name = "auto"

    def segment(self, image: np.ndarray) -> np.ndarray:
        # Step 1: alpha bypass
        if _has_nontrivial_alpha(image):
            return AlphaSegmenter().segment(image)
        # Step 2: bimodal => threshold
        if is_bimodal_line_art(image):
            return ThresholdSegmenter().segment(image)
        # Step 3: color photo => rembg, with explicit fallback if extra missing.
        try:
            from .rembg_backend import RembgSegmenter

            seg = RembgSegmenter()  # raises if not installed (or NotImplementedError pre-03-03)
        except (RuntimeError, NotImplementedError) as e:
            warnings.warn(
                f"AutoSegmenter: rembg backend unavailable ({type(e).__name__}). "
                "Falling back to threshold backend; install with "
                "`uv add 'fourier-preprocess[rembg]'` for color-photo support.",
                stacklevel=2,
            )
            return ThresholdSegmenter().segment(image)
        return seg.segment(image)
