"""ThresholdSegmenter — Otsu's binarization (+ skeletonization) for line art / signatures."""

import cv2
import numpy as np
from skimage.morphology import skeletonize as _skeletonize

from .base import assert_nonempty_mask


class ThresholdSegmenter:
    name = "threshold"

    def __init__(self, *, skeletonize: bool = True) -> None:
        """
        Args:
            skeletonize: If True (default), collapse the binarized stroke mask to
                its 1-pixel medial axis via skimage.morphology.skeletonize.
                Set False to preserve the original filled-region mask (silhouette
                use case — alpha/rembg/SAM2 backends already produce silhouettes;
                this opt-out exists so a silhouette caller can borrow the threshold
                segmenter without collapsing it to a skeleton).
        """
        self.skeletonize = skeletonize

    def segment(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        # 3x3 + sigma 0.8: smallest blur that suppresses paper grain
        # without softening 1.5-2px pen strokes (03-RESEARCH §5).
        blurred = cv2.GaussianBlur(gray, ksize=(3, 3), sigmaX=0.8)
        # Pitfall 13: OTSU+BINARY_INV is bit-OR'd; literal `0` threshold ignored
        # because OTSU computes it. BINARY_INV produces 255 for ink (dark px).
        _, mask_u8 = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        mask = mask_u8 > 0
        if self.skeletonize:
            # DEMO-01 gap fix (Phase 3 UAT): without skeletonization,
            # cv2.findContours(RETR_EXTERNAL) traces both sides of every pen-stroke
            # (the perimeter of the ink-filled region) instead of the pen path itself.
            # Skeletonize collapses each stroke to a 1px medial line so findContours
            # returns the pen trajectory.
            mask = _skeletonize(mask)
        assert_nonempty_mask(mask, self.name)
        return mask
