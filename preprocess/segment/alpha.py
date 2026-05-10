"""AlphaSegmenter — extract alpha channel as mask. Bypass for clean inputs (PRE-02)."""

import numpy as np

from .base import assert_nonempty_mask


class AlphaSegmenter:
    name = "alpha"

    def segment(self, image: np.ndarray) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 4:
            raise RuntimeError(
                f"Backend 'alpha' requires an RGBA image (4 channels). Got shape: {image.shape}"
            )
        mask = image[..., 3] >= 128
        assert_nonempty_mask(mask, self.name)
        return mask
