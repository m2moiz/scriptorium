"""RembgSegmenter — U2Net background removal via rembg + onnxruntime CoreML on macOS.

Lazy-imports rembg (Pitfall 7); raises a clear error pointing at the install
command when the extra is missing. Uses `only_mask=True` so we get the alpha
channel directly without compositing (Pitfall 9).
"""

from __future__ import annotations

import numpy as np

from .base import assert_nonempty_mask


class RembgSegmenter:
    name = "rembg"

    def __init__(self, model: str = "u2net") -> None:
        # Pitfall 7: lazy import — rembg pulls in onnxruntime + the model session.
        # rembg 2.0.75+ separates onnxruntime as an optional dep and calls
        # `sys.exit(1)` (raises SystemExit) at import time when it is missing,
        # rather than raising ImportError. Catch both.
        try:
            from rembg import new_session, remove
        except (ImportError, SystemExit) as e:
            raise RuntimeError(
                "Backend 'rembg' requires extra dependencies "
                "(rembg + onnxruntime). "
                "Run: uv add 'fourier-preprocess[rembg]'"
            ) from e
        self._remove = remove
        self._session = new_session(model)

    def segment(self, image: np.ndarray) -> np.ndarray:
        # Strip alpha if present; rembg expects RGB.
        rgb = image[..., :3] if image.ndim == 3 else image
        # only_mask=True returns single-channel matte. Output type can be ndarray
        # or PIL.Image depending on rembg version; handle both defensively.
        mask = self._remove(rgb, session=self._session, only_mask=True)
        if hasattr(mask, "convert"):  # PIL.Image fallback
            mask = np.array(mask)
        if mask.ndim == 3:
            mask = mask[..., 0]
        bool_mask = mask >= 128
        assert_nonempty_mask(bool_mask, self.name)
        return bool_mask
