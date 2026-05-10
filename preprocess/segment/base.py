"""Segmenter Protocol — locked contract per 03-CONTEXT.md."""

from typing import Protocol

import numpy as np


class Segmenter(Protocol):
    name: str

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Return H×W bool mask. True = subject, False = background.

        Args:
            image: H×W×3 RGB or H×W×4 RGBA uint8 ndarray.

        Raises:
            RuntimeError: empty-mask, missing-extra, missing-prompt failures.
        """
        ...


def assert_nonempty_mask(mask: np.ndarray, backend_name: str) -> None:
    """Pitfall 8: empty masks must fail loudly, not produce zero coefficients."""
    if mask.dtype != np.bool_:
        mask = mask.astype(bool)
    if not mask.any():
        raise RuntimeError(
            f"Segmenter '{backend_name}' produced an empty mask. "
            "Try a different backend or check the input image."
        )
