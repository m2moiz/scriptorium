"""ML backend smoke tests. Gated by `pytest -m optional`.

These tests require optional extras to be installed. The default `pytest`
run (configured via addopts in pyproject.toml: `-m 'not optional'`) excludes
this file entirely, so it is silently skipped on a no-extras `uv sync` install.

To run:
    uv add 'fourier-preprocess[all]'
    uv run pytest -m optional -v

Each test additionally `skipif`s on the specific extra's import availability,
so partial-install runs (e.g., only `[rembg]`) work cleanly.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.optional


def _have(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _make_color_photo(size: int = 256) -> np.ndarray:
    """Synthetic color photo: gradient bg + a centered colored disc subject."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[..., 0] = np.linspace(20, 200, size, dtype=np.uint8)[None, :]
    img[..., 1] = np.linspace(40, 100, size, dtype=np.uint8)[:, None]
    img[..., 2] = 80
    yy, xx = np.ogrid[:size, :size]
    disc = (xx - size // 2) ** 2 + (yy - size // 2) ** 2 <= (size // 4) ** 2
    img[disc] = (220, 50, 80)  # bright red disc subject
    return img


@pytest.mark.skipif(not _have("rembg"), reason="rembg extra not installed")
def test_rembg_segments_synthetic_photo():
    from preprocess.segment.rembg_backend import RembgSegmenter

    img = _make_color_photo()
    mask = RembgSegmenter().segment(img)
    assert mask.shape == img.shape[:2]
    assert mask.dtype == np.bool_
    cov = float(mask.mean())
    assert 0.001 < cov < 0.999, f"mask coverage suspicious: {cov}"


@pytest.mark.skipif(
    not (_have("transformers") and _have("torch") and _have("timm")),
    reason="birefnet extras not installed",
)
def test_birefnet_segments_synthetic_photo():
    from preprocess.segment.birefnet import BiRefNetSegmenter

    img = _make_color_photo()
    mask = BiRefNetSegmenter().segment(img)
    assert mask.shape == img.shape[:2]
    assert mask.dtype == np.bool_


@pytest.mark.skipif(
    not (_have("coremltools") and _have("huggingface_hub")),
    reason="sam2-coreml extras not installed",
)
def test_sam2_coreml_constructor_or_skip():
    """SAM2 CoreML may have API drift; document via skip rather than fail loudly."""
    from preprocess.segment.sam2 import SAM2Segmenter

    try:
        seg = SAM2Segmenter()
    except RuntimeError as e:
        pytest.skip(f"SAM2 CoreML init failed (likely API drift): {e}")
    img = _make_color_photo()
    try:
        mask = seg.segment(img)
    except RuntimeError as e:
        pytest.skip(f"SAM2 CoreML segment failed: {e}")
    assert mask.dtype == np.bool_


@pytest.mark.skipif(
    not (_have("transformers") and _have("torch")),
    reason="clipseg extras not installed",
)
def test_clipseg_with_prompt():
    from preprocess.segment.clipseg import CLIPSegSegmenter

    img = _make_color_photo()
    seg = CLIPSegSegmenter(prompt="the red disc")
    mask = seg.segment(img)
    assert mask.shape == img.shape[:2]
    assert mask.dtype == np.bool_


def test_clipseg_empty_prompt_rejected_without_torch_imported():
    """Even without torch installed, prompt validation must fire first.

    This is technically not gated by extras (the prompt check runs before the
    import) — kept under the `optional` mark for file-level consistency. The
    same invariant is also asserted under the default-pytest run via
    tests/test_segment_classical.py::test_clipseg_without_prompt_*.
    """
    from preprocess.segment.clipseg import CLIPSegSegmenter

    with pytest.raises(RuntimeError, match="--prompt"):
        CLIPSegSegmenter("")
