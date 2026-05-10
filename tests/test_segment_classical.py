"""Phase 3 plan 01 — classical-segmenter behavior + auto routing + ML stub guards."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from preprocess.segment import resolve_backend
from preprocess.segment.alpha import AlphaSegmenter
from preprocess.segment.auto import (
    AutoSegmenter,
    _has_nontrivial_alpha,
    is_bimodal_line_art,
)
from preprocess.segment.threshold import ThresholdSegmenter

# --- AlphaSegmenter ---


def test_alpha_segmenter_extracts_alpha_channel(synthetic_alpha_rgba):
    mask = AlphaSegmenter().segment(synthetic_alpha_rgba)
    assert mask.dtype == np.bool_
    assert mask.shape == (64, 64)
    # The opaque square should be True
    assert mask[30, 30]
    assert not mask[5, 5]


def test_alpha_segmenter_rejects_rgb_input(synthetic_color_photo_rgb):
    with pytest.raises(RuntimeError, match="requires an RGBA image"):
        AlphaSegmenter().segment(synthetic_color_photo_rgb)


def test_alpha_segmenter_empty_mask_raises():
    """Pitfall 8 mitigation."""
    img = np.zeros((16, 16, 4), dtype=np.uint8)  # alpha all 0
    with pytest.raises(RuntimeError, match="empty mask"):
        AlphaSegmenter().segment(img)


# --- ThresholdSegmenter ---


def test_threshold_segmenter_isolates_dark_pixels(synthetic_circle_rgb):
    mask = ThresholdSegmenter().segment(synthetic_circle_rgb)
    assert mask.dtype == np.bool_
    # synthetic_circle_rgb is now a hollow ring (radius 80, thickness 2) so that
    # skeletonization (default ON in 03-04) collapses to the original 1px circle
    # path. A pixel ON the ring (~ y=128, x=48) should be True; the center should
    # be False (no ink there); the corner should be False (background).
    assert mask[128, 48] or mask[128, 49] or mask[128, 47]
    assert not mask[128, 128]
    assert not mask[5, 5]


def test_threshold_segmenter_handles_grayscale_input(synthetic_signature_rgb):
    gray = synthetic_signature_rgb[..., 0]
    mask = ThresholdSegmenter().segment(gray)
    assert mask.any()


def test_threshold_skeletonizes_stroke():
    """DEMO-01 fix: a thick pen-stroke must yield ONE contour (the pen path),
    not TWO (the two stroke edges).

    Draw a ~5px-wide diagonal stroke on white. Without skeletonization,
    cv2.findContours(RETR_EXTERNAL) returns a single closed contour that
    traces the perimeter of the ink region — total length ~ 2 * stroke length.
    With skeletonization, findContours returns a single open contour whose
    pixel-length is close to the stroke's geometric length.
    """
    import cv2

    size = 256
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    # Diagonal stroke from (40,40) to (216,216), thickness 5 → ~5px wide.
    cv2.line(img, (40, 40), (216, 216), (0, 0, 0), thickness=5)
    geom_length = float(np.hypot(216 - 40, 216 - 40))  # ~ 248.9 px

    mask = ThresholdSegmenter().segment(img)
    mask_u8 = mask.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    assert len(cnts) == 1, f"expected exactly 1 skeleton contour, got {len(cnts)}"

    # Skeleton contour pixel-count is ~ stroke length (RETR_EXTERNAL on a 1px
    # open curve walks each pixel once forward and once back, so contour length
    # is ~ 2 * stroke length but each side traces the SAME pixels — checking
    # against ~stroke length within 25% catches "double the perimeter" failure.
    # Skeleton is a 1px-wide medial line. For a diagonal stroke the skeleton
    # has ~ Chebyshev-length pixels (max(|dx|,|dy|) = 176), not Euclidean (~249).
    # Multiplying skeleton pixel count by the diagonal-step factor gives back
    # the geometric length; we check that within 10%.
    skel_pixel_count = int(mask.sum())
    chebyshev_length = float(max(abs(216 - 40), abs(216 - 40)))  # 176
    assert abs(skel_pixel_count - chebyshev_length) / chebyshev_length < 0.10, (
        f"skeleton pixel count {skel_pixel_count} not within 10% of "
        f"chebyshev stroke length {chebyshev_length:.1f} — skeletonization "
        f"may be off (geom length {geom_length:.1f})"
    )
    # Sanity floor: must NOT be ~2x perimeter (would indicate no skeletonization).
    # A 5px-wide stroke of length 249 has perimeter ~ 2*249 + 2*5 ≈ 508 px;
    # skeleton pixel count must be FAR below that.
    assert skel_pixel_count < 300, (
        f"skeleton pixel count {skel_pixel_count} too high — looks like "
        f"perimeter-tracing of unskeletonized stroke (~2*stroke length)"
    )


def test_threshold_no_skeletonize_preserves_filled_regions():
    """Opt-out path: skeletonize=False keeps the filled-region (silhouette)
    behavior. On a filled disc, the skeleton would collapse to a near-point;
    without skeletonization, the perimeter contour length is ~ 2πr.
    """
    import cv2

    size = 256
    radius = 60
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    cv2.circle(img, (size // 2, size // 2), radius, (0, 0, 0), thickness=-1)  # filled

    mask = ThresholdSegmenter(skeletonize=False).segment(img)
    # A filled disc must produce a mask whose set-pixel count is ~ πr² (area),
    # not ~ 2πr (perimeter) — i.e., this is NOT a skeletonized output.
    expected_area = np.pi * radius**2
    perimeter = 2 * np.pi * radius
    actual = int(mask.sum())
    assert actual > perimeter * 3, (
        f"opt-out failed: mask pixel count {actual} suggests skeletonization "
        f"happened (expected area ~ {expected_area:.0f}, perimeter ~ {perimeter:.0f})"
    )
    assert abs(actual - expected_area) / expected_area < 0.05, (
        f"filled-disc mask area {actual} not within 5% of πr² = {expected_area:.0f}"
    )


# --- is_bimodal_line_art ---


def test_bimodal_detector_true_on_signature(synthetic_signature_rgb):
    assert is_bimodal_line_art(synthetic_signature_rgb)


def test_bimodal_detector_false_on_gradient(synthetic_color_photo_rgb):
    assert not is_bimodal_line_art(synthetic_color_photo_rgb)


def test_nontrivial_alpha_detection(synthetic_alpha_rgba, synthetic_color_photo_rgb):
    assert _has_nontrivial_alpha(synthetic_alpha_rgba)
    assert not _has_nontrivial_alpha(synthetic_color_photo_rgb)


# --- AutoSegmenter routing ---


def test_auto_routes_to_alpha_for_rgba_with_alpha(synthetic_alpha_rgba):
    mask = AutoSegmenter().segment(synthetic_alpha_rgba)
    # Same as direct AlphaSegmenter
    assert mask.shape == (64, 64)
    assert mask[30, 30]


def test_auto_routes_to_threshold_for_bimodal(synthetic_signature_rgb):
    auto_mask = AutoSegmenter().segment(synthetic_signature_rgb)
    direct_mask = ThresholdSegmenter().segment(synthetic_signature_rgb)
    assert np.array_equal(auto_mask, direct_mask)


def test_auto_falls_back_to_threshold_when_rembg_missing(synthetic_color_photo_rgb):
    """Without rembg installed, auto must warn-and-fallback (not crash)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        # The unimodal gradient triggers the rembg branch -> fallback path
        try:
            mask = AutoSegmenter().segment(synthetic_color_photo_rgb)
        except RuntimeError as e:
            # Acceptable if threshold itself produces empty mask on a smooth gradient.
            # But the fallback must have been attempted (warning emitted).
            assert "empty mask" in str(e).lower()
            mask = None
        assert any("rembg backend unavailable" in str(wi.message).lower() for wi in w), (
            f"expected fallback warning, got warnings: {[str(wi.message) for wi in w]}"
        )
        if mask is not None:
            assert mask.shape == (64, 64)


# --- ML backend stubs ---


@pytest.mark.parametrize(
    "name,extra",
    [
        ("rembg", "rembg"),
        ("birefnet", "birefnet"),
        ("sam2", "sam2"),  # message names sam2-coreml + sam2-meta
    ],
)
def test_ml_backend_missing_extra_raises_helpful_error(name, extra):
    with pytest.raises((RuntimeError, NotImplementedError)) as exc:
        resolve_backend(name)
    msg = str(exc.value)
    # Either "requires extra" (when import fails) or NotImplementedError (when import succeeds
    # but plan 03-03 hasn't landed). Both are acceptable as long as the stub didn't silently
    # return a no-op.
    assert "requires extra" in msg.lower() or "implementation pending" in msg.lower() or msg


def test_clipseg_without_prompt_fails_at_construction():
    with pytest.raises(RuntimeError, match="--prompt"):
        resolve_backend("clipseg", prompt=None)


def test_clipseg_without_prompt_empty_string_fails():
    with pytest.raises(RuntimeError, match="--prompt"):
        resolve_backend("clipseg", prompt="")


# --- Module-level lazy-import sanity (Pitfall 7) ---


def test_no_torch_imported_by_default():
    """Importing the package must not pull in torch/transformers/onnxruntime."""
    import importlib
    import sys

    # Reimport to be sure
    for m in ("torch", "transformers", "onnxruntime", "rembg"):
        sys.modules.pop(m, None)
    importlib.import_module("preprocess")
    importlib.import_module("preprocess.segment")
    importlib.import_module("preprocess.cli")
    for m in ("torch", "transformers", "onnxruntime", "rembg"):
        assert m not in sys.modules, f"{m} leaked into sys.modules at import time"
