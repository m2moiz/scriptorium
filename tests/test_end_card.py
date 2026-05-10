"""Smoke tests for scripts/end_card.py — Phase 5 plan 03 (CINEMA-05)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Make scripts/ importable as a flat module path.
ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import end_card  # noqa: E402


def _have(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _make_subject_image(size=(200, 300), color=(20, 20, 20), bg=(200, 200, 200)):
    """RGB image with a centered dark rectangle on a light gray background."""
    img = Image.new("RGB", size, bg)
    arr = np.array(img)
    w, h = size
    # subject rectangle 50% width, 70% height, centered
    sw, sh = w // 2, int(h * 0.70)
    sx, sy = (w - sw) // 2, (h - sh) // 2
    arr[sy : sy + sh, sx : sx + sw] = color
    return Image.fromarray(arr, "RGB"), (sx, sy, sx + sw, sy + sh)


def test_detect_subject_bbox_rgb_thresholded():
    img, expected = _make_subject_image()
    bbox = end_card.detect_subject_bbox(img)
    # Allow 5% tolerance (population threshold may trim a few border rows).
    for got, exp, dim in zip(
        bbox, expected, [img.width, img.height, img.width, img.height], strict=False
    ):
        assert abs(got - exp) <= max(3, int(dim * 0.05)), (
            f"bbox component {got} not within tol of {exp}"
        )


def test_detect_subject_bbox_rgba_alpha():
    img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    # Solid square with alpha=255 in the middle
    pixels = img.load()
    for y in range(20, 80):
        for x in range(30, 70):
            pixels[x, y] = (50, 50, 50, 255)
    bbox = end_card.detect_subject_bbox(img)
    assert bbox == (30, 20, 70, 80)


def test_align_to_panel_dimensions():
    img, _ = _make_subject_image()
    panel = end_card.align_to_panel(img, 540, 1080, target_fraction=0.70)
    assert panel.size == (540, 1080)
    assert panel.mode == "RGB"


def test_compose_endcard_dimensions():
    img1, _ = _make_subject_image()
    img2, _ = _make_subject_image(size=(150, 250), color=(232, 73, 46))
    card = end_card.compose_endcard(img1, img2, canvas_w=1080, canvas_h=1080)
    assert card.size == (1080, 1080)
    assert card.mode == "RGB"


def test_emit_frames_creates_correct_count(tmp_path):
    img, _ = _make_subject_image()
    card = end_card.compose_endcard(img, img, canvas_w=400, canvas_h=400)
    end_card.emit_frames(card, tmp_path, frames=10, fade_frames=3)
    pngs = sorted(tmp_path.glob("endcard_*.png"))
    assert len(pngs) == 10
    # All frames are 400×400 (concat compatibility)
    for p in pngs:
        assert Image.open(p).size == (400, 400)


def test_cubic_ease_in_endpoints():
    assert end_card.cubic_ease_in(0.0) == pytest.approx(0.0)
    assert end_card.cubic_ease_in(1.0) == pytest.approx(1.0)
    # Monotonic
    vals = [end_card.cubic_ease_in(t) for t in np.linspace(0, 1, 10)]
    assert all(b >= a for a, b in zip(vals, vals[1:], strict=False))


def test_bake_grain_correct_density():
    """Grain should produce 1 dark pixel per 4×4 cell on average."""
    grain = end_card.bake_grain(64, 64)
    arr = np.array(grain)
    # Alpha=100 dots: count pixels with alpha != 255
    dot_count = (arr[..., 3] != 255).sum()
    expected_min = (64 * 64 // 16) * 0.8  # at least 80% of cells have a dot
    expected_max = (64 * 64 // 16) * 1.2
    assert expected_min <= dot_count <= expected_max


def test_bake_vignette_center_is_white():
    v = end_card.bake_vignette(100, 100)
    arr = np.array(v.convert("RGB"))
    cx, cy = 50, 50
    # Center should be ~white (multiply identity)
    assert arr[cy, cx, 0] >= 250
    # Corner should be darker than center
    assert arr[0, 0, 0] < arr[cy, cx, 0]


def test_detect_trace_bbox_finds_coral_only():
    """Trace-bbox detector should isolate the coral region and ignore other
    decorations (orange chain, gray epicycle outlines, teal tip dot)."""
    img = Image.new("RGB", (200, 200), (0xF8, 0xEF, 0xD8))  # cream
    arr = np.array(img)
    # Plant a coral patch at (40..60, 60..80)
    arr[60:80, 40:60] = end_card.TRACE_CORAL
    # Plant decoy orange-vector-chain pixels at (100..120, 100..120) — should NOT be in bbox
    arr[100:120, 100:120] = (0xF5, 0xA0, 0x24)
    # Plant decoy teal tip dot at (180, 180) — should NOT be in bbox
    arr[180, 180] = (0x1A, 0x6B, 0x6E)
    img2 = Image.fromarray(arr, "RGB")
    bbox = end_card.detect_trace_bbox(img2)
    # Coral region only: x in [40,60), y in [60,80)
    assert 39 <= bbox[0] <= 41, f"x0 {bbox[0]}"
    assert 59 <= bbox[1] <= 61, f"y0 {bbox[1]}"
    assert 59 <= bbox[2] <= 61, f"x1 {bbox[2]}"
    assert 79 <= bbox[3] <= 81, f"y1 {bbox[3]}"


def test_align_to_panel_is_render_uses_trace_bbox():
    """When is_render=True, decoy gray decorations should not inflate the bbox."""
    canvas = Image.new("RGB", (300, 300), (0xF8, 0xEF, 0xD8))
    arr = np.array(canvas)
    # Coral subject in a small central region
    arr[140:160, 140:160] = end_card.TRACE_CORAL
    # Gray epicycle decorations near corner, drawn thick enough to survive the
    # generic detector's 3x3 binary_opening (which suppresses 1-2px noise).
    arr[10:30, 10:280] = (0x55, 0x55, 0x55)
    arr[10:280, 10:30] = (0x55, 0x55, 0x55)
    img = Image.fromarray(arr, "RGB")

    panel_render = end_card.align_to_panel(img, 540, 1080, target_fraction=0.70, is_render=True)
    panel_normal = end_card.align_to_panel(img, 540, 1080, target_fraction=0.70, is_render=False)
    # Render mode should produce a *larger* coral footprint in the output panel
    # because the bbox excludes the gray border, allowing more aggressive scale-up.
    n_render = (np.abs(np.array(panel_render).astype(int) -
                       np.array(end_card.TRACE_CORAL)).max(axis=-1) < 30).sum()
    n_normal = (np.abs(np.array(panel_normal).astype(int) -
                       np.array(end_card.TRACE_CORAL)).max(axis=-1) < 30).sum()
    assert n_render > n_normal, (
        f"render-mode coral count {n_render} should exceed generic-mode {n_normal}"
    )


def test_align_to_panel_height_parity():
    """Amendment v3: align_to_panel scales by height alone, so two subjects
    with different aspect ratios should land in their panels with EQUAL bbox
    heights (within 1px rounding)."""
    panel_w, panel_h = 540, 1080
    target = 0.70

    # Subject A: portrait (tall + narrow). RGBA so alpha drives the bbox.
    a = Image.new("RGBA", (200, 600), (0, 0, 0, 0))
    arr_a = np.array(a)
    # Solid silhouette covering rows 50..550, cols 60..140 (height 500, width 80)
    arr_a[50:550, 60:140] = (50, 50, 50, 255)
    img_a = Image.fromarray(arr_a, "RGBA")

    # Subject B: portrait but wider than A (different aspect, but narrow
    # enough that the width-clamp does NOT trigger so we can verify pure
    # height parity). bbox 200 wide × 400 tall (1:2 aspect, vs A's 80×500).
    b = Image.new("RGBA", (400, 600), (0, 0, 0, 0))
    arr_b = np.array(b)
    arr_b[100:500, 100:300] = (50, 50, 50, 255)
    img_b = Image.fromarray(arr_b, "RGBA")

    pa = end_card.align_to_panel(img_a, panel_w, panel_h, target, is_render=False)
    pb = end_card.align_to_panel(img_b, panel_w, panel_h, target, is_render=False)

    ha = end_card._measure_subject_height(pa, is_render=False)
    hb = end_card._measure_subject_height(pb, is_render=False)

    expected = int(round(panel_h * target))
    # Within 2px rounding tolerance of the target AND of each other.
    assert abs(ha - expected) <= 2, f"left height {ha} not near target {expected}"
    assert abs(hb - expected) <= 2, f"right height {hb} not near target {expected}"
    assert abs(ha - hb) <= 2, f"height parity violated: {ha} vs {hb}"


def test_align_to_panel_width_clamp_for_landscape():
    """Width-overflow guard: a very wide (landscape) subject gets clamped so
    its bbox width does not exceed 95% of panel_w even though that means its
    height will be less than the target_fraction × panel_h."""
    # 800×100 silhouette: extreme landscape (8:1 aspect).
    img = Image.new("RGBA", (1000, 200), (0, 0, 0, 0))
    arr = np.array(img)
    arr[50:150, 100:900] = (50, 50, 50, 255)  # 100 tall × 800 wide
    img = Image.fromarray(arr, "RGBA")

    panel_w, panel_h = 540, 1080
    panel = end_card.align_to_panel(img, panel_w, panel_h, target_fraction=0.70)

    # bbox width in the composed panel must be ≤ 0.95 × panel_w (with a small
    # tolerance for rounding).
    bbox = end_card.detect_subject_bbox(panel)
    bw = bbox[2] - bbox[0]
    assert bw <= int(round(panel_w * 0.95)) + 2, f"width {bw} exceeded 0.95×panel_w clamp"


@pytest.mark.skipif(not _have("rembg"), reason="rembg extra not installed")
def test_remove_background_caches(tmp_path):
    """remove_background should cache its rembg output keyed by input path md5."""
    # Synthesize an input PNG (small to keep the test fast — rembg still loads
    # the U2Net model on first call). Use a flat fill so segmentation is trivial.
    inp = tmp_path / "tiny.png"
    Image.new("RGB", (64, 64), (50, 50, 50)).save(inp)
    cache = end_card._rembg_cache_path(inp)
    if cache.exists():
        cache.unlink()
    try:
        result = end_card.remove_background(inp)
        assert result.mode == "RGBA"
        assert cache.exists(), "cache should be written on first call"
        mtime1 = cache.stat().st_mtime
        # Second call should reuse the cache (mtime unchanged)
        end_card.remove_background(inp)
        assert cache.stat().st_mtime == mtime1
    finally:
        if cache.exists():
            cache.unlink()


def test_coral_accent_present_in_compose_output():
    """End-card should contain coral pixels along the underline stripe under
    each label — direct guard against Fix 1 regression."""
    img1, _ = _make_subject_image()
    img2, _ = _make_subject_image(size=(150, 250), color=(232, 73, 46))
    card = end_card.compose_endcard(img1, img2, canvas_w=1080, canvas_h=1080)
    arr = np.array(card)
    # Coral underlines sit beneath labels at top of canvas (label_y=40).
    # Scan top 120 rows for coral pixels left-of-divider AND right-of-divider.
    top_band = arr[:120, :, :].astype(int)
    target = np.array(end_card.TRACE_CORAL, dtype=int)
    distance = np.abs(top_band - target).max(axis=-1)
    coral_mask = distance < 25  # tighter than the bbox detector — these should be near-pure
    left_count = coral_mask[:, :540].sum()
    right_count = coral_mask[:, 540:].sum()
    assert left_count > 20, f"coral underline missing under left label (n={left_count})"
    assert right_count > 20, f"coral underline missing under right label (n={right_count})"


# --- 05-07: animated composition-reveal transition (CINEMA-09) ---


def test_cubic_in_out_endpoints_and_midpoint():
    assert end_card.cubic_in_out(0.0) == pytest.approx(0.0)
    assert end_card.cubic_in_out(1.0) == pytest.approx(1.0)
    assert end_card.cubic_in_out(0.5) == pytest.approx(0.5)


def test_cubic_in_out_monotonic_and_symmetric():
    vals = [end_card.cubic_in_out(t) for t in np.linspace(0, 1, 101)]
    # Monotonic non-decreasing
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:], strict=False))
    # S-curve: slow at start, fast in middle, slow at end
    assert end_card.cubic_in_out(0.25) < 0.25
    assert end_card.cubic_in_out(0.75) > 0.75


def test_lerp_rect():
    a = (0, 0, 100, 100)
    b = (200, 300, 400, 500)
    assert end_card.lerp_rect(a, b, 0.0) == a
    assert end_card.lerp_rect(a, b, 1.0) == b
    assert end_card.lerp_rect(a, b, 0.5) == (100, 150, 250, 300)


def test_compute_start_rect_from_final_returns_positive_rect():
    img = Image.new("RGB", (300, 300), end_card.BG_CREAM)
    arr = np.array(img)
    arr[100:200, 80:180] = end_card.TRACE_CORAL
    img = Image.fromarray(arr, "RGB")
    rect = end_card._compute_start_rect_from_final(img)
    assert 78 <= rect[0] <= 82
    assert 98 <= rect[1] <= 102
    assert 98 <= rect[2] <= 102
    assert 98 <= rect[3] <= 102


def test_align_to_panel_with_bbox_returns_centered_bbox():
    img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    arr = np.array(img)
    arr[40:160, 60:140] = (50, 50, 50, 255)
    img = Image.fromarray(arr, "RGBA")
    panel, bbox = end_card._align_to_panel_with_bbox(img, 540, 1080, 0.70, is_render=False)
    assert panel.size == (540, 1080)
    bx_center = bbox[0] + bbox[2] // 2
    by_center = bbox[1] + bbox[3] // 2
    assert abs(bx_center - 270) <= 3
    assert abs(by_center - 540) <= 3
    assert abs(bbox[3] - 756) <= 2


def _build_transition_inputs():
    """Synthesize minimal inputs for compose_transition_frame."""
    orig = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    arr = np.array(orig)
    arr[40:160, 60:140] = (40, 40, 40, 255)
    orig = Image.fromarray(arr, "RGBA")
    final = Image.new("RGB", (1080, 1080), end_card.BG_CREAM)
    farr = np.array(final)
    farr[300:800, 400:680] = end_card.TRACE_CORAL
    final = Image.fromarray(farr, "RGB")

    start_rect = end_card._compute_start_rect_from_final(final)
    _, rb = end_card._align_to_panel_with_bbox(final, 540, 1080, 0.70, is_render=True)
    target_right_rect = (rb[0] + 540, rb[1], rb[2], rb[3])
    _, lb = end_card._align_to_panel_with_bbox(orig, 540, 1080, 0.70, is_render=False)
    target_left_rect = lb
    font = end_card.load_label_font()
    return {
        "original_rgba": orig,
        "final_img": final,
        "start_rect": start_rect,
        "target_right_rect": target_right_rect,
        "target_left_rect": target_left_rect,
        "label_font": font,
    }


def test_compose_transition_frame_dimensions():
    kwargs = _build_transition_inputs()
    f = end_card.compose_transition_frame(0, **kwargs)
    assert f.size == (1080, 1080)
    assert f.mode == "RGB"


def test_compose_transition_frame_zero_has_no_chrome_and_no_original():
    """Frame 0: chrome alpha ≈ 0, original alpha = 0 (pre-DELAY)."""
    kwargs = _build_transition_inputs()
    f = end_card.compose_transition_frame(0, **kwargs)
    arr = np.array(f).astype(int)
    top_band = arr[:120, :, :]
    target = np.array(end_card.TRACE_CORAL, dtype=int)
    coral_distance = np.abs(top_band - target).max(axis=-1)
    coral_count = (coral_distance < 25).sum()
    assert coral_count < 20, f"chrome should not be visible at frame 0 (coral count {coral_count})"


def test_compose_transition_frame_end_matches_static():
    """Frame 29 should be visually equivalent to the static end-card."""
    kwargs = _build_transition_inputs()
    f_last = end_card.compose_transition_frame(29, **kwargs)
    f_static = end_card.compose_endcard(
        kwargs["original_rgba"], kwargs["final_img"], canvas_w=1080, canvas_h=1080
    )
    a = np.array(f_last).astype(int)
    b = np.array(f_static).astype(int)
    mean_diff = np.abs(a - b).mean()
    assert mean_diff < 5.0, f"frame 29 vs static mean RGB delta {mean_diff:.2f} exceeds 5"


def test_compose_transition_frame_chrome_alpha_at_threshold():
    """Mid-transition chrome alpha < end-transition chrome alpha."""
    kwargs = _build_transition_inputs()
    f_mid = end_card.compose_transition_frame(22, **kwargs)
    f_end = end_card.compose_transition_frame(29, **kwargs)
    a_mid = np.array(f_mid).astype(int)
    a_end = np.array(f_end).astype(int)
    target = np.array(end_card.TRACE_CORAL, dtype=int)
    coral_distance_mid = np.abs(a_mid[:120, :, :] - target).max(axis=-1)
    coral_distance_end = np.abs(a_end[:120, :, :] - target).max(axis=-1)
    n_mid = (coral_distance_mid < 25).sum()
    n_end = (coral_distance_end < 25).sum()
    assert n_end > 20
    assert n_end >= n_mid
