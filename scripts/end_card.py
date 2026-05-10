"""End-card composer for Fourier-Drawing MP4 close.

Produces a 2-second (60-frame @ 30fps) end-card sequence where the original
input image (left panel) is spatially aligned to the Fourier reconstruction
(right panel): each subject's bbox occupies 70% of its panel and is centered
identically, so a viewer can mentally superimpose the two and instantly see
which features the reconstruction captured vs. lost.

Aesthetic continuity with the renderer (theme.rs / render.rs):
  * Cream background `#F8EFD8` (theme::bg_cream)
  * Halftone grain at 1×1 black dots, alpha 100, 4-pixel grid with row-offset
    (port of render.rs::bake_grain) — Multiply blend
  * Radial vignette: white center → cream-edge-ratio at 0.75 canvas radius
    (port of render.rs::bake_vignette) — Multiply blend
  * Editorial typography (Helvetica Neue Light 28pt, dark gray)
  * Coral 2px accent line under each label (theme::trace_coral)
  * Center divider in warm gray (theme::epicycle_outline) with 80px top/bottom
    padding so it reads as a column rule, not a wall.

Reveal motion: cubic-ease-in alpha fade over `fade_frames` (default 15 = 0.5s),
then static hold for the remainder. The first frame is pure cream; the last
frame is the full composition.

CLI:
    uv run --project scripts python scripts/end_card.py \\
      --original inputs/batman.png \\
      --render out/final.png \\
      --out out/endcard-frames \\
      --frames 60 --fade-frames 15

Locked layout (Path A from plan 05-03):
  total canvas 1080×1080 (matches main animation; required for ffmpeg concat
  demuxer compatibility), two 540×1080 panels side-by-side.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

# ---- locked palette (mirrors src/theme.rs) ---------------------------------
BG_CREAM = (0xF8, 0xEF, 0xD8)
BG_EDGE = (0xF0, 0xE2, 0xBE)
TRACE_CORAL = (0xE8, 0x49, 0x2E)
EPICYCLE_OUTLINE_RGB = (0x55, 0x55, 0x55)
EPICYCLE_OUTLINE_ALPHA = 0xA0
LABEL_GRAY = (0x3A, 0x3A, 0x3A)

# ---- typography ------------------------------------------------------------
LABEL_FONT_PATHS = [
    # Helvetica Neue Light (index=7 in the .ttc on macOS Sonoma+).
    ("/System/Library/Fonts/HelveticaNeue.ttc", 28, 7),
    # UltraLight, then Regular as graceful fallback.
    ("/System/Library/Fonts/HelveticaNeue.ttc", 28, 5),
    ("/System/Library/Fonts/HelveticaNeue.ttc", 28, 0),
    # Fallback to regular Helvetica at slightly smaller size.
    ("/System/Library/Fonts/Helvetica.ttc", 26, 0),
    ("/System/Library/Fonts/Helvetica.ttc", 26, None),
]


def load_label_font() -> ImageFont.FreeTypeFont:
    """Try the locked font preferences in order; fall back to PIL default."""
    for path, size, idx in LABEL_FONT_PATHS:
        try:
            if idx is None:
                return ImageFont.truetype(path, size)
            return ImageFont.truetype(path, size, index=idx)
        except OSError:
            continue
    return ImageFont.load_default()


# ---- background removal (for the original input panel) --------------------
def _rembg_cache_path(orig_path: Path) -> Path:
    """Stable per-file cache key so re-running `make mp4` doesn't re-rembg."""
    h = hashlib.md5(str(orig_path.resolve()).encode("utf-8")).hexdigest()[:12]
    base = orig_path.stem
    return Path(tempfile.gettempdir()) / f"endcard_{base}_{h}_no_bg.png"


def remove_background(orig_path: Path) -> Image.Image:
    """Run rembg on the input PNG, returning RGBA with transparent background.

    Caches result at /tmp/endcard_<basename>_<md5>_no_bg.png so subsequent
    invocations reuse the mask without re-running U2Net (rembg loads its
    ONNX model on first call — slow on cold invocation).
    """
    cache = _rembg_cache_path(orig_path)
    if cache.exists():
        return Image.open(cache).convert("RGBA")

    from rembg import remove as rembg_remove  # lazy: heavy import

    with open(orig_path, "rb") as f:
        raw = f.read()
    out_bytes = rembg_remove(raw)
    rgba = Image.open(io.BytesIO(out_bytes)).convert("RGBA")
    rgba.save(cache, optimize=False)
    return rgba


# ---- subject bbox detection ------------------------------------------------
def detect_trace_bbox(img: Image.Image, distance_threshold: float = 30.0) -> tuple[int, int, int, int]:
    """Bbox of the coral trace color in a rendered Fourier frame.

    Used instead of the generic background-threshold detector because the
    rendered frame contains the epicycle apparatus (gray circles + orange
    vector chain) which extends well beyond the trace itself; the generic
    detector would catch those, making the trace's effective bbox larger
    than just the drawn shape and shrinking the rendered subject in its
    panel relative to the original.

    Strategy: threshold pixels within `distance_threshold` RGB units of
    `theme::trace_coral` (#E8492E). The orange vector chain (#F5A024,
    distance ~134) and teal tip dot (#1A6B6E, distance ~180) are well
    outside this radius even at threshold=30.
    """
    arr = np.array(img.convert("RGB"))
    target = np.array(TRACE_CORAL, dtype=np.float32)
    diff = arr.astype(np.float32) - target
    distance = np.sqrt((diff * diff).sum(axis=2))
    mask = distance < distance_threshold
    ys, xs = np.where(mask)
    if xs.size == 0:
        # Fall back to whatever the image's own getbbox reports.
        return img.getbbox() or (0, 0, img.width, img.height)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _compute_start_rect_from_final(final_img: Image.Image) -> tuple[int, int, int, int]:
    """Bbox of the coral trace in `out/final.png` expressed as (x, y, w, h).
    This is the position the drawn subject occupies at transition frame 0."""
    bbox = detect_trace_bbox(final_img)
    return (bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1])


def detect_subject_bbox(img: Image.Image) -> tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) of the subject within the image.

    Strategy:
      1. If RGBA: use the alpha channel's bbox.
      2. Else: threshold against the cream background — any pixel that
         differs notably from cream is "subject."
      3. Fallback: full-image bbox.
    """
    # Prefer the alpha channel — but only if it actually carries a silhouette
    # (i.e., not fully-opaque). Many "RGBA" PNGs are just RGBA-encoded RGB
    # where alpha=255 everywhere; in that case fall through to color thresholding.
    if img.mode == "RGBA":
        alpha = img.split()[-1]
        arr_a = np.array(alpha)
        if arr_a.min() < 250:  # genuine alpha mask present
            bbox = alpha.getbbox()
            if bbox is not None:
                return bbox

    # Color-threshold against multiple plausible background colors. Many
    # source images have a dark border AND a light interior field around the
    # subject (e.g. a screencap with letterboxing). Detect both by sampling
    # corner patches AND a band 5-10% inside the border, then mark a pixel as
    # "subject" only if it differs from ALL detected background candidates AND
    # from the renderer's cream.
    rgb = np.array(img.convert("RGB"))
    h, w, _ = rgb.shape

    patch = max(8, min(h, w) // 100)
    inset = max(patch * 4, min(h, w) // 20)

    # Sample patches: 4 outer corners, 4 inner-band corners.
    sample_regions = [
        rgb[:patch, :patch],
        rgb[:patch, -patch:],
        rgb[-patch:, :patch],
        rgb[-patch:, -patch:],
        rgb[inset : inset + patch, inset : inset + patch],
        rgb[inset : inset + patch, -inset - patch : -inset],
        rgb[-inset - patch : -inset, inset : inset + patch],
        rgb[-inset - patch : -inset, -inset - patch : -inset],
    ]

    # Each region contributes ONE candidate bg color (its median).
    bg_candidates = [
        np.median(r.reshape(-1, 3), axis=0).astype(np.int16) for r in sample_regions if r.size > 0
    ]
    # Always include cream — that's the renderer's canvas.
    bg_candidates.append(np.array(BG_CREAM, dtype=np.int16))

    rgb_i = rgb.astype(np.int16)
    # Start with all pixels potentially "subject."
    mask = np.ones((h, w), dtype=bool)
    for bg in bg_candidates:
        diff = np.abs(rgb_i - bg).max(axis=-1)
        mask &= diff > 30  # exclude pixels that match THIS background

    if not mask.any():
        return (0, 0, img.width, img.height)

    # Morphological opening to suppress isolated 1-2px noise (halftone grain
    # dots, thin border lines). 3×3 erosion+dilation removes anything thinner
    # than 2px in either direction.
    try:
        from scipy.ndimage import binary_opening

        cleaned = binary_opening(mask, structure=np.ones((3, 3)))
    except ImportError:  # pragma: no cover — scipy is in pyproject already
        cleaned = mask

    if not cleaned.any():
        cleaned = mask  # fall back to the noisy mask rather than returning empty

    # Population-threshold rows/cols so any residual sparse noise can't anchor
    # the bbox at the edges.
    row_pop = cleaned.sum(axis=1)
    col_pop = cleaned.sum(axis=0)
    row_thresh = max(3, int(round(w * 0.01)))
    col_thresh = max(3, int(round(h * 0.01)))
    valid_rows = np.where(row_pop >= row_thresh)[0]
    valid_cols = np.where(col_pop >= col_thresh)[0]
    if valid_rows.size == 0 or valid_cols.size == 0:
        ys, xs = np.where(cleaned)
        return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return (
        int(valid_cols.min()),
        int(valid_rows.min()),
        int(valid_cols.max()) + 1,
        int(valid_rows.max()) + 1,
    )


# ---- panel composition -----------------------------------------------------
def _measure_subject_height(panel: Image.Image, is_render: bool) -> int:
    """Return the bbox height of the subject within an already-composed panel.
    Used by `compose_endcard` to log the measured heights so height-parity
    between the two panels can be verified after a build.
    """
    bbox = detect_trace_bbox(panel) if is_render else detect_subject_bbox(panel)
    return max(0, bbox[3] - bbox[1])


def _align_to_panel_with_bbox(
    img: Image.Image,
    panel_w: int,
    panel_h: int,
    target_fraction: float = 0.70,
    is_render: bool = False,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Same as `align_to_panel`, but ALSO returns the (x, y, w, h) of the
    subject within the resulting panel after scale+placement. The bbox is
    in panel-local coordinates (i.e., x is relative to the panel's left
    edge, not the global canvas).

    Used by the transition composer (CINEMA-09) so it can lerp the drawn
    subject from its full-canvas position into the right-panel target.
    """
    if is_render:
        bbox = detect_trace_bbox(img)
    else:
        bbox = detect_subject_bbox(img)
    bw = max(bbox[2] - bbox[0], 1)
    bh = max(bbox[3] - bbox[1], 1)
    target_h = panel_h * target_fraction
    scale_h = target_h / bh
    scale_w_max = (panel_w * 0.95) / bw
    scale = min(scale_h, scale_w_max)

    new_w = max(1, int(round(img.width * scale)))
    new_h = max(1, int(round(img.height * scale)))
    scaled = img.resize((new_w, new_h), Image.LANCZOS)

    bbox_cx_scaled = (bbox[0] + bbox[2]) / 2 * scale
    bbox_cy_scaled = (bbox[1] + bbox[3]) / 2 * scale

    panel = Image.new("RGB", (panel_w, panel_h), BG_CREAM)
    paste_x = int(round(panel_w / 2 - bbox_cx_scaled))
    paste_y = int(round(panel_h / 2 - bbox_cy_scaled))

    if scaled.mode == "RGBA":
        panel.paste(scaled, (paste_x, paste_y), scaled)
    else:
        panel.paste(scaled, (paste_x, paste_y))

    # Bbox in panel-local coordinates: subject bbox top-left in scaled image
    # space PLUS the paste offset, with size = scaled bbox.
    out_x = int(round(paste_x + bbox[0] * scale))
    out_y = int(round(paste_y + bbox[1] * scale))
    out_w = int(round(bw * scale))
    out_h = int(round(bh * scale))
    return panel, (out_x, out_y, out_w, out_h)


def align_to_panel(
    img: Image.Image,
    panel_w: int,
    panel_h: int,
    target_fraction: float = 0.70,
    is_render: bool = False,
) -> Image.Image:
    """Scale + place `img` onto a panel_w×panel_h cream canvas so its subject
    bbox HEIGHT equals ``target_fraction × panel_h`` and the bbox center lands
    at the panel center.

    Amendment v3 (height-parity): scaling is driven by HEIGHT alone (not
    ``min(target_w/bw, target_h/bh)``). Scaling by height guarantees that two
    panels' subjects have visually-equivalent vertical extent regardless of
    aspect ratio — the user's eye naturally compares heights for portrait-
    orientation subjects like Batman vs the rendered trace.

    Width-overflow guard: if a subject's bbox is wide enough that the
    height-driven scale would push its bbox width past ``0.95 × panel_w``,
    the scale is clamped down to fit. For Batman (portrait) and the
    rendered trace (square-ish), this clamp is inactive in practice; it
    only protects against future landscape inputs.

    `is_render`:
      * False (default): use generic alpha-or-color bbox (`detect_subject_bbox`).
        Right answer for original inputs (silhouette photos, line art).
      * True: use coral-trace-only bbox (`detect_trace_bbox`). Required for
        rendered Fourier frames so the epicycle apparatus doesn't inflate
        the perceived bbox and shrink the trace relative to the original.

    The original is expected to arrive with bg already removed (RGBA, transparent
    elsewhere). When that's the case its alpha mask drives the paste so the
    cream background of the panel shows through — no gray rectangle bleed.
    """
    return _align_to_panel_with_bbox(img, panel_w, panel_h, target_fraction, is_render)[0]


# ---- finish layer (port of src/render.rs::bake_grain + bake_vignette) -----
def bake_grain(width: int, height: int) -> Image.Image:
    """1×1 black dots at alpha=100 on a 4px grid; row offset breaks regularity.
    Identical algorithm to src/render.rs::bake_grain. White (Multiply identity)
    background.
    """
    arr = np.full((height, width, 4), [255, 255, 255, 255], dtype=np.uint8)
    for y in range(0, height, 4):
        row_offset = (y // 4) % 4
        xs = np.arange(row_offset, width, 4)
        # Black with alpha=100: when composited via Multiply on white→cream,
        # this attenuates that pixel proportionally.
        arr[y, xs, 0] = 0
        arr[y, xs, 1] = 0
        arr[y, xs, 2] = 0
        arr[y, xs, 3] = 100
    return Image.fromarray(arr, "RGBA")


def bake_vignette(width: int, height: int) -> Image.Image:
    """Radial gradient: WHITE at center → (bg_edge / bg_cream)·255 at 0.75 of
    the smaller half-extent (matches render.rs math). Multiply identity is
    white at center; corners darken toward bg_edge. Mirrors render.rs::bake_vignette.
    """
    cx, cy = width / 2.0, height / 2.0
    # Stop ratio per render.rs: edge_color / cream_color, channel-wise.
    edge_stop = tuple(min(255, int(round((BG_EDGE[i] / BG_CREAM[i]) * 255.0))) for i in range(3))
    # Use min(width,height) so non-square canvases still vignette correctly;
    # for our 1080x1080 case this is identical to render.rs.
    radius_max = min(width, height) * 0.75

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    t = np.clip(rr / radius_max, 0.0, 1.0)  # 0 at center, 1 past 0.75 radius

    # Interpolate channel-wise from white(255) to edge_stop, with SpreadMode::Pad.
    out = np.empty((height, width, 4), dtype=np.uint8)
    for i in range(3):
        out[..., i] = (255.0 + (edge_stop[i] - 255.0) * t).astype(np.uint8)
    out[..., 3] = 255
    return Image.fromarray(out, "RGBA")


def apply_finish(canvas: Image.Image) -> Image.Image:
    """Apply vignette + grain via Multiply blend, returning a new RGB image.
    Order matches render.rs: vignette first, then grain on top.
    """
    w, h = canvas.size
    base = canvas.convert("RGBA")
    vign = bake_vignette(w, h)
    grain = bake_grain(w, h)

    # Multiply blend: pillow's ImageChops.multiply works on equal-size, equal-mode images.
    # We want canvas × vignette × grain, channel-wise.
    base_rgb = base.convert("RGB")
    vign_rgb = vign.convert("RGB")

    step1 = ImageChops.multiply(base_rgb, vign_rgb)
    # Grain alpha is encoded as a 4th channel in our generator; flatten it
    # against white so Multiply picks up the right intensity.
    grain_flat = Image.alpha_composite(
        Image.new("RGBA", (w, h), (255, 255, 255, 255)), grain
    ).convert("RGB")
    step2 = ImageChops.multiply(step1, grain_flat)
    return step2


# ---- end-card composition --------------------------------------------------
def compose_endcard(
    original: Image.Image,
    render: Image.Image,
    canvas_w: int = 1080,
    canvas_h: int = 1080,
    target_fraction: float = 0.70,
) -> Image.Image:
    """Build the full-opacity end-card.

    Layout: two panels of width canvas_w/2, full canvas_h. Subject in each
    occupies target_fraction of its panel and is centered. Finish layer
    (grain+vignette) applied AFTER subject paste so it tints both subjects
    consistently. Labels + coral accent + divider drawn AFTER the finish so
    they remain crisp / unaffected by the multiply blend.

    `original` SHOULD be passed pre-bg-removed (RGBA with transparent bg).
    The `main()` entry point handles this via `remove_background`. For
    test/library callers that pass arbitrary inputs, the existing color-
    threshold detector still produces a sensible bbox.
    """
    panel_w = canvas_w // 2
    panel_h = canvas_h

    left = align_to_panel(original, panel_w, panel_h, target_fraction, is_render=False)
    right = align_to_panel(render, panel_w, panel_h, target_fraction, is_render=True)

    # Log measured subject bbox heights in each composed panel so post-build
    # inspection can confirm equality. Height scaling guarantees these match
    # within rounding (≤1 px).
    left_bh = _measure_subject_height(left, is_render=False)
    right_bh = _measure_subject_height(right, is_render=True)
    print(f"end_card: subject heights: left={left_bh}px right={right_bh}px")

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG_CREAM)
    canvas.paste(left, (0, 0))
    canvas.paste(right, (panel_w, 0))

    # Apply finish layer (grain + vignette) to the bare composition.
    finished = apply_finish(canvas)

    # Now overlay typography, divider, accent — these sit ABOVE the finish so
    # the labels stay legible and the coral accent stays vivid.
    font = load_label_font()
    overlay = _draw_chrome(canvas_w, canvas_h, font, alpha=1.0)
    out = Image.alpha_composite(finished.convert("RGBA"), overlay).convert("RGB")
    return out


def _draw_chrome(
    canvas_w: int,
    canvas_h: int,
    font: ImageFont.FreeTypeFont,
    alpha: float = 1.0,
) -> Image.Image:
    """Return an RGBA overlay of (divider + labels + coral underlines) sized
    canvas_w × canvas_h. `alpha` ∈ [0, 1] scales the opacity of all chrome
    elements uniformly. Used by both `compose_endcard` (alpha=1.0) and
    `compose_transition_frame` (alpha=chrome_alpha, time-varying).
    """
    overlay = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    if alpha <= 0.0:
        return overlay
    draw = ImageDraw.Draw(overlay)
    panel_w = canvas_w // 2
    div_x = canvas_w // 2
    div_alpha = int(round(EPICYCLE_OUTLINE_ALPHA * alpha))
    draw.line(
        [(div_x, 80), (div_x, canvas_h - 80)],
        fill=(*EPICYCLE_OUTLINE_RGB, div_alpha),
        width=1,
    )
    label_left = "Original"
    label_right = "Reconstruction"
    label_x_left, label_x_right, label_y = 40, panel_w + 40, 40
    label_a = int(round(255 * alpha))
    draw.text((label_x_left, label_y), label_left, fill=(*LABEL_GRAY, label_a), font=font)
    draw.text((label_x_right, label_y), label_right, fill=(*LABEL_GRAY, label_a), font=font)

    def accent_for(text: str, x: int, y: int) -> None:
        tb = draw.textbbox((x, y), text, font=font)
        text_left, _, text_right, text_bottom = tb
        text_w = max(1, text_right - text_left)
        accent_w = int(round(text_w * 0.60))
        accent_y = text_bottom + 4
        draw.rectangle(
            [(text_left, accent_y), (text_left + accent_w, accent_y + 1)],
            fill=(*TRACE_CORAL, label_a),
        )

    accent_for(label_left, label_x_left, label_y)
    accent_for(label_right, label_x_right, label_y)
    return overlay


def compose_transition_frame(
    frame_idx: int,
    *,
    original_rgba: Image.Image,
    final_img: Image.Image,
    start_rect: tuple[int, int, int, int],
    target_right_rect: tuple[int, int, int, int],
    target_left_rect: tuple[int, int, int, int],
    label_font: ImageFont.FreeTypeFont,
    canvas_w: int = 1080,
    canvas_h: int = 1080,
    transition_frames: int = 30,
) -> Image.Image:
    """Compose one frame of the CINEMA-09 slide+materialize transition.

    For frame_idx in [0, transition_frames - 1]:
      * Drawn subject (cropped from `final_img` by trace bbox) slides + scales
        from `start_rect` to `target_right_rect` via cubic ease-in-out, full
        opacity throughout.
      * Original subject (`original_rgba`, bg-removed) materializes into
        `target_left_rect` with a 0.20 delay, alpha fade, and 1.05→1.0 scale
        settle.
      * Chrome (divider, labels, coral underlines) crossfades in over the last
        0.5 of the transition.
      * Finish layer (grain + vignette via Multiply) applied identically to the
        static composition.
    """
    assert 0 <= frame_idx < transition_frames, f"frame {frame_idx} out of range"
    t_trans = frame_idx / max(1, transition_frames - 1)
    ease = cubic_in_out(t_trans)

    DELAY = 0.20
    if t_trans < DELAY:
        alpha_orig = 0.0
        scale_settle = 1.05
    else:
        local = (t_trans - DELAY) / (1.0 - DELAY)
        eased_local = cubic_in_out(local)
        alpha_orig = eased_local
        scale_settle = 1.05 - 0.05 * eased_local

    chrome_alpha = cubic_in_out(max(0.0, (t_trans - 0.5) * 2.0))
    drawn_rect = lerp_rect(start_rect, target_right_rect, ease)

    # Layer 1: cream background.
    canvas = Image.new("RGB", (canvas_w, canvas_h), BG_CREAM)

    # Layer 2: original (materializing into left panel).
    if alpha_orig > 0.0:
        orig_bbox = original_rgba.split()[-1].getbbox() or (
            0,
            0,
            original_rgba.width,
            original_rgba.height,
        )
        orig_crop = original_rgba.crop(orig_bbox)
        base_w, base_h = target_left_rect[2], target_left_rect[3]
        settled_w = max(1, int(round(base_w * scale_settle)))
        settled_h = max(1, int(round(base_h * scale_settle)))
        settled = orig_crop.resize((settled_w, settled_h), Image.LANCZOS)
        center_x = target_left_rect[0] + base_w // 2
        center_y = target_left_rect[1] + base_h // 2
        paste_x = center_x - settled_w // 2
        paste_y = center_y - settled_h // 2
        if alpha_orig < 1.0:
            r, g, b, a = settled.split()
            a = a.point(lambda v: int(v * alpha_orig))
            settled = Image.merge("RGBA", (r, g, b, a))
        rgba_canvas = canvas.convert("RGBA")
        rgba_canvas.paste(settled, (paste_x, paste_y), settled)
        canvas = rgba_canvas.convert("RGB")

    # Layer 3: drawn subject (sliding from start_rect → target_right_rect).
    trace_bbox = detect_trace_bbox(final_img)
    trace_crop = final_img.crop(trace_bbox)
    dw, dh = max(1, drawn_rect[2]), max(1, drawn_rect[3])
    drawn = trace_crop.resize((dw, dh), Image.LANCZOS)
    # Build a soft alpha mask so cream pixels in the crop don't overpaint the
    # materializing original behind it. diff > 30 ⇒ opaque, diff < 10 ⇒
    # transparent, AA ramp in [10, 30].
    crop_arr = np.array(drawn.convert("RGB")).astype(np.int16)
    cream = np.array(BG_CREAM, dtype=np.int16)
    diff = np.abs(crop_arr - cream).max(axis=-1)
    alpha_map = np.clip((diff - 10) * (255.0 / 20.0), 0, 255).astype(np.uint8)
    drawn_rgba = Image.fromarray(
        np.dstack([np.array(drawn.convert("RGB")), alpha_map]), "RGBA"
    )
    rgba_canvas = canvas.convert("RGBA")
    rgba_canvas.paste(drawn_rgba, (drawn_rect[0], drawn_rect[1]), drawn_rgba)
    canvas = rgba_canvas.convert("RGB")

    # Layer 4: finish (vignette + grain).
    finished = apply_finish(canvas)

    # Layer 5: chrome at chrome_alpha.
    overlay = _draw_chrome(canvas_w, canvas_h, label_font, alpha=chrome_alpha)
    out = Image.alpha_composite(finished.convert("RGBA"), overlay).convert("RGB")
    return out


def cubic_in_out(t: float) -> float:
    """Symmetric cubic ease-in-out: slow→fast→slow. Returns 0 at t=0, 0.5
    at t=0.5, 1 at t=1. Used by the end-card composition-reveal transition
    (CINEMA-09) per 05-07-RESEARCH.md."""
    if t < 0.5:
        return 4.0 * t * t * t
    p = 2.0 * t - 2.0
    return 0.5 * p * p * p + 1.0


def lerp_rect(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    t: float,
) -> tuple[int, int, int, int]:
    """Per-channel int-rounded linear interpolation of two (x, y, w, h) rects."""
    return tuple(int(round(av + (bv - av) * t)) for av, bv in zip(a, b))  # type: ignore[return-value]


def cubic_ease_in(t: float) -> float:
    """Cubic ease-in: starts slow, ends quick. Matches the plan's locked curve.
    Spec: alpha = 1 - (1 - t)^3 — that's actually cubic ease-out by some naming
    conventions, which is what we want: "ease IN to full opacity" — fast rise
    near the end so the card snaps into place after the slow start.
    """
    return 1.0 - (1.0 - t) ** 3


def emit_frames(
    endcard: Image.Image,
    out_dir: Path,
    frames: int,
    fade_frames: int,
    *,
    original_rgba: Image.Image | None = None,
    final_img: Image.Image | None = None,
    start_rect: tuple[int, int, int, int] | None = None,
    target_right_rect: tuple[int, int, int, int] | None = None,
    target_left_rect: tuple[int, int, int, int] | None = None,
    label_font: ImageFont.FreeTypeFont | None = None,
    transition_frames: int = 30,
) -> None:
    """Emit `frames` PNGs into `out_dir`.

    Animated path (CINEMA-09): if all of `original_rgba`, `final_img`,
    `start_rect`, `target_right_rect`, `target_left_rect`, `label_font` are
    provided and `frames > transition_frames`, the first `transition_frames`
    frames render via `compose_transition_frame` (slide+materialize) and the
    remainder are the static `endcard`.

    Legacy path: otherwise, cubic-ease alpha fade from cream→endcard over the
    first `fade_frames`, then static hold. Preserves backward-compat for
    library/test callers that don't pass the animation kwargs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    can_animate = (
        all(
            x is not None
            for x in (
                original_rgba,
                final_img,
                start_rect,
                target_right_rect,
                target_left_rect,
                label_font,
            )
        )
        and frames > transition_frames
    )

    if not can_animate:
        cream_bg = Image.new("RGB", endcard.size, BG_CREAM)
        cream_finished = apply_finish(cream_bg)
        for i in range(frames):
            if fade_frames > 0 and i < fade_frames:
                local = (i + 1) / fade_frames
                alpha = cubic_ease_in(local)
            else:
                alpha = 1.0
            blended = endcard if alpha >= 1.0 else Image.blend(cream_finished, endcard, alpha)
            blended.save(out_dir / f"endcard_{i:04d}.png", optimize=False)
        return

    # Animated path.
    for i in range(frames):
        if i < transition_frames:
            img = compose_transition_frame(
                i,
                original_rgba=original_rgba,
                final_img=final_img,
                start_rect=start_rect,
                target_right_rect=target_right_rect,
                target_left_rect=target_left_rect,
                label_font=label_font,
                canvas_w=endcard.width,
                canvas_h=endcard.height,
                transition_frames=transition_frames,
            )
        else:
            img = endcard
        img.save(out_dir / f"endcard_{i:04d}.png", optimize=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compose Fourier-Drawing end-card frames.")
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--render", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--fade-frames", type=int, default=15)
    parser.add_argument("--canvas-width", type=int, default=1080)
    parser.add_argument("--canvas-height", type=int, default=1080)
    parser.add_argument("--target-fraction", type=float, default=0.70)
    args = parser.parse_args()

    if not args.original.exists():
        raise SystemExit(f"--original not found: {args.original}")
    if not args.render.exists():
        raise SystemExit(f"--render not found: {args.render}")

    # CINEMA-09 hot-patch: prefer the clean (pre-finish) trace canvas if
    # available. The Rust renderer saves out/final-clean.png alongside
    # out/final.png on the last frame; using the clean version avoids the
    # double-finish bbox halo. PIL's finish layer is applied to the clean
    # source ONCE — uniformly across the canvas — instead of being layered
    # on top of the Rust-baked finish inside the trace bbox. Fall back to
    # the finished render if the clean version is missing.
    clean_render = args.render.with_name("final-clean.png")
    if clean_render.exists() and clean_render != args.render:
        print(f"end_card: using clean trace source {clean_render}", flush=True)
        args.render = clean_render

    # Strip the input's background so Batman floats on the cream panel — no
    # gray-rectangle bleed. Cached at /tmp/ keyed by absolute path md5.
    try:
        original = remove_background(args.original)
    except Exception as e:
        # Don't fail the encode if rembg can't load — fall back to raw input.
        print(f"end_card: rembg unavailable ({e}); falling back to raw original")
        original = Image.open(args.original)
    render = Image.open(args.render)

    endcard = compose_endcard(
        original,
        render,
        canvas_w=args.canvas_width,
        canvas_h=args.canvas_height,
        target_fraction=args.target_fraction,
    )

    # Compute animation rects (CINEMA-09): start = trace bbox in final.png;
    # targets = subject bboxes after align_to_panel placement.
    final_img = render
    start_rect = _compute_start_rect_from_final(final_img)
    panel_w = args.canvas_width // 2
    panel_h = args.canvas_height
    original_rgba = original if original.mode == "RGBA" else original.convert("RGBA")
    _, right_bbox = _align_to_panel_with_bbox(
        final_img, panel_w, panel_h, args.target_fraction, is_render=True
    )
    target_right_rect = (right_bbox[0] + panel_w, right_bbox[1], right_bbox[2], right_bbox[3])
    _, left_bbox = _align_to_panel_with_bbox(
        original_rgba, panel_w, panel_h, args.target_fraction, is_render=False
    )
    target_left_rect = left_bbox  # left panel is already in canvas coords (x offset 0)
    label_font = load_label_font()

    if args.fade_frames != 15:
        print(
            f"end_card: --fade-frames={args.fade_frames} ignored in animated mode; "
            "using transition_frames=30 (CINEMA-09)"
        )

    emit_frames(
        endcard,
        args.out,
        args.frames,
        args.fade_frames,
        original_rgba=original_rgba,
        final_img=final_img,
        start_rect=start_rect,
        target_right_rect=target_right_rect,
        target_left_rect=target_left_rect,
        label_font=label_font,
    )
    print(f"end_card: emitted {args.frames} frames to {args.out}")
    # Also expose a convenience static at out/endcard_static.png if frames==1.
    if args.frames == 1:
        endcard.save(args.out / "endcard_static.png")


if __name__ == "__main__":
    main()
