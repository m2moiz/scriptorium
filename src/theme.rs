//! Locked Phase 2 palette from .planning/sketches/MANIFEST.md.
//! Phase 1 only consumes `bg_cream` (stub render). Other accessors exist
//! so Phase 2 trail-fade work needs no theme.rs edits.
//!
//! Note: tiny-skia 0.12's `Color::from_rgba8` is NOT `const` (resolves
//! plan assumption A2 in the negative). We expose the palette as
//! zero-arg `#[inline]` fns rather than `const` items per the plan's
//! documented fallback. Compiler inlines, so zero runtime cost.
use tiny_skia::Color;

#[inline]
pub fn bg_cream() -> Color {
    Color::from_rgba8(0xF8, 0xEF, 0xD8, 0xFF)
}

#[inline]
pub fn bg_edge() -> Color {
    Color::from_rgba8(0xF0, 0xE2, 0xBE, 0xFF)
}

#[inline]
pub fn trace_coral() -> Color {
    Color::from_rgba8(0xE8, 0x49, 0x2E, 0xFF)
}

#[inline]
pub fn vector_orange() -> Color {
    Color::from_rgba8(0xF5, 0xA0, 0x24, 0xFF)
}

#[inline]
pub fn tip_teal() -> Color {
    Color::from_rgba8(0x1A, 0x6B, 0x6E, 0xFF)
}

#[inline]
pub fn ghost_coral_alpha() -> Color {
    Color::from_rgba8(0xE8, 0x49, 0x2E, 0x33)
}

/// Per-frame fade-rect alpha. Phase 2 will use this for trail decay.
/// 12/255 ≈ ~3.5s half-life at 30fps. Below 6 -> banding (8-bit channel
/// can't represent fine fractions of small alphas). See PITFALLS Pitfall 4.
pub const FADE_ALPHA: u8 = 12;

/// Coral trace stroke width in pixels at 1080² canvas. RESEARCH §7 Risk 5.
pub const TRACE_STROKE_PX: f32 = 2.0;

/// Vector chain stroke width in pixels at 1080² canvas. Uniform per CONTEXT.
pub const VECTOR_STROKE_PX: f32 = 1.5;

/// End-pose camera fits the trace AABB into this fraction of the canvas.
/// 0.70 leaves 15% margin per side — enough room for the largest epicycle
/// (radius ≈ |c_1| ≈ 0.81 of the trace half-extent for square.csv) to swing
/// off-center without clipping the canvas border. The trace itself thus
/// fills 70% of the canvas; the swarm extends past it but stays on screen.
/// Previous values 0.85 / 0.952 sized to the trace alone and clipped the
/// big circle whenever the chain pushed it toward an edge.
pub const CAMERA_PADDING_FACTOR: f64 = 0.70;

/// Warm-gray big-circle outline color. Switched from `trace_coral` so the
/// epicycle apparatus is visually distinct from the coral pen-trace — same hue
/// made the line and the circles fight for attention on dense subjects (e.g.,
/// signatures, portraits). Alpha 0xA0 (~63%) keeps the structure visible while
/// letting the trace sit on top.
#[inline]
pub fn epicycle_outline() -> Color {
    Color::from_rgba8(0x55, 0x55, 0x55, 0xA0)
}

/// Warm-gray ghost circles for k in [cutoff, 200). Same hue as
/// `epicycle_outline()` but at ~9% opacity so the swarm recedes into a soft
/// halo instead of competing with the trace.
#[inline]
pub fn ghost_circle_alpha() -> Color {
    Color::from_rgba8(0x55, 0x55, 0x55, 24)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_stroke_is_two() {
        assert!((TRACE_STROKE_PX - 2.0).abs() < f32::EPSILON);
    }

    #[test]
    fn vector_stroke_is_one_point_five() {
        assert!((VECTOR_STROKE_PX - 1.5).abs() < f32::EPSILON);
    }

    #[test]
    fn ghost_circle_alpha_is_warm_gray_at_low_opacity() {
        let c = ghost_circle_alpha().to_color_u8();
        assert_eq!(c.red(), 0x55);
        assert_eq!(c.green(), 0x55);
        assert_eq!(c.blue(), 0x55);
        assert_eq!(c.alpha(), 24);
    }

    #[test]
    fn epicycle_outline_is_warm_gray_at_mid_opacity() {
        let c = epicycle_outline().to_color_u8();
        assert_eq!(c.red(), 0x55);
        assert_eq!(c.green(), 0x55);
        assert_eq!(c.blue(), 0x55);
        assert_eq!(c.alpha(), 0xA0);
    }

    #[test]
    fn fade_alpha_is_twelve() {
        assert_eq!(FADE_ALPHA, 12);
    }
}
