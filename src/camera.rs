//! Affine camera for the multi-frame render. Bakes camera in user-space
//! coords (world_to_pixel) so strokes stay constant in pixel space during
//! zoom — RESEARCH Pitfall A.
//!
//! CINEMA-08 (plan 05-06): the dynamic per-circle / per-frame camera
//! machinery from CINEMA-07 has been deleted. The camera is now STATIC at
//! the full-apparatus AABB pose (`precompute_end_camera`) for both Linear
//! and Staged modes — no motion at all during emergence or trace. The
//! `Camera` struct + `precompute_start_camera` are retained for backward
//! compatibility with the start→end ease used in the (currently unused)
//! intro animation, but `render_animation` no longer interpolates between
//! poses.
use num_complex::Complex64;

/// Cubic ease-out: f(t) = 1 - (1 - t)^3, clamped to [0, 1].
#[inline]
pub fn cubic_ease_out(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    1.0 - (1.0 - u).powi(3)
}

#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub center_start: (f64, f64),
    pub scale_start: f64,
    pub center_end: (f64, f64),
    pub scale_end: f64,
    pub ease_duration_s: f64,
}

impl Camera {
    /// Map unit-circle world coords (y-up) to pixel coords (y-down) at a
    /// given animation time. After ease_duration_s the camera is frozen.
    #[inline]
    pub fn world_to_pixel(&self, t_anim_s: f64, ux: f64, uy: f64, width: u32) -> (f32, f32) {
        let u = (t_anim_s / self.ease_duration_s).clamp(0.0, 1.0);
        let e = cubic_ease_out(u);
        let scale = self.scale_start + e * (self.scale_end - self.scale_start);
        let cx = self.center_start.0 + e * (self.center_end.0 - self.center_start.0);
        let cy = self.center_start.1 + e * (self.center_end.1 - self.center_start.1);
        let w = width as f64;
        let px = (w * 0.5 + (ux - cx) * scale) as f32;
        let py = (w * 0.5 - (uy - cy) * scale) as f32; // y-flip; matches Phase 1 unit_to_pixel
        (px, py)
    }
}

/// AABB of the closed Fourier curve, sampled densely in one rotation.
/// Returns ((center_x, center_y), scale) such that
/// `extent * scale == width * CAMERA_PADDING_FACTOR` — i.e. fits curve into
/// `CAMERA_PADDING_FACTOR` of the canvas with the remainder split as margin.
pub fn precompute_end_camera(coeffs: &[(i64, Complex64)], width: u32) -> ((f64, f64), f64) {
    const ROTATION_SAMPLES: usize = 4096;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..=ROTATION_SAMPLES {
        let t = i as f64 / ROTATION_SAMPLES as f64;
        let p = crate::dft::evaluate_at(coeffs, t);
        if p.re < min_x {
            min_x = p.re;
        }
        if p.re > max_x {
            max_x = p.re;
        }
        if p.im < min_y {
            min_y = p.im;
        }
        if p.im > max_y {
            max_y = p.im;
        }
    }
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let extent = (max_x - min_x).max(max_y - min_y).max(1e-9);
    let scale = (width as f64) * crate::theme::CAMERA_PADDING_FACTOR / extent;
    ((cx, cy), scale)
}

/// Start pose: frame the largest epicycle at ~80% of canvas, centered on the
/// chain anchor. coeffs are amplitude-sorted descending; coeffs[0] is the
/// largest. If k0 == 0 (DC offset), center on c0; otherwise on origin.
pub fn precompute_start_camera(coeffs: &[(i64, Complex64)], width: u32) -> ((f64, f64), f64) {
    if coeffs.is_empty() {
        return ((0.0, 0.0), (width as f64) * 0.4);
    }
    let (k0, c0) = coeffs[0];
    let center = if k0 == 0 { (c0.re, c0.im) } else { (0.0, 0.0) };
    // Largest *rotating* radius — if coeffs[0] is DC, fall through to coeffs[1].
    let radius = if k0 == 0 {
        coeffs.get(1).map(|(_, c)| c.norm()).unwrap_or(1.0)
    } else {
        c0.norm()
    }
    .max(1e-9);
    let scale = (width as f64) * 0.4 / radius;
    (center, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ease_out_endpoints() {
        assert!((cubic_ease_out(0.0) - 0.0).abs() < 1e-12);
        assert!((cubic_ease_out(1.0) - 1.0).abs() < 1e-12);
        assert!((cubic_ease_out(0.5) - 0.875).abs() < 1e-12);
    }

    #[test]
    fn camera_freezes_after_ease_duration() {
        let cam = Camera {
            center_start: (0.0, 0.0),
            scale_start: 100.0,
            center_end: (1.0, 1.0),
            scale_end: 200.0,
            ease_duration_s: 2.5,
        };
        let a = cam.world_to_pixel(2.5, 0.0, 0.0, 1080);
        let b = cam.world_to_pixel(35.0, 0.0, 0.0, 1080);
        assert_eq!(a, b);
    }

    #[test]
    fn end_camera_aabb_single_circle() {
        // Single epicycle radius=0.5 -> closed circle, extent=1.0
        let coeffs = vec![(1i64, Complex64::new(0.5, 0.0))];
        let ((cx, cy), scale) = precompute_end_camera(&coeffs, 1080);
        assert!(cx.abs() < 1e-6);
        assert!(cy.abs() < 1e-6);
        let expected = 1080.0 * crate::theme::CAMERA_PADDING_FACTOR / 1.0;
        assert!(
            (scale - expected).abs() < 1.0,
            "scale {} vs expected {}",
            scale,
            expected
        );
    }

    #[test]
    fn end_camera_keeps_extent_within_padding_target() {
        let coeffs = vec![
            (1i64, Complex64::new(0.4, 0.0)),
            (-1i64, Complex64::new(0.0, 0.3)),
            (3i64, Complex64::new(0.05, 0.05)),
        ];
        let width = 1080u32;
        let (_center, scale) = precompute_end_camera(&coeffs, width);
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..=4096 {
            let t = i as f64 / 4096.0;
            let p = crate::dft::evaluate_at(&coeffs, t);
            min_x = min_x.min(p.re);
            max_x = max_x.max(p.re);
            min_y = min_y.min(p.im);
            max_y = max_y.max(p.im);
        }
        let extent = (max_x - min_x).max(max_y - min_y);
        let pixels = extent * scale;
        let target = (width as f64) * crate::theme::CAMERA_PADDING_FACTOR;
        assert!((pixels - target).abs() < 1.0);
        assert!(pixels < width as f64);
    }
}
