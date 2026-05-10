//! tiny-skia render — single-frame (Phase 1) + multi-frame animation (Phase 2).
//!
//! Phase 2 plan 02-02 wires the per-frame fade-rect trail (BG_CREAM @ alpha=12,
//! BlendMode::SourceOver), the vector chain past --circle-cutoff, ghost circles
//! in the band [cutoff, 200), and the teal active-tip dot. Pitfall 4 (premultiplied
//! alpha) is mitigated by NEVER touching `Pixmap::data_mut` and NEVER refilling
//! with `Color::TRANSPARENT` — the fade is a normal SourceOver composite.
//!
//! CINEMA-08 (plan 05-06): Staged-mode renders use a STATIC camera pose
//! (`precompute_end_camera`) throughout emergence and trace. Coefficients are
//! introduced in 4 perceptual tiers (Hero/Feature/Detail/Dust) keyed by
//! index, with per-tier emergence treatment, stroke widths, and opacity
//! multipliers. Linear mode is unchanged from Phase 4 (byte-identical
//! frame_0525.png and frame_1049.png MD5s).
use anyhow::{Context, Result, anyhow};
use num_complex::Complex64;
use std::f64::consts::TAU;
use std::path::Path;
use tiny_skia::{
    BlendMode, Color, FillRule, GradientStop, LineCap, LineJoin, Paint, PathBuilder, Pixmap,
    PixmapPaint, Point, RadialGradient, Rect, SpreadMode, Stroke, Transform,
};

use crate::camera::{self, Camera, precompute_end_camera, precompute_start_camera};
use crate::pacing::{self, PacingMode};
use crate::theme;

/// Number of samples used to evaluate the inverse-DFT into a stroke path.
/// 1024 is enough for visually-smooth circles + squares at 1080². Phase 2
/// will likely move this onto cli::Config so animation frames can vary it.
const STROKE_SAMPLES: usize = 1024;

/// Hard secondary cutoff: past this many epicycles, ghost circles are suppressed
/// entirely to prevent haze accumulation at full N=2048 (CONTEXT decision).
const GHOST_HARD_CAP: usize = 200;

/// Active drawing tip dot radius in pixels (NOT camera-scaled — pixel space).
const TIP_DOT_PX: f32 = 4.0;

/// CINEMA-07: number of segments used to approximate a stroke-in arc for the
/// per-circle emergence animation. 64 gives smooth visuals at 1080² without
/// noticeable cost.
const ARC_SAMPLES: usize = 64;

/// CINEMA-07: build a polyline path approximating an arc on the circle of
/// radius `radius_px` centered at `(cx, cy)`, starting at angle 0 (along +x)
/// and sweeping CCW to `end_angle_rad`. Returns None for degenerate inputs.
fn build_arc_path(cx: f32, cy: f32, radius_px: f32, end_angle_rad: f64) -> Option<tiny_skia::Path> {
    if radius_px < 0.5 || end_angle_rad <= 0.0 {
        return None;
    }
    let mut pb = PathBuilder::new();
    let r = radius_px as f64;
    for i in 0..=ARC_SAMPLES {
        let local = i as f64 / ARC_SAMPLES as f64;
        let theta = end_angle_rad * local;
        let px = cx as f64 + r * theta.cos();
        let py = cy as f64 + r * theta.sin();
        if i == 0 {
            pb.move_to(px as f32, py as f32);
        } else {
            pb.line_to(px as f32, py as f32);
        }
    }
    pb.finish()
}

/// Number of stroke segments to render at a given t_phase.
/// At t_phase=0 → 0 segments (no trace); at t_phase=1 → STROKE_SAMPLES (closed).
#[inline]
fn trace_segment_count(t_phase: f64) -> usize {
    let n = (STROKE_SAMPLES as f64 * t_phase.clamp(0.0, 1.0)).ceil() as usize;
    n.min(STROKE_SAMPLES)
}

/// Walk the epicycle chain partial sums at phase t in [0, 1).
/// Returns Vec of length coeffs.len()+1: heads[0] = chain anchor (origin),
/// heads[k+1] = tip after adding coeffs[k]. The last head equals
/// `dft::evaluate_at(coeffs, t_phase)`.
fn chain_heads(coeffs: &[(i64, Complex64)], t_phase: f64) -> Vec<Complex64> {
    let mut heads = Vec::with_capacity(coeffs.len() + 1);
    let mut head = Complex64::new(0.0, 0.0);
    heads.push(head);
    for &(k, c) in coeffs {
        let phase = TAU * (k as f64) * t_phase;
        head += c * Complex64::from_polar(1.0, phase);
        heads.push(head);
    }
    heads
}

pub fn render_single_frame(
    coeffs: &[(i64, Complex64)],
    cfg: &crate::cli::Config,
) -> Result<Pixmap> {
    let mut pixmap = Pixmap::new(cfg.width, cfg.width)
        .ok_or_else(|| anyhow!("Pixmap alloc failed at {}x{}", cfg.width, cfg.width))?;
    pixmap.fill(theme::bg_cream());

    if coeffs.is_empty() {
        return Ok(pixmap);
    }

    let take = coeffs.len().min(cfg.n_coeffs);
    let active = &coeffs[..take];

    let mut pb = PathBuilder::new();
    for i in 0..=STROKE_SAMPLES {
        let t = i as f64 / STROKE_SAMPLES as f64;
        let p = crate::dft::evaluate_at(active, t);
        let (px, py) = unit_to_pixel(p.re, p.im, cfg.width);
        if i == 0 {
            pb.move_to(px, py);
        } else {
            pb.line_to(px, py);
        }
    }
    let path = pb
        .finish()
        .ok_or_else(|| anyhow!("PathBuilder produced empty path"))?;

    let mut paint = Paint::default();
    let trace = theme::trace_coral().to_color_u8();
    paint.set_color_rgba8(trace.red(), trace.green(), trace.blue(), trace.alpha());
    paint.anti_alias = true;

    let stroke = Stroke {
        width: theme::TRACE_STROKE_PX,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };

    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);

    Ok(pixmap)
}

/// Per-frame output filename: frame_NNNN.png in output_dir.
fn frame_path(output_dir: &Path, frame_idx: u32) -> std::path::PathBuf {
    output_dir.join(format!("frame_{:04}.png", frame_idx))
}

/// Pre-bake a radial vignette pixmap once at scene-init.
fn bake_vignette(width: u32) -> Result<Pixmap> {
    let mut pm = Pixmap::new(width, width).ok_or_else(|| anyhow!("vignette pixmap alloc"))?;
    let w = width as f32;
    let center = Point::from_xy(w * 0.5, w * 0.5);
    let cream = theme::bg_cream().to_color_u8();
    let edge = theme::bg_edge().to_color_u8();
    let edge_stop = Color::from_rgba8(
        ((edge.red() as f32 / cream.red() as f32) * 255.0)
            .round()
            .min(255.0) as u8,
        ((edge.green() as f32 / cream.green() as f32) * 255.0)
            .round()
            .min(255.0) as u8,
        ((edge.blue() as f32 / cream.blue() as f32) * 255.0)
            .round()
            .min(255.0) as u8,
        0xFF,
    );
    let shader = RadialGradient::new(
        center,
        0.0,
        center,
        w * 0.75,
        vec![
            GradientStop::new(0.0, Color::WHITE),
            GradientStop::new(1.0, edge_stop),
        ],
        SpreadMode::Pad,
        Transform::identity(),
    )
    .ok_or_else(|| anyhow!("vignette shader build failed"))?;
    let paint = Paint {
        shader,
        anti_alias: true,
        ..Paint::default()
    };
    let rect = Rect::from_xywh(0.0, 0.0, w, w).ok_or_else(|| anyhow!("vignette rect"))?;
    pm.fill_rect(rect, &paint, Transform::identity(), None);
    Ok(pm)
}

/// Pre-bake a halftone grain pixmap once at scene-init.
fn bake_grain(width: u32) -> Result<Pixmap> {
    let mut pm = Pixmap::new(width, width).ok_or_else(|| anyhow!("grain pixmap alloc"))?;
    pm.fill(Color::WHITE);
    let mut paint = Paint::default();
    paint.set_color_rgba8(0, 0, 0, 100);
    paint.anti_alias = false;
    let mut y: u32 = 0;
    while y < width {
        let row_offset = (y / 4) % 4;
        let mut x: u32 = row_offset;
        while x < width {
            if let Some(rect) = Rect::from_xywh(x as f32, y as f32, 1.0, 1.0) {
                pm.fill_rect(rect, &paint, Transform::identity(), None);
            }
            x += 4;
        }
        y += 4;
    }
    Ok(pm)
}

/// Tip-glow stack: 3 alpha-decaying coral discs drawn UNDER the teal tip.
fn draw_tip_glow(pixmap: &mut Pixmap, x: f32, y: f32, apparatus_alpha: f64) {
    if apparatus_alpha <= 0.0 {
        return;
    }
    let radii: [f32; 3] = [12.0, 7.0, 4.0];
    let alphas: [u8; 3] = [25, 50, 90];
    for (r, a) in radii.iter().zip(alphas.iter()) {
        let mut paint = Paint::default();
        let coral = theme::trace_coral().to_color_u8();
        let faded = (*a as f64 * apparatus_alpha).round().clamp(0.0, 255.0) as u8;
        paint.set_color_rgba8(coral.red(), coral.green(), coral.blue(), faded);
        paint.anti_alias = true;
        let mut pb = PathBuilder::new();
        pb.push_circle(x, y, *r);
        if let Some(path) = pb.finish() {
            pixmap.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }
}

/// CINEMA-09: multiply a u8 alpha channel by a [0, 1] fade factor.
#[inline]
fn fade_u8(alpha: u8, fade: f64) -> u8 {
    (alpha as f64 * fade.clamp(0.0, 1.0))
        .round()
        .clamp(0.0, 255.0) as u8
}

/// CINEMA-08: per-circle stroke width following the 3B1B convention. Returns
/// the Phase 4 uniform width in Linear mode (byte-identity), and the
/// power-law thinning `max(BASE_STROKE_PX / sqrt(1+k), MIN_STROKE_PX)` in
/// Staged mode.
#[inline]
fn circle_stroke_width(k: usize, mode: PacingMode) -> f32 {
    match mode {
        PacingMode::Linear => 1.5,
        PacingMode::Staged => {
            let w = (pacing::BASE_STROKE_PX / (1.0 + k as f64).sqrt()).max(pacing::MIN_STROKE_PX);
            w as f32
        }
    }
}

/// CINEMA-08: per-tier opacity multiplier. Linear mode returns 1.0
/// unconditionally (Phase 4 byte-identity).
#[inline]
fn tier_alpha_multiplier(k: usize, mode: PacingMode) -> f64 {
    match mode {
        PacingMode::Linear => 1.0,
        PacingMode::Staged => match pacing::tier_of(k) {
            pacing::Tier::Hero => 1.0,
            pacing::Tier::Feature => 0.8,
            pacing::Tier::Detail => 0.5,
            pacing::Tier::Dust => 0.3,
        },
    }
}

/// Multi-frame animation entry point. Emits cfg.duration_s * cfg.fps PNG
/// frames into cfg.output (a directory).
pub fn render_animation(coeffs: &[(i64, Complex64)], cfg: &crate::cli::Config) -> Result<()> {
    let total_frames = (cfg.duration_s * cfg.fps as f64).round() as u32;
    if total_frames == 0 {
        return Err(anyhow!(
            "total_frames is 0; --duration-s and --fps must be positive"
        ));
    }

    let take = coeffs.len().min(cfg.n_coeffs);
    let active = &coeffs[..take];
    if active.is_empty() {
        return Err(anyhow!("no coefficients after --n-coeffs truncation"));
    }

    // CINEMA-09 apparatus fade window (default = "generous" timing chosen
    // via visual A/B against aggressive [0.93, 0.97] and subtle [0.95, 1.00]
    // variants; generous gives the trace ~1.75s of solo screen time before
    // the end-card slide, which earns the closing beat). Env-tunable for
    // future iteration. Applied only in Staged mode; Linear mode is
    // byte-identical to Phase 4.
    let fade_start: f64 = std::env::var("APPARATUS_FADE_START")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.90);
    let fade_end: f64 = std::env::var("APPARATUS_FADE_END")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.95);
    if matches!(cfg.pacing_curve, PacingMode::Staged) {
        eprintln!(
            "render: apparatus fade window [{:.3}, {:.3}]",
            fade_start, fade_end
        );
    }

    // Linear mode preserves the Phase 4 zoom-from-largest-epicycle camera ease
    // (DIFF-01) for byte-identity. Staged mode uses a single STATIC pose
    // (CINEMA-08) — the full-apparatus AABB held throughout emergence and trace.
    let (center_start, scale_start) = precompute_start_camera(active, cfg.width);
    let (center_end, scale_end) = precompute_end_camera(active, cfg.width);
    let camera = Camera {
        center_start,
        scale_start,
        center_end,
        scale_end,
        ease_duration_s: 2.5,
    };

    let is_staged = matches!(cfg.pacing_curve, PacingMode::Staged);
    // CINEMA-08: Staged mode static pose = full-AABB end pose. Computed once.
    let static_camera_pose: ((f64, f64), f64) = (camera.center_end, camera.scale_end);

    let emerged_at_frame: Vec<u32> = if is_staged {
        pacing::build_emerged_at_frame(total_frames, cfg.pacing_curve, take)
    } else {
        vec![0u32; take]
    };

    let mut pixmap = Pixmap::new(cfg.width, cfg.width)
        .ok_or_else(|| anyhow!("Pixmap alloc failed at {}x{}", cfg.width, cfg.width))?;

    let mut paint = Paint::default();
    let trace = theme::trace_coral().to_color_u8();
    paint.set_color_rgba8(trace.red(), trace.green(), trace.blue(), trace.alpha());
    paint.anti_alias = true;

    let stroke = Stroke {
        width: theme::TRACE_STROKE_PX,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };

    let vignette_pm = bake_vignette(cfg.width)?;
    let grain_pm = bake_grain(cfg.width)?;
    let multiply_paint = PixmapPaint {
        blend_mode: BlendMode::Multiply,
        ..PixmapPaint::default()
    };
    let mut out_pixmap = Pixmap::new(cfg.width, cfg.width)
        .ok_or_else(|| anyhow!("output Pixmap alloc failed at {}x{}", cfg.width, cfg.width))?;
    let copy_paint = PixmapPaint::default();

    for frame_idx in 0..total_frames {
        pixmap.fill(theme::bg_cream());

        let t_anim_s = frame_idx as f64 / cfg.fps as f64;
        let t_linear = frame_idx as f64 / total_frames as f64;
        let t_phase = pacing::trace_progress(t_linear, cfg.pacing_curve);
        // CINEMA-09: apparatus fade ramp (1.0 → 0.0) over [fade_start, fade_end].
        // Linear mode returns 1.0 unconditionally — Phase 4 byte-identity.
        let apparatus_alpha =
            pacing::apparatus_fade(t_linear, cfg.pacing_curve, fade_start, fade_end);

        // CINEMA-08 visible coefficient count.
        // Linear mode: returns max_n (Phase 4 byte-identity).
        // Staged mode: frame-keyed reveal via the tier classifier.
        let visible = if is_staged {
            pacing::visible_count_at_frame(frame_idx, cfg.pacing_curve, take)
        } else {
            take
        };
        let active_visible = &active[..visible];

        // Per-frame camera state.
        // Linear mode: the existing eased Camera (DIFF-01 zoom). Computed
        // bit-identical to Phase 4 to preserve frame-MD5 byte-identity.
        // Staged mode: static_camera_pose (CINEMA-08 — no motion at all).
        let (cx_world, cy_world, scale) = if is_staged {
            let ((cx, cy), s) = static_camera_pose;
            (cx, cy, s)
        } else {
            let u = (t_anim_s / camera.ease_duration_s).clamp(0.0, 1.0);
            let e = camera::cubic_ease_out(u);
            let cx = camera.center_start.0 + e * (camera.center_end.0 - camera.center_start.0);
            let cy = camera.center_start.1 + e * (camera.center_end.1 - camera.center_start.1);
            let s = camera.scale_start + e * (camera.scale_end - camera.scale_start);
            (cx, cy, s)
        };
        let canvas_w = cfg.width as f64;
        let project = |ux: f64, uy: f64| -> (f32, f32) {
            let px = (canvas_w * 0.5 + (ux - cx_world) * scale) as f32;
            let py = (canvas_w * 0.5 - (uy - cy_world) * scale) as f32;
            (px, py)
        };

        // Progressive trace.
        let i_max = trace_segment_count(t_phase);
        if i_max > 0 {
            let mut pb = PathBuilder::new();
            for i in 0..=i_max {
                let t = i as f64 / STROKE_SAMPLES as f64;
                let p = crate::dft::evaluate_at(active_visible, t);
                let (px, py) = project(p.re, p.im);
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            let path = pb
                .finish()
                .ok_or_else(|| anyhow!("PathBuilder produced empty path on frame {}", frame_idx))?;
            // CRITICAL (RESEARCH Pitfall A): Transform::identity() — camera is already baked.
            pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }

        // ----- Vector chain + ghost circles + active tip ---------------------
        let heads = chain_heads(active_visible, t_phase);
        let cutoff = cfg.circle_cutoff;

        // (a0) Big circles for k in [0, cutoff).
        // CINEMA-08: tier-keyed treatment in Staged mode. Linear mode reduces
        // to the original Phase 4 path (uniform stroke width, full alpha,
        // emergence_progress=1.0 ∀ k via the all-zero emerged_at_frame table).
        if cutoff > 0 {
            let bc = theme::epicycle_outline().to_color_u8();
            const CENTER_DOT_PX: f32 = 2.5;
            for k in 0..cutoff.min(active_visible.len()) {
                let progress = if is_staged {
                    pacing::emergence_progress(&emerged_at_frame, k, frame_idx)
                } else {
                    1.0
                };
                if progress <= 0.0 {
                    continue;
                }

                let center = heads[k];
                let radius_world = active_visible[k].1.norm();
                let (cx, cy) = project(center.re, center.im);
                let (rx1, _) = project(center.re + radius_world, center.im);
                let radius_px = (rx1 - cx).abs();

                let alpha_mul = tier_alpha_multiplier(k, cfg.pacing_curve);
                let stroke_w = circle_stroke_width(k, cfg.pacing_curve);

                // Center dot.
                let dot_alpha = if is_staged && progress < 1.0 {
                    (progress * (bc.alpha() as f64) * alpha_mul)
                        .round()
                        .clamp(0.0, 255.0) as u8
                } else if is_staged {
                    ((bc.alpha() as f64) * alpha_mul).round().clamp(0.0, 255.0) as u8
                } else {
                    bc.alpha()
                };
                let mut big_paint = Paint {
                    anti_alias: true,
                    ..Paint::default()
                };
                big_paint.set_color_rgba8(
                    bc.red(),
                    bc.green(),
                    bc.blue(),
                    fade_u8(dot_alpha, apparatus_alpha),
                );
                let mut dot_pb = PathBuilder::new();
                dot_pb.push_circle(cx, cy, CENTER_DOT_PX);
                if let Some(dot_path) = dot_pb.finish() {
                    pixmap.fill_path(
                        &dot_path,
                        &big_paint,
                        FillRule::Winding,
                        Transform::identity(),
                        None,
                    );
                }

                if radius_px < 0.5 {
                    continue;
                }

                // CINEMA-08: tier-keyed emergence.
                // Hero/Feature in Staged mode get an arc-sweep; Detail/Dust
                // get a fade-in. Linear mode always draws a full circle.
                let big_stroke = Stroke {
                    width: stroke_w,
                    ..Stroke::default()
                };

                if is_staged {
                    let tier = pacing::tier_of(k);
                    let arc_eligible = matches!(tier, pacing::Tier::Hero | pacing::Tier::Feature);
                    if arc_eligible && progress < 1.0 {
                        // Arc sweep with tier alpha multiplier applied.
                        let eased = camera::cubic_ease_out(progress);
                        let end_angle = std::f64::consts::TAU * eased;
                        let outline_alpha =
                            ((bc.alpha() as f64) * alpha_mul).round().clamp(0.0, 255.0) as u8;
                        big_paint.set_color_rgba8(
                            bc.red(),
                            bc.green(),
                            bc.blue(),
                            fade_u8(outline_alpha, apparatus_alpha),
                        );
                        if let Some(arc_path) = build_arc_path(cx, cy, radius_px, end_angle) {
                            pixmap.stroke_path(
                                &arc_path,
                                &big_paint,
                                &big_stroke,
                                Transform::identity(),
                                None,
                            );
                        }
                    } else {
                        // Detail/Dust (or finished Hero/Feature): full circle,
                        // alpha = progress * base_alpha * tier_mul (during
                        // emergence) or base_alpha * tier_mul (after).
                        let outline_alpha = if progress < 1.0 {
                            (progress * (bc.alpha() as f64) * alpha_mul)
                                .round()
                                .clamp(0.0, 255.0) as u8
                        } else {
                            ((bc.alpha() as f64) * alpha_mul).round().clamp(0.0, 255.0) as u8
                        };
                        big_paint.set_color_rgba8(
                            bc.red(),
                            bc.green(),
                            bc.blue(),
                            fade_u8(outline_alpha, apparatus_alpha),
                        );
                        let mut bpb = PathBuilder::new();
                        bpb.push_circle(cx, cy, radius_px);
                        if let Some(bpath) = bpb.finish() {
                            pixmap.stroke_path(
                                &bpath,
                                &big_paint,
                                &big_stroke,
                                Transform::identity(),
                                None,
                            );
                        }
                    }
                } else {
                    // Linear mode: original Phase 4 full-circle outline at
                    // base alpha and uniform 1.5px stroke. progress is always
                    // 1.0, so no fade branch.
                    big_paint.set_color_rgba8(
                        bc.red(),
                        bc.green(),
                        bc.blue(),
                        fade_u8(bc.alpha(), apparatus_alpha),
                    );
                    let mut bpb = PathBuilder::new();
                    bpb.push_circle(cx, cy, radius_px);
                    if let Some(bpath) = bpb.finish() {
                        pixmap.stroke_path(
                            &bpath,
                            &big_paint,
                            &big_stroke,
                            Transform::identity(),
                            None,
                        );
                    }
                }
            }
        }

        // (a) Ghost circles in band [cutoff, GHOST_HARD_CAP).
        let band_end = active_visible.len().min(GHOST_HARD_CAP);
        if cutoff < band_end {
            let g = theme::ghost_circle_alpha().to_color_u8();
            let mut ghost_paint = Paint {
                anti_alias: true,
                ..Paint::default()
            };
            let g_base_alpha = g.alpha();
            for k in cutoff..band_end {
                let progress = if is_staged {
                    pacing::emergence_progress(&emerged_at_frame, k, frame_idx)
                } else {
                    1.0
                };
                if progress <= 0.0 {
                    continue;
                }
                // CINEMA-08: tier alpha multiplier applies in Staged mode.
                let alpha_mul = tier_alpha_multiplier(k, cfg.pacing_curve);
                let alpha = if is_staged {
                    if progress < 1.0 {
                        (progress * (g_base_alpha as f64) * alpha_mul)
                            .round()
                            .clamp(0.0, 255.0) as u8
                    } else {
                        ((g_base_alpha as f64) * alpha_mul)
                            .round()
                            .clamp(0.0, 255.0) as u8
                    }
                } else {
                    g_base_alpha
                };
                ghost_paint.set_color_rgba8(
                    g.red(),
                    g.green(),
                    g.blue(),
                    fade_u8(alpha, apparatus_alpha),
                );

                let center = heads[k];
                let radius_world = active_visible[k].1.norm();
                let (cx, cy) = project(center.re, center.im);
                let (rx1, _) = project(center.re + radius_world, center.im);
                let radius_px = (rx1 - cx).abs();
                if radius_px < 0.5 {
                    continue;
                }
                // Per-circle stroke width in Staged mode (Linear keeps 1.0).
                let ghost_stroke_w: f32 = if is_staged {
                    circle_stroke_width(k, cfg.pacing_curve).min(1.0)
                } else {
                    1.0
                };
                let ghost_stroke = Stroke {
                    width: ghost_stroke_w,
                    ..Stroke::default()
                };
                let mut gpb = PathBuilder::new();
                gpb.push_circle(cx, cy, radius_px);
                if let Some(gpath) = gpb.finish() {
                    pixmap.stroke_path(
                        &gpath,
                        &ghost_paint,
                        &ghost_stroke,
                        Transform::identity(),
                        None,
                    );
                }
            }
        }

        // (b) Vector chain spokes.
        // CINEMA-08: in Staged mode, spoke at index k draws only once
        // emergence_progress(k) >= 0.5. Linear mode walks the full chain
        // (Phase 4 byte-identity since progress is always 1.0).
        {
            let mut chain_end = active_visible.len();
            if is_staged {
                for k in 0..active_visible.len() {
                    let progress = pacing::emergence_progress(&emerged_at_frame, k, frame_idx);
                    if progress < 0.5 {
                        chain_end = k;
                        break;
                    }
                }
            }
            let mut chain_pb = PathBuilder::new();
            let (sx, sy) = project(heads[0].re, heads[0].im);
            chain_pb.move_to(sx, sy);
            for h in &heads[1..=chain_end] {
                let (px, py) = project(h.re, h.im);
                chain_pb.line_to(px, py);
            }
            if let Some(chain_path) = chain_pb.finish() {
                let mut vec_paint = Paint::default();
                let v = theme::vector_orange().to_color_u8();
                vec_paint.set_color_rgba8(
                    v.red(),
                    v.green(),
                    v.blue(),
                    fade_u8(v.alpha(), apparatus_alpha),
                );
                vec_paint.anti_alias = true;
                let vec_stroke = Stroke {
                    width: theme::VECTOR_STROKE_PX,
                    line_cap: LineCap::Round,
                    line_join: LineJoin::Round,
                    ..Stroke::default()
                };
                pixmap.stroke_path(
                    &chain_path,
                    &vec_paint,
                    &vec_stroke,
                    Transform::identity(),
                    None,
                );
            }
        }

        // (c) Active drawing tip.
        let tip = *heads
            .last()
            .expect("heads is non-empty when active is non-empty");
        let (tx, ty) = project(tip.re, tip.im);
        draw_tip_glow(&mut pixmap, tx, ty, apparatus_alpha);
        let mut tip_paint = Paint::default();
        let tcol = theme::tip_teal().to_color_u8();
        tip_paint.set_color_rgba8(
            tcol.red(),
            tcol.green(),
            tcol.blue(),
            fade_u8(tcol.alpha(), apparatus_alpha),
        );
        tip_paint.anti_alias = true;
        let mut tip_pb = PathBuilder::new();
        tip_pb.push_circle(tx, ty, TIP_DOT_PX);
        if let Some(tip_path) = tip_pb.finish() {
            pixmap.fill_path(
                &tip_path,
                &tip_paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
        // ---------------------------------------------------------------------

        // CINEMA-09 hot-patch: on the LAST frame, save a copy of the trace
        // canvas BEFORE the finish layer is applied. `scripts/end_card.py`
        // uses this clean source so its own finish (Multiply) isn't applied
        // on top of the Rust-baked finish — preventing the double-finish
        // bbox-shaped halo seen during the slide+materialize transition.
        if frame_idx + 1 == total_frames {
            let clean_path = cfg.output.join("final-clean.png");
            pixmap
                .save_png(&clean_path)
                .with_context(|| format!("writing {}", clean_path.display()))?;
        }

        // Finish layer: trace canvas → out_pixmap → grain → vignette.
        out_pixmap.fill(theme::bg_cream());
        out_pixmap.draw_pixmap(
            0,
            0,
            pixmap.as_ref(),
            &copy_paint,
            Transform::identity(),
            None,
        );
        out_pixmap.draw_pixmap(
            0,
            0,
            grain_pm.as_ref(),
            &multiply_paint,
            Transform::identity(),
            None,
        );
        out_pixmap.draw_pixmap(
            0,
            0,
            vignette_pm.as_ref(),
            &multiply_paint,
            Transform::identity(),
            None,
        );

        out_pixmap
            .save_png(frame_path(&cfg.output, frame_idx))
            .with_context(|| format!("writing frame {}", frame_idx))?;
    }

    Ok(())
}

/// Map unit-circle-normalized coordinates (CSV convention: y-axis-up) to
/// pixel coordinates (canvas convention: y-axis-down).
fn unit_to_pixel(ux: f64, uy: f64, width: u32) -> (f32, f32) {
    let w = width as f64;
    let cx = w / 2.0;
    let cy = w / 2.0;
    let scale = w * 0.4;
    let px = (cx + ux * scale) as f32;
    let py = (cy - uy * scale) as f32;
    (px, py)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;

    #[test]
    fn chain_heads_single_coefficient_at_t0() {
        let coeffs = vec![(1i64, Complex64::new(0.5, 0.0))];
        let heads = chain_heads(&coeffs, 0.0);
        assert_eq!(heads.len(), 2);
        assert!(heads[0].norm() < 1e-12);
        assert!((heads[1] - Complex64::new(0.5, 0.0)).norm() < 1e-12);
    }

    #[test]
    fn vignette_bakes_at_64() {
        let pm = bake_vignette(64).expect("bake");
        assert_eq!(pm.width(), 64);
        assert_eq!(pm.height(), 64);
    }

    #[test]
    fn grain_has_non_white_pixels() {
        let pm = bake_grain(64).expect("bake");
        let data = pm.data();
        let has_dot = data
            .chunks_exact(4)
            .any(|p| p[0] < 255 || p[1] < 255 || p[2] < 255);
        assert!(has_dot, "grain pixmap had no dots");
    }

    #[test]
    fn progressive_trace_segment_count() {
        assert_eq!(trace_segment_count(0.0), 0);
        assert_eq!(trace_segment_count(0.5), 512);
        assert_eq!(trace_segment_count(1.0), STROKE_SAMPLES);
        assert_eq!(trace_segment_count(1.5), STROKE_SAMPLES);
        assert_eq!(trace_segment_count(-0.1), 0);
    }

    #[test]
    fn chain_heads_walks_to_evaluate_at() {
        let coeffs = vec![
            (1i64, Complex64::new(0.3, 0.1)),
            (-2i64, Complex64::new(0.2, -0.05)),
            (3i64, Complex64::new(0.05, 0.0)),
        ];
        for t_phase in [0.0, 0.25, 0.5, 0.75] {
            let heads = chain_heads(&coeffs, t_phase);
            let expected = crate::dft::evaluate_at(&coeffs, t_phase);
            let last = *heads.last().unwrap();
            assert!((last - expected).norm() < 1e-9);
        }
    }

    #[test]
    fn linear_mode_circle_stroke_width_uniform() {
        // Linear mode: 1.5px regardless of k (Phase 4 byte-identity).
        for k in [0, 1, 7, 32, 1000] {
            assert_eq!(circle_stroke_width(k, PacingMode::Linear), 1.5);
        }
    }

    #[test]
    fn staged_mode_circle_stroke_width_decreases() {
        let w0 = circle_stroke_width(0, PacingMode::Staged);
        let w7 = circle_stroke_width(7, PacingMode::Staged);
        let w_big = circle_stroke_width(10_000, PacingMode::Staged);
        assert!(w0 > w7);
        // Floor at MIN_STROKE_PX (0.4).
        assert!((w_big - 0.4).abs() < 1e-6);
    }

    #[test]
    fn linear_mode_tier_alpha_multiplier_is_one() {
        for k in [0, 4, 8, 32, 1000] {
            assert_eq!(tier_alpha_multiplier(k, PacingMode::Linear), 1.0);
        }
    }

    #[test]
    fn staged_mode_tier_alpha_multiplier_per_tier() {
        assert_eq!(tier_alpha_multiplier(0, PacingMode::Staged), 1.0);
        assert_eq!(tier_alpha_multiplier(4, PacingMode::Staged), 0.8);
        assert_eq!(tier_alpha_multiplier(8, PacingMode::Staged), 0.5);
        assert_eq!(tier_alpha_multiplier(32, PacingMode::Staged), 0.3);
    }
}
