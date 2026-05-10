//! Pacing curves for the staged-reveal animation (CINEMA-04, CINEMA-08).
//!
//! Maps linear animation time `t ∈ [0, 1]` (frame_idx / total_frames) to a
//! displayed-progress fraction `p ∈ [0, 1]` that is fed to both the trace
//! segment counter AND the chain_heads phase. This shapes the perceived pace
//! of the reveal without altering any geometry.
//!
//! `Linear` is the Phase 4 behavior (`p == t`). `Staged` is the
//! 3Blue1Brown-style introduce → reveal → savor curve from 05-CONTEXT:
//! a slow cubic ease-in over the first 6% of time (covering 10% of progress),
//! a linear bulk-draw across the middle 80% of time (10% → 95% of progress),
//! and a cubic ease-out across the final 14% of time (95% → 100%).
//!
//! CINEMA-08 (plan 05-06) replaces the per-circle Phase A/B emergence model
//! with a tiered classifier (Hero/Feature/Detail/Dust) keyed by index. Each
//! tier receives treatment matched to its perceptual weight; trace begins
//! at TRACE_DELAY_T_LINEAR=0.15 once the apparatus is fully built.

use clap::ValueEnum;

/// Pacing curve selector. Wired through `cli::Config::pacing_curve` and
/// consumed by `render_animation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PacingMode {
    /// `p == t`. Phase 4 behavior — preserved bit-exact for regression check.
    Linear,
    /// Cubic ease-in [0, 0.06] → linear [0.06, 0.86] → cubic ease-out [0.86, 1.0].
    Staged,
}

// Curve breakpoints — locked. Don't tune without re-rendering the pacing strip.
const EASE_IN_END: f64 = 0.06;
const EASE_IN_PROGRESS_END: f64 = 0.10;
const EASE_OUT_START: f64 = 0.86;
const EASE_OUT_PROGRESS_START: f64 = 0.95;

// ===== Tier classifier =====
//
// Hardcoded tier boundaries chosen from per-coefficient pixel-radius analysis
// at the fixed full-AABB camera scale. Robust enough across subjects; could
// be derived from per-coefficient radius_px if subject-specific tuning is
// ever needed.

/// First index past the Hero band (k = 0..HERO_END).
pub const HERO_END: usize = 4;
/// First index past the Feature band (k = HERO_END..FEATURE_END).
pub const FEATURE_END: usize = 8;
/// First index past the Detail band (k = FEATURE_END..DETAIL_END);
/// k >= DETAIL_END is Dust.
pub const DETAIL_END: usize = 32;

/// Arc-sweep duration per Hero circle, in frames (12 @ 30fps ≈ 0.4s).
pub const EMERGENCE_FRAMES_HERO: u32 = 12;
/// Arc-sweep duration per Feature circle, in frames (9 @ 30fps ≈ 0.3s).
pub const EMERGENCE_FRAMES_FEATURE: u32 = 9;
/// Stagger granularity per Detail circle, in frames (1 @ 30fps).
pub const EMERGENCE_FRAMES_DETAIL: u32 = 1;
/// Shared batched fade duration for all Dust circles, in frames (~0.7s).
pub const EMERGENCE_FRAMES_DUST: u32 = 21;
/// Rest-beat hold after apparatus reveal, before trace begins (~0.7s).
pub const TIER_HOLD_FRAMES: u32 = 21;

/// Base stroke width in pixel space for the largest circle, c_0 (Staged mode).
pub const BASE_STROKE_PX: f64 = 1.5;
/// Floor on per-circle stroke width to prevent sub-pixel ringing (Staged mode).
pub const MIN_STROKE_PX: f64 = 0.4;

/// CINEMA-08: tier classification of coefficient index `k`.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Tier {
    Hero,
    Feature,
    Detail,
    Dust,
}

/// CINEMA-08: classify circle index `k` by perceptual tier.
#[inline]
pub fn tier_of(k: usize) -> Tier {
    if k < HERO_END {
        Tier::Hero
    } else if k < FEATURE_END {
        Tier::Feature
    } else if k < DETAIL_END {
        Tier::Detail
    } else {
        Tier::Dust
    }
}

/// CINEMA-08: frame at which circle `k` starts emerging.
///
/// Hero band (k=0..3):   frames 0, 12, 24, 36
/// Feature band (k=4..7):frames 48, 57, 66, 75
/// Detail band (k=8..31):frames 84..107 (one frame per circle)
/// Dust (k=32..max_n):   all start at frame 108 (single batched fade)
pub fn intro_frame(k: usize) -> u32 {
    let hero_total = HERO_END as u32 * EMERGENCE_FRAMES_HERO;
    let feature_total = (FEATURE_END - HERO_END) as u32 * EMERGENCE_FRAMES_FEATURE;
    let detail_total = (DETAIL_END - FEATURE_END) as u32 * EMERGENCE_FRAMES_DETAIL;
    match tier_of(k) {
        Tier::Hero => (k as u32) * EMERGENCE_FRAMES_HERO,
        Tier::Feature => hero_total + (k - HERO_END) as u32 * EMERGENCE_FRAMES_FEATURE,
        Tier::Detail => {
            hero_total + feature_total + (k - FEATURE_END) as u32 * EMERGENCE_FRAMES_DETAIL
        }
        Tier::Dust => hero_total + feature_total + detail_total,
    }
}

/// CINEMA-08: duration in frames over which circle `k` animates in.
#[inline]
pub fn intro_duration(k: usize) -> u32 {
    match tier_of(k) {
        Tier::Hero => EMERGENCE_FRAMES_HERO,
        Tier::Feature => EMERGENCE_FRAMES_FEATURE,
        Tier::Detail => EMERGENCE_FRAMES_DETAIL,
        Tier::Dust => EMERGENCE_FRAMES_DUST,
    }
}

/// When (in linear time) does the trace begin to draw?
///
/// CINEMA-08 (plan 05-06): lowered from 0.30 to 0.15. The apparatus is fully
/// built and held for one rest beat by t = 0.15; the trace draws against a
/// stable, full-fidelity reconstruction over the remaining 85% of the window.
pub const TRACE_DELAY_T_LINEAR: f64 = 0.15;

/// Linear opacity ramp 1.0 → 0.0 over `[start_t, end_t]`. Used in Staged
/// mode to fade out apparatus elements (epicycle outlines, ghost circles,
/// vector chain, tip glow + dot) near the end of the trace draw, leaving
/// the closed coral trace alone for a brief settle beat before the
/// end-card transition. Linear mode returns 1.0 unconditionally to
/// preserve Phase 4 byte-identity.
#[inline]
pub fn apparatus_fade(t_linear: f64, mode: PacingMode, start_t: f64, end_t: f64) -> f64 {
    match mode {
        PacingMode::Linear => 1.0,
        PacingMode::Staged => {
            let t = t_linear.clamp(0.0, 1.0);
            if t <= start_t {
                1.0
            } else if t >= end_t {
                0.0
            } else {
                let span = (end_t - start_t).max(1e-9);
                let local = (t - start_t) / span;
                1.0 - local
            }
        }
    }
}

/// Map linear animation time `t ∈ [0, 1]` to displayed progress `p ∈ [0, 1]`.
///
/// Inputs outside `[0, 1]` are clamped. The output is monotonically
/// non-decreasing in `t` and continuous at the segment joins for both modes.
#[inline]
pub fn pacing_curve(t: f64, mode: PacingMode) -> f64 {
    let t = t.clamp(0.0, 1.0);
    match mode {
        PacingMode::Linear => t,
        PacingMode::Staged => {
            if t <= EASE_IN_END {
                let local = t / EASE_IN_END;
                EASE_IN_PROGRESS_END * local.powi(3)
            } else if t < EASE_OUT_START {
                let local = (t - EASE_IN_END) / (EASE_OUT_START - EASE_IN_END);
                EASE_IN_PROGRESS_END + (EASE_OUT_PROGRESS_START - EASE_IN_PROGRESS_END) * local
            } else {
                let local = (t - EASE_OUT_START) / (1.0 - EASE_OUT_START);
                let inv = 1.0 - local;
                EASE_OUT_PROGRESS_START + (1.0 - EASE_OUT_PROGRESS_START) * (1.0 - inv.powi(3))
            }
        }
    }
}

/// Map linear time to trace progress, accounting for `TRACE_DELAY_T_LINEAR`.
///
/// In `Linear` mode: passthrough (Phase 4 behavior — `p == t`).
/// In `Staged` mode: returns 0 for `t < TRACE_DELAY_T_LINEAR`, otherwise
/// applies a remapped piecewise pacing curve to
/// `t_remapped = (t_linear - TRACE_DELAY_T_LINEAR) / (1 - TRACE_DELAY_T_LINEAR)`.
///
/// The remapped curve is simpler than `pacing_curve`: the trace delay IS
/// the slow start, so we don't need a second cubic ease-in. Linear over
/// `[0, 0.85]` (covering 0 → 0.95 of progress) and cubic ease-out over
/// `[0.85, 1.0]` (covering 0.95 → 1.0 of progress).
#[inline]
pub fn trace_progress(t_linear: f64, mode: PacingMode) -> f64 {
    let t = t_linear.clamp(0.0, 1.0);
    match mode {
        PacingMode::Linear => t,
        PacingMode::Staged => {
            if t < TRACE_DELAY_T_LINEAR {
                return 0.0;
            }
            let remapped = (t - TRACE_DELAY_T_LINEAR) / (1.0 - TRACE_DELAY_T_LINEAR);
            if remapped < 0.85 {
                0.95 * (remapped / 0.85)
            } else {
                let local = (remapped - 0.85) / 0.15;
                let inv = 1.0 - local;
                0.95 + 0.05 * (1.0 - inv.powi(3))
            }
        }
    }
}

/// CINEMA-08: number of coefficients to render visible at frame `frame`.
///
/// In `Linear` mode: always `max_n` (Phase 4 byte-identity). In `Staged` mode:
/// counts circles whose `intro_frame(k) <= frame`. Past the Dust intro frame
/// (= ~108 at the locked tier constants), all `max_n` circles are visible.
pub fn visible_count_at_frame(frame: u32, mode: PacingMode, max_n: usize) -> usize {
    if max_n == 0 {
        return 0;
    }
    match mode {
        PacingMode::Linear => max_n,
        PacingMode::Staged => {
            // Once frame >= intro_frame(DETAIL_END) (the Dust start), all are visible.
            let dust_start = intro_frame(DETAIL_END);
            if frame >= dust_start {
                return max_n;
            }
            // Otherwise count circles whose intro_frame <= frame.
            // Within Hero/Feature/Detail intros are monotone in k, so we can early-exit.
            let mut count = 0usize;
            for k in 0..max_n {
                if intro_frame(k) <= frame {
                    count = k + 1;
                } else {
                    break;
                }
            }
            count
        }
    }
}

/// Compatibility shim for callers that operate in t-space rather than frame-space.
///
/// In `Staged` mode: returns `max_n` for any t (apparatus is assumed complete
/// before trace; renderer hot path uses `visible_count_at_frame` for the
/// per-frame reveal animation). Returning `max_n` here is a conservative
/// upper bound — only used by callers outside the per-frame loop.
#[inline]
pub fn visible_count(_t_linear: f64, mode: PacingMode, max_n: usize) -> usize {
    if max_n == 0 {
        return 0;
    }
    match mode {
        PacingMode::Linear => max_n,
        PacingMode::Staged => max_n,
    }
}

/// CINEMA-08: build a lookup table of "first frame each coefficient is
/// visible" for the entire animation. `emerged_at_frame[k] == intro_frame(k)`
/// in Staged mode (or `u32::MAX` if `k >= max_n`). In Linear mode every
/// coefficient is visible from frame 0.
///
/// Built once at scene init; used per-frame via `emergence_progress` to
/// drive the tier-keyed emergence treatments.
pub fn build_emerged_at_frame(_total_frames: u32, mode: PacingMode, max_n: usize) -> Vec<u32> {
    if max_n == 0 {
        return Vec::new();
    }
    match mode {
        PacingMode::Linear => vec![0u32; max_n],
        PacingMode::Staged => (0..max_n).map(intro_frame).collect(),
    }
}

/// CINEMA-08: progress in [0, 1] for circle `k`'s emergence animation at
/// `current_frame`. Returns 0 before the circle has emerged, 1 once the
/// emergence window has elapsed. Window length depends on `tier_of(k)`.
#[inline]
pub fn emergence_progress(emerged_at_frame: &[u32], k: usize, current_frame: u32) -> f64 {
    if k >= emerged_at_frame.len() {
        return 0.0;
    }
    let intro = emerged_at_frame[k];
    if intro == u32::MAX || current_frame < intro {
        return 0.0;
    }
    let dur = intro_duration(k).max(1) as f64;
    let frames_since = (current_frame - intro) as f64;
    (frames_since / dur).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-9;

    #[test]
    fn endpoints_staged() {
        assert!(pacing_curve(0.0, PacingMode::Staged).abs() < EPS);
        assert!((pacing_curve(1.0, PacingMode::Staged) - 1.0).abs() < EPS);
    }

    #[test]
    fn endpoints_linear() {
        assert!(pacing_curve(0.0, PacingMode::Linear).abs() < EPS);
        assert!((pacing_curve(1.0, PacingMode::Linear) - 1.0).abs() < EPS);
    }

    #[test]
    fn linear_mode_is_pass_through() {
        for &t in &[0.0_f64, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            assert!(
                (pacing_curve(t, PacingMode::Linear) - t).abs() < EPS,
                "linear mode broke at t={t}"
            );
        }
    }

    #[test]
    fn continuity_at_join_points() {
        let p_in = pacing_curve(EASE_IN_END, PacingMode::Staged);
        assert!((p_in - EASE_IN_PROGRESS_END).abs() < 1e-6);
        let p_out = pacing_curve(EASE_OUT_START, PacingMode::Staged);
        assert!((p_out - EASE_OUT_PROGRESS_START).abs() < 1e-6);
    }

    #[test]
    fn monotonic_staged() {
        let n = 100;
        let mut prev = pacing_curve(0.0, PacingMode::Staged);
        for i in 1..=n {
            let t = i as f64 / n as f64;
            let p = pacing_curve(t, PacingMode::Staged);
            assert!(
                p + 1e-12 >= prev,
                "non-monotonic at t={t}: {p} < prev {prev}"
            );
            prev = p;
        }
    }

    #[test]
    fn slow_start_property() {
        let p = pacing_curve(0.03, PacingMode::Staged);
        assert!(p < 0.05);
        assert!((p - 0.0125).abs() < 1e-9);
    }

    #[test]
    fn linear_segment_slope() {
        let p = pacing_curve(0.50, PacingMode::Staged);
        let expected = 0.10 + 0.85 * (0.50 - 0.06) / 0.80;
        assert!((p - expected).abs() < 1e-9);
    }

    #[test]
    fn clamping() {
        assert_eq!(pacing_curve(-0.1, PacingMode::Staged), 0.0);
        assert!((pacing_curve(1.5, PacingMode::Staged) - 1.0).abs() < EPS);
        assert_eq!(pacing_curve(-0.1, PacingMode::Linear), 0.0);
        assert!((pacing_curve(1.5, PacingMode::Linear) - 1.0).abs() < EPS);
    }

    #[test]
    fn fast_finish_easeout_decelerates() {
        let dt = 0.001;
        let slope_at = |t: f64| {
            (pacing_curve(t + dt, PacingMode::Staged) - pacing_curve(t - dt, PacingMode::Staged))
                / (2.0 * dt)
        };
        let s_early = slope_at(0.88);
        let s_mid = slope_at(0.93);
        let s_late = slope_at(0.99);
        assert!(s_early > s_mid && s_mid > s_late);
    }

    // ----- CINEMA-08 tier classifier tests -----

    #[test]
    fn tier_of_boundaries() {
        assert_eq!(tier_of(0), Tier::Hero);
        assert_eq!(tier_of(3), Tier::Hero);
        assert_eq!(tier_of(4), Tier::Feature);
        assert_eq!(tier_of(7), Tier::Feature);
        assert_eq!(tier_of(8), Tier::Detail);
        assert_eq!(tier_of(31), Tier::Detail);
        assert_eq!(tier_of(32), Tier::Dust);
        assert_eq!(tier_of(2047), Tier::Dust);
    }

    #[test]
    fn intro_frame_locked_schedule() {
        // Hero: k * 12
        assert_eq!(intro_frame(0), 0);
        assert_eq!(intro_frame(3), 36);
        // Feature: 48 + (k-4) * 9
        assert_eq!(intro_frame(4), 48);
        assert_eq!(intro_frame(7), 75);
        // Detail: 84 + (k-8) * 1
        assert_eq!(intro_frame(8), 84);
        assert_eq!(intro_frame(31), 107);
        // Dust: all share 108
        assert_eq!(intro_frame(32), 108);
        assert_eq!(intro_frame(2047), 108);
    }

    #[test]
    fn intro_duration_per_tier() {
        assert_eq!(intro_duration(0), EMERGENCE_FRAMES_HERO);
        assert_eq!(intro_duration(5), EMERGENCE_FRAMES_FEATURE);
        assert_eq!(intro_duration(20), EMERGENCE_FRAMES_DETAIL);
        assert_eq!(intro_duration(40), EMERGENCE_FRAMES_DUST);
    }

    #[test]
    fn visible_count_at_frame_staged_progression() {
        let max_n = 2048;
        assert_eq!(visible_count_at_frame(0, PacingMode::Staged, max_n), 1);
        assert_eq!(visible_count_at_frame(36, PacingMode::Staged, max_n), 4);
        assert_eq!(visible_count_at_frame(75, PacingMode::Staged, max_n), 8);
        assert_eq!(visible_count_at_frame(107, PacingMode::Staged, max_n), 32);
        assert_eq!(visible_count_at_frame(108, PacingMode::Staged, max_n), 2048);
        assert_eq!(
            visible_count_at_frame(1000, PacingMode::Staged, max_n),
            2048
        );
    }

    #[test]
    fn visible_count_at_frame_linear_is_max() {
        for &f in &[0u32, 100, 1000, 100_000] {
            assert_eq!(
                visible_count_at_frame(f, PacingMode::Linear, 2048),
                2048,
                "frame {f}"
            );
        }
    }

    #[test]
    fn visible_count_at_frame_zero_max() {
        assert_eq!(visible_count_at_frame(0, PacingMode::Staged, 0), 0);
        assert_eq!(visible_count_at_frame(0, PacingMode::Linear, 0), 0);
    }

    #[test]
    fn visible_count_at_frame_small_max() {
        // max_n = 4: only Hero band populated.
        assert_eq!(visible_count_at_frame(0, PacingMode::Staged, 4), 1);
        assert_eq!(visible_count_at_frame(36, PacingMode::Staged, 4), 4);
        assert_eq!(visible_count_at_frame(1000, PacingMode::Staged, 4), 4);
    }

    #[test]
    fn trace_delay_constant_locked() {
        assert!((TRACE_DELAY_T_LINEAR - 0.15).abs() < EPS);
    }

    #[test]
    fn build_emerged_at_frame_matches_intro_frame() {
        let table = build_emerged_at_frame(1110, PacingMode::Staged, 2048);
        assert_eq!(table.len(), 2048);
        assert_eq!(table[0], 0);
        assert_eq!(table[3], 36);
        assert_eq!(table[7], 75);
        assert_eq!(table[31], 107);
        assert_eq!(table[32], 108);
        assert_eq!(table[2047], 108);
    }

    #[test]
    fn build_emerged_at_frame_linear_mode_all_zero() {
        let table = build_emerged_at_frame(100, PacingMode::Linear, 256);
        for &f in &table {
            assert_eq!(f, 0);
        }
    }

    #[test]
    fn emergence_progress_hero_window() {
        // Synthetic: circle 0 (Hero) emerged at frame 100. Duration 12.
        let mut table = vec![u32::MAX; 8];
        table[0] = 100;
        assert_eq!(emergence_progress(&table, 0, 50), 0.0);
        assert_eq!(emergence_progress(&table, 0, 100), 0.0);
        let p = emergence_progress(&table, 0, 106);
        assert!((p - 0.5).abs() < 1e-9, "mid-window: expected 0.5, got {p}");
        assert_eq!(emergence_progress(&table, 0, 112), 1.0);
        assert_eq!(emergence_progress(&table, 0, 200), 1.0);
    }

    #[test]
    fn emergence_progress_dust_window() {
        // Dust circle (k=40) — duration 21 frames.
        let mut table = vec![u32::MAX; 64];
        table[40] = 108;
        let p_mid = emergence_progress(&table, 40, 108 + 10);
        assert!((p_mid - 10.0 / 21.0).abs() < 1e-9);
        assert_eq!(emergence_progress(&table, 40, 108 + 21), 1.0);
        assert_eq!(emergence_progress(&table, 40, 108 + 100), 1.0);
    }

    #[test]
    fn emergence_progress_out_of_bounds_safe() {
        let table: Vec<u32> = vec![];
        assert_eq!(emergence_progress(&table, 0, 0), 0.0);
        assert_eq!(emergence_progress(&table, 99, 100), 0.0);
    }

    // ----- trace_progress tests -----

    #[test]
    fn trace_progress_linear_is_passthrough() {
        for &t in &[0.0_f64, 0.05, 0.20, 0.5, 0.86, 1.0] {
            assert!((trace_progress(t, PacingMode::Linear) - t).abs() < EPS);
        }
    }

    #[test]
    fn trace_progress_zero_before_delay() {
        assert_eq!(trace_progress(0.0, PacingMode::Staged), 0.0);
        assert_eq!(
            trace_progress(TRACE_DELAY_T_LINEAR * 0.5, PacingMode::Staged),
            0.0
        );
        assert_eq!(
            trace_progress(TRACE_DELAY_T_LINEAR - 1e-9, PacingMode::Staged),
            0.0
        );
    }

    #[test]
    fn trace_progress_starts_at_delay_boundary() {
        let p = trace_progress(TRACE_DELAY_T_LINEAR, PacingMode::Staged);
        assert!(p.abs() < EPS, "expected ~0 at boundary, got {p}");
        let p_eps = trace_progress(TRACE_DELAY_T_LINEAR + 1e-6, PacingMode::Staged);
        assert!(p_eps > 0.0 && p_eps < 1e-4);
    }

    #[test]
    fn trace_progress_endpoint_is_one() {
        let p = trace_progress(1.0, PacingMode::Staged);
        assert!((p - 1.0).abs() < EPS);
    }

    #[test]
    fn trace_progress_monotonic_staged() {
        let n = 200;
        let mut prev = trace_progress(0.0, PacingMode::Staged);
        for i in 1..=n {
            let t = i as f64 / n as f64;
            let p = trace_progress(t, PacingMode::Staged);
            assert!(
                p + 1e-12 >= prev,
                "non-monotonic at t={t}: {p} < prev {prev}"
            );
            prev = p;
        }
    }

    #[test]
    fn trace_progress_clamps() {
        assert_eq!(trace_progress(-0.1, PacingMode::Staged), 0.0);
        assert!((trace_progress(1.5, PacingMode::Staged) - 1.0).abs() < EPS);
        assert_eq!(trace_progress(-0.1, PacingMode::Linear), 0.0);
        assert!((trace_progress(1.5, PacingMode::Linear) - 1.0).abs() < EPS);
    }

    #[test]
    fn visible_count_compat_returns_max() {
        // Compatibility shim: t-based visible_count returns max_n in both modes.
        for &t in &[0.0_f64, 0.1, 0.5, 1.0] {
            assert_eq!(visible_count(t, PacingMode::Linear, 2048), 2048);
            assert_eq!(visible_count(t, PacingMode::Staged, 2048), 2048);
            assert_eq!(visible_count(t, PacingMode::Staged, 0), 0);
        }
    }
}
