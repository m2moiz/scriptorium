use clap::Parser;
use std::path::PathBuf;

use crate::pacing::PacingMode;

#[derive(Parser, Debug)]
#[command(name = "fourier-drawing", about = "Render Fourier-epicycle frame")]
pub struct Config {
    /// Coefficient CSV (k,re,im rows, sorted by |c_k| desc)
    #[arg(long)]
    pub input: PathBuf,

    /// Output PNG path
    #[arg(long)]
    pub output: PathBuf,

    /// Number of coefficients to use (default 2048)
    #[arg(long, default_value_t = 2048)]
    pub n_coeffs: usize,

    /// Cutoff: vectors-only past this index (default 30)
    #[arg(long, default_value_t = 30)]
    pub circle_cutoff: usize,

    /// Canvas width in pixels (default 1080)
    #[arg(long, default_value_t = 1080)]
    pub width: u32,

    /// Animation duration in seconds. 0.0 = single-frame (Phase 1 mode).
    #[arg(long, default_value_t = 35.0)]
    pub duration_s: f64,

    /// Frames per second for animation.
    #[arg(long, default_value_t = 30)]
    pub fps: u32,

    /// Pacing curve for the trace reveal. `staged` (default) applies a
    /// cubic-ease-in / linear / cubic-ease-out curve for a 3Blue1Brown-style
    /// staged reveal. `linear` is the Phase 4 behavior (p == t).
    #[arg(long, value_enum, default_value_t = PacingMode::Staged)]
    pub pacing_curve: PacingMode,
}
