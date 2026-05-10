//! fourier-drawing: Rust + tiny-skia headless Fourier-epicycle renderer.
pub mod camera;
pub mod cli;
pub mod dft;
pub mod pacing;
pub mod path;
pub mod render;
pub mod theme;

use anyhow::{Context, Result};

pub fn run(cfg: cli::Config) -> Result<()> {
    let coeffs = path::load_coeffs(&cfg.input)
        .with_context(|| format!("loading coefficients from {}", cfg.input.display()))?;
    // Convert to the (k, c) tuple form render expects (avoids per-sample re-borrow).
    let coeff_pairs: Vec<(i64, num_complex::Complex64)> =
        coeffs.iter().map(|c| (c.k, c.c)).collect();

    if cfg.duration_s <= 0.0 {
        // Phase 1 single-frame compatibility path.
        let pixmap = render::render_single_frame(&coeff_pairs, &cfg)?;
        pixmap
            .save_png(&cfg.output)
            .with_context(|| format!("writing {}", cfg.output.display()))?;
        return Ok(());
    }

    // Phase 2 animation path. cfg.output is treated as a directory.
    std::fs::create_dir_all(&cfg.output)
        .with_context(|| format!("creating output dir {}", cfg.output.display()))?;
    render::render_animation(&coeff_pairs, &cfg)?;
    Ok(())
}
