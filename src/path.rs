//! CSV coefficient loader with amplitude-sort assertion.
//!
//! Schema (LOCKED, per CONTEXT.md):
//!   k,re,im
//!   <int>,<float>,<float>
//!
//! Constraints checked at load time:
//! - Header row "k,re,im" required (csv crate handles via serde derive)
//! - Sorted by |c_k| descending (Pitfall 1 mitigation — load returns Err on violation)
//!
//! Coordinate convention: unit-circle normalized, y-axis-up. The renderer
//! is responsible for y-flip and viewport scaling — see render::unit_to_pixel.
use anyhow::{Context, Result, anyhow};
use num_complex::Complex64;
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct CoeffRow {
    k: i64,
    re: f64,
    im: f64,
}

#[derive(Debug, Clone)]
pub struct Coeff {
    pub k: i64,
    pub c: Complex64,
}

pub fn load_coeffs(path: &Path) -> Result<Vec<Coeff>> {
    let mut rdr =
        csv::Reader::from_path(path).with_context(|| format!("opening {}", path.display()))?;
    let coeffs: Vec<Coeff> = rdr
        .deserialize()
        .map(|row: csv::Result<CoeffRow>| {
            let r = row?;
            Ok(Coeff {
                k: r.k,
                c: Complex64::new(r.re, r.im),
            })
        })
        .collect::<Result<_>>()?;

    // Pitfall 1 mitigation: amplitude-sort assertion.
    // 1e-12 tolerance accommodates float equality from hand-authored fixtures
    // where two coefficients have identical magnitude (e.g. circle.csv: |c_1| == |c_-1| == 0.5).
    for w in coeffs.windows(2) {
        if w[0].c.norm() < w[1].c.norm() - 1e-12 {
            return Err(anyhow!(
                "CSV {} not sorted by |c_k| desc: at k={}, |c|={} > previous |c|={}",
                path.display(),
                w[1].k,
                w[1].c.norm(),
                w[0].c.norm()
            ));
        }
    }
    Ok(coeffs)
}
