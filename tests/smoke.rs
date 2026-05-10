//! Smoke test (VERIFY-04): render fixtures/circle.csv, assert no panics
//! and the output PNG is well-formed at the expected dimensions.
//! Pixel-perfect comparison is for Phase 2; this test only proves the
//! render pipeline runs end-to-end without crashing.
use std::path::PathBuf;
use tempfile::tempdir;

use fourier_drawing::cli::Config;
use fourier_drawing::pacing::PacingMode;

fn cfg_for(input: &str, output: PathBuf) -> Config {
    Config {
        input: PathBuf::from(input),
        output,
        n_coeffs: 2048,
        circle_cutoff: 30,
        width: 1080,
        // Phase 1 single-frame compatibility: duration_s == 0.0 routes to
        // render_single_frame, which is what this smoke harness exercises.
        duration_s: 0.0,
        fps: 30,
        pacing_curve: PacingMode::Staged,
    }
}

#[test]
fn renders_circle_fixture_to_valid_png() {
    let dir = tempdir().expect("tempdir");
    let out = dir.path().join("circle.png");
    let cfg = cfg_for("fixtures/circle.csv", out.clone());

    fourier_drawing::run(cfg).expect("render must succeed on circle.csv");

    let bytes = std::fs::read(&out).expect("output PNG must exist");
    assert!(
        bytes.len() > 1000,
        "output PNG suspiciously small ({} bytes)",
        bytes.len()
    );
    // PNG signature: 89 50 4E 47 0D 0A 1A 0A
    assert_eq!(
        &bytes[..8],
        &[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A],
        "output is not a valid PNG"
    );
    // PNG IHDR chunk lives at byte 16-23: width (u32 BE) then height (u32 BE)
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    assert_eq!(width, 1080, "expected 1080 width, got {width}");
    assert_eq!(height, 1080, "expected 1080 height, got {height}");
}

#[test]
fn renders_square_fixture_to_valid_png() {
    let dir = tempdir().expect("tempdir");
    let out = dir.path().join("square.png");
    let cfg = cfg_for("fixtures/square.csv", out.clone());
    fourier_drawing::run(cfg).expect("render must succeed on square.csv");
    assert!(out.exists() && std::fs::metadata(&out).unwrap().len() > 1000);
}

#[test]
fn rejects_unsorted_csv() {
    // Construct a deliberately-unsorted CSV in tempdir
    let dir = tempdir().expect("tempdir");
    let bad = dir.path().join("bad.csv");
    std::fs::write(&bad, "k,re,im\n1,0.1,0.0\n2,0.9,0.0\n").expect("write");
    // |c_1|=0.1 < |c_2|=0.9 — should fail amplitude-sort.
    let result = fourier_drawing::path::load_coeffs(&bad);
    assert!(result.is_err(), "expected unsorted CSV to be rejected");
    let msg = result.unwrap_err().to_string();
    assert!(
        msg.contains("not sorted") || msg.contains("desc"),
        "error message should mention sort: got {msg}"
    );
}
