# Fourier-Drawing

[![CI](https://github.com/m2moiz/Fourier-Drawing/actions/workflows/ci.yml/badge.svg)](https://github.com/m2moiz/Fourier-Drawing/actions/workflows/ci.yml)

![Fourier-Drawing in motion](docs/screenshots/final.gif)

> Watch a thousand rotating arrows draw a recognizable picture.

A discrete Fourier series, rendered as a chain of rotating epicycles, traces a
silhouette one frame at a time. The orange line that emerges from the tip of
the chain is the partial sum: as more terms accumulate, the trace converges to
the original outline. Built in Rust with [tiny-skia](https://crates.io/crates/tiny-skia)
for the renderer and [num-complex](https://crates.io/crates/num-complex) for
the math primitives, fed by a small Python preprocessor (`rembg` + `scipy` +
`numpy`) that turns an arbitrary image into a single closed contour. The DFT
is hand-rolled — see [`src/dft.rs`](src/dft.rs) — because at N=2048 the math
reads better than a black-box FFT call.

## The math, briefly

Any closed curve traced over time is a periodic complex-valued function `f(t)`,
mapping `t ∈ [0, 1)` to a point in the plane. Fourier showed that every such
function decomposes into a sum of pure rotations:
`f(t) = Σ c_k · exp(i · k · 2π · t)`,
where each complex coefficient `c_k` describes one rotation and the integer
`k` indexes its frequency. Each term in that sum is one of the rotating arrows
in the animation.

The geometry of a single term is direct: the magnitude `|c_k|` is the arrow's
length, the argument `arg(c_k)` is its starting phase, and `k` is how many
times per period it spins. Adding the arrows tip-to-tail gives a chain whose
endpoint, plotted as `t` advances, draws the original curve. Negative `k` and
positive `k` are independent terms — they spin opposite directions, and most
real images need both halves of the spectrum to close cleanly.

This implementation samples the input image's outline at 2048 evenly-spaced
points along arc length (so the pen moves at constant visual speed), runs a
discrete Fourier transform once offline, and writes the coefficients to a CSV
sorted by amplitude. The renderer reads the CSV and evaluates the inverse
transform 1024 times per frame — once for the head of the trace and along a
short tail behind it — using the loop in
[`src/dft.rs:evaluate_at`](src/dft.rs). At 30fps for 35 seconds that's just
over a million coefficient evaluations per render; tiny-skia paints the result
in a few minutes on a laptop.

## Build & run

```bash
brew install ffmpeg gifski
uv sync
cargo build --release

# Re-render the demo end-to-end:
make ship
# Outputs: out/final.mp4, out/final.gif
```

Requirements: macOS (Homebrew toolchain), Rust stable, Python 3.11–3.12, and
[`uv`](https://github.com/astral-sh/uv) for Python dependency management.
CI runs on `macos-latest`.

## How it works

The pipeline is two halves connected by a CSV file on disk: a Python
preprocessor that turns an image into Fourier coefficients, and a Rust
renderer that turns those coefficients into frames.

1. **Image → silhouette mask.** [`preprocess/segment/rembg_backend.py`](preprocess/segment/rembg_backend.py)
   runs the U2Net model from `rembg` to separate the subject from the
   background, producing an alpha mask.
2. **Mask → ordered contour points.** [`preprocess/contours.py`](preprocess/contours.py)
   extracts the outer boundary, stitches any disjoint pieces with invisible
   jump-segments, and guarantees the resulting path closes back on itself.
3. **Contour → 2048 evenly-spaced points.** [`preprocess/resample.py`](preprocess/resample.py)
   uses scipy `splprep` / `splev` to space samples uniformly along arc length,
   so the pen moves at constant speed and the visualization stays readable.
4. **Points → Fourier coefficients.** [`preprocess/coeffs.py`](preprocess/coeffs.py)
   runs `numpy.fft.fft`, normalizes, and sorts the coefficients by amplitude
   so the largest contributors are processed first.
5. **Coefficients → CSV.** [`preprocess/csv_writer.py`](preprocess/csv_writer.py)
   writes the locked `k,re,im` schema. A round-then-resort step handles
   tie-breaking precision so the Rust loader's ordering matches the Python
   producer's ordering exactly.
6. **CSV → frame sequence.** [`src/main.rs`](src/main.rs) loads the CSV and
   the renderer in [`src/render.rs`](src/render.rs) evaluates the inverse DFT
   ([`src/dft.rs:evaluate_at`](src/dft.rs)) at each frame's progress fraction.
   tiny-skia paints the trace plus the rotating epicycle apparatus on top.
7. **Frames → MP4 + GIF.** ffmpeg encodes the PNG sequence with libx264,
   yuv420p, faststart, preset slow, and CRF 18. gifski produces a 600px GIF
   at quality 80. Both are gated by assertion scripts that refuse to ship if
   codec, dimensions, duration, or file size drift from spec.

## License & credits

MIT — see [LICENSE](LICENSE).

The Batman silhouette in the demo is © DC Comics; this project uses it for
non-commercial personal/educational purposes (fair use). The pipeline is
general-purpose and works on any image with a clean silhouette — point it at
your own input.
