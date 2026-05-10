# Fourier-Drawing

[![CI](https://github.com/m2moiz/Fourier-Drawing/actions/workflows/ci.yml/badge.svg)](https://github.com/m2moiz/Fourier-Drawing/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/rust-2024_edition-orange.svg)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> A discrete Fourier series, rendered as a chain of rotating arrows, traces a
> recognizable picture one frame at a time. Each looping GIF below is a real
> render — input image on the left, reconstruction on the right.

## Gallery

<table>
  <tr>
    <td align="center"><b>Batman</b></td>
    <td align="center"><b>Pikachu</b></td>
    <td align="center"><b>Shego</b></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/batman.gif" width="300" alt="Batman silhouette traced by rotating Fourier epicycles" /></td>
    <td><img src="docs/screenshots/pikachu.gif" width="300" alt="Pikachu silhouette traced by rotating Fourier epicycles" /></td>
    <td><img src="docs/screenshots/shego.gif" width="300" alt="Shego silhouette traced by rotating Fourier epicycles" /></td>
  </tr>
  <tr>
    <td align="center"><code>make ship</code></td>
    <td align="center"><code>make ship SUBJECT=pikachu</code></td>
    <td align="center"><code>make ship SUBJECT=shego</code></td>
  </tr>
</table>

Each GIF runs the full pipeline end-to-end: 35 seconds of animation at 30fps
(1,050 frames), followed by a 2-second held end-card that aligns the source
image alongside the final reconstruction so you can see exactly which features
the Fourier series captures and which it abstracts away.

---

## Quickstart

```bash
brew install ffmpeg gifski
uv sync
cargo build --release

# Render the default demo (Batman):
make ship
# → out/batman/final.mp4, out/batman/final.gif

# Render any other subject:
make ship SUBJECT=pikachu

# Or render every subject under inputs/ in one shot:
make ship-all
```

Drop your own image at `inputs/<name>.png` (or `.jpg`) and
`make ship SUBJECT=<name>` will take it from there. The pipeline handles any
input with a cleanly-separable foreground.

**Requirements**: macOS (Homebrew toolchain), Rust stable, Python 3.12, and
[`uv`](https://github.com/astral-sh/uv) for Python dependency management. CI
runs on `macos-latest`.

---

## Tech stack

| Layer | Tool | Version | Why this choice |
| :--- | :--- | :--- | :--- |
| Renderer | [Rust](https://www.rust-lang.org/) | 2024 edition | Cheap parallelism, no GC pauses, predictable memory profile across 1,050-frame batches |
| 2D graphics | [`tiny-skia`](https://crates.io/crates/tiny-skia) | 0.12 | Pure-Rust software rasterizer — no Skia C++ dependency, no GPU required, identical output on every machine |
| Complex math | [`num-complex`](https://crates.io/crates/num-complex) | 0.4 | The DFT is hand-rolled in [`src/dft.rs`](src/dft.rs); `num-complex` provides the arithmetic primitives |
| Preprocessor | [Python](https://www.python.org/) | 3.12 | The image-segmentation ecosystem (rembg / scipy / OpenCV) lives in Python; Rust would mean rewriting the wheel |
| Segmentation | [`rembg`](https://github.com/danielgatis/rembg) (U2Net) | 2.0.75 | Learned foreground/background separation that works on photos and stylized art alike. Falls back to Otsu threshold for flat-colored cartoons |
| Numerical | [`numpy`](https://numpy.org/) / [`scipy`](https://scipy.org/) | 2.4 / 1.17 | `fft` for the forward transform, `splprep`/`splev` for arc-length-uniform resampling |
| Image I/O | [`opencv-python`](https://opencv.org/) + [`Pillow`](https://pillow.readthedocs.io/) | 4.13 / 12.2 | Contour extraction and alpha-aware composition for the end-card |
| Video encoder | [`ffmpeg`](https://ffmpeg.org/) (libx264) | system | yuv420p / faststart / preset slow / CRF 18 — the same encode profile used by streaming services |
| GIF encoder | [`gifski`](https://gif.ski/) | system | Per-frame palette quantization (vs. ffmpeg's single-palette default) — visibly cleaner GIFs at the same file size |
| Package management | [`uv`](https://github.com/astral-sh/uv) | system | Lockfile-driven Python deps that install in seconds; replaces `pip` + `venv` + `pip-tools` |
| CI / quality gates | GitHub Actions | macos-latest | Tests, lint, format, and a smoke pipeline that renders a synthetic circle end-to-end on every push |

The two halves of the pipeline communicate through a CSV file with a locked
`k, re, im` schema. This makes the seam inspectable — you can `cat` the
coefficients to see what the preprocessor handed off, swap the renderer for a
different implementation, or generate coefficients from a different source
entirely.

---

## How it works

```
       Python preprocessor                Rust renderer
       ───────────────────                ─────────────

   image.png                                          frame_0000.png
       │                                                    ▲
       ▼                                                    │
   ┌───────────┐    ┌─────────────┐                   ┌──────────┐
   │  rembg /  │───►│  contour +  │                   │  inverse │
   │  threshold│    │  resample   │                   │  DFT eval│
   └───────────┘    └─────────────┘                   └──────────┘
                          │                                 ▲
                          ▼                                 │
                    ┌─────────────┐    coeffs.csv   ┌──────────────┐
                    │ FFT, sort   │─────────────────►│ tiny-skia    │
                    │ by amplitude│   (k, re, im)    │ rasterizer   │
                    └─────────────┘                  └──────────────┘
                                                            │
                                                            ▼
                                                     ffmpeg + gifski
                                                            │
                                                            ▼
                                                   final.mp4, final.gif
```

**Preprocessor** ([`preprocess/`](preprocess/)): rembg's U2Net separates
subject from background; OpenCV traces the outer contour and stitches disjoint
pieces with invisible jump-segments; scipy `splprep`/`splev` resamples to
2,048 points uniformly along arc length (so the pen moves at constant visual
speed, not at constant point spacing); numpy `fft` produces the coefficients,
sorted by amplitude so the largest contributors are processed first. A
round-then-resort step makes the Rust loader's ordering match the Python
producer's ordering byte-for-byte.

**Renderer** ([`src/`](src/)): the CSV-loaded coefficients are evaluated by
the inverse-DFT loop in [`src/dft.rs`](src/dft.rs), once for the head of the
trace and again for a short tail behind it. `tiny-skia` paints the trace plus
the rotating epicycle apparatus on top. ffmpeg encodes the PNG sequence to
H.264 / yuv420p / faststart at CRF 18, then gifski produces a 600px GIF using
a per-frame palette. Both are gated by assertion scripts (`scripts/ffprobe_assert.sh`,
`scripts/gif_size_check.sh`) that refuse to ship if codec, dimensions,
duration, or file size drift from spec.

---

## By the numbers

| Metric | Value |
| :--- | :--- |
| Fourier coefficients per render | 4,096 (sorted by amplitude) |
| Resampled contour points | 2,048 |
| Main animation frames | 1,050 (30fps × 35s) |
| End-card frames | 60 (30fps × 2s, with 15-frame crossfade) |
| Source frame resolution | 1080 × 1080 |
| DFT evaluations per frame | ~1,025 (1 head + 1,024 tail samples) |
| DFT evaluations per render | ~1.08 million |
| MP4 encode profile | libx264, yuv420p, faststart, preset slow, CRF 18 |
| GIF encode | gifski per-frame palette, width 600, quality 60–80 |
| Shipped MP4 size | 6–7 MB per subject |
| Shipped GIF size | 3.7–4.9 MB (under the 5MB README embed cap) |

Wall-clock render time on an M-series MacBook is ~3 minutes per subject:
~10 seconds for segmentation, ~30 seconds for the Rust render, ~90 seconds
for ffmpeg encode, ~30 seconds for gifski. `make ship-all` runs them
sequentially — `cargo build --release` is cached, so the per-subject cost
after the first is dominated by frame generation.

---

## The math

Any closed curve traced over time is a periodic complex-valued function
`f(t)`, mapping `t ∈ [0, 1)` to a point in the plane. Fourier's theorem says
every such function decomposes into a sum of pure rotations:

```
f(t) = Σ c_k · exp(i · k · 2π · t)
```

Each complex coefficient `c_k` describes one rotation; the integer `k` indexes
its frequency. Geometrically, `|c_k|` is the arrow's length, `arg(c_k)` is its
starting phase, and `k` is how many times per period it spins. Adding the
arrows tip-to-tail gives a chain whose endpoint, plotted as `t` advances,
draws the original curve. Negative and positive `k` are independent terms —
they spin opposite directions, and most real images need both halves of the
spectrum to close cleanly.

The DFT is implemented from scratch in [`src/dft.rs`](src/dft.rs) rather than
calling a black-box FFT, because at N=2,048 the explicit summation reads
better than the optimization — and a hand-rolled loop makes it easy to
evaluate the partial sum at arbitrary `t`, which is what produces the smooth
"trace catching up to the pen" effect frame by frame.

---

## License & credits

MIT — see [LICENSE](LICENSE).

Batman © DC Comics, Pikachu © Nintendo / The Pokémon Company, and Shego
(from *Kim Possible*) © Disney. Used here for non-commercial personal /
educational purposes (fair use). The pipeline is general-purpose and works on
any image with a clean foreground — point it at your own input.
