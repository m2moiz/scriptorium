# Fourier-Drawing

[![CI](https://github.com/m2moiz/Fourier-Drawing/actions/workflows/ci.yml/badge.svg)](https://github.com/m2moiz/Fourier-Drawing/actions/workflows/ci.yml)

> A thousand rotating arrows, drawing a recognizable picture.

![Fourier-Drawing in motion](docs/screenshots/batman.gif)

Each arrow is one term in a discrete Fourier series. They spin at fixed
frequencies, tip-to-tail, and the point at the end of the chain traces
out an image — one frame at a time, in real time. Built in Rust for the
renderer, Python for the preprocessor, and a CSV file in the middle so
each half can be developed and inspected independently.

---

## Gallery

The pipeline is general-purpose. Drop in an image with a clean foreground
and it will produce its Fourier reconstruction.

| Batman | Pikachu | Shego |
| :---: | :---: | :---: |
| ![Batman](docs/screenshots/batman.gif) | ![Pikachu](docs/screenshots/pikachu.gif) | ![Shego](docs/screenshots/kim-possible.gif) |
| `make ship` | `make ship SUBJECT=pikachu` | `make ship SUBJECT=kim-possible` |

Each render uses 4,096 Fourier coefficients sampled over 1,050 frames at
30 fps, producing a 35-second main animation followed by a 2-second
end-card that aligns the original image alongside the reconstruction.

---

## Quickstart

Requirements: macOS (Homebrew toolchain), Rust stable, Python 3.11–3.12,
and [`uv`](https://github.com/astral-sh/uv) for Python dependency
management.

```bash
brew install ffmpeg gifski
uv sync
cargo build --release

# Render the default demo (Batman):
make ship
# → out/batman/final.mp4, out/batman/final.gif

# Render any other subject:
make ship SUBJECT=pikachu
# → out/pikachu/final.mp4, out/pikachu/final.gif

# Or render every subject in inputs/ in one shot:
make ship-all
```

Drop your own image at `inputs/<name>.png` (or `.jpg`) and
`make ship SUBJECT=<name>` will take it from there.

---

## How it works

Two halves connected by a CSV file: a Python preprocessor turns an image
into Fourier coefficients, then a Rust renderer turns those coefficients
into frames.

```
image.png  ──►  silhouette mask  ──►  ordered points  ──►  Fourier coeffs
                                                                │
                                                                ▼
                                                          coeffs.csv
                                                                │
                                                                ▼
frame_0000.png  ◄──  tiny-skia render  ◄──  inverse DFT eval ◄──┘
frame_0001.png
...
frame_1049.png  ──►  ffmpeg ──► final.mp4
                ──►  gifski ──► final.gif
```

**Preprocessor** (`preprocess/`):

1. **Image → silhouette mask** — [`rembg`](https://github.com/danielgatis/rembg)'s
   U2Net model separates subject from background. A threshold fallback
   handles flat-colored vector inputs where the learned model fragments.
2. **Mask → ordered contour** — the outer boundary is extracted with
   OpenCV, disjoint pieces are stitched with invisible jump-segments,
   and the path is closed back on itself.
3. **Contour → 2,048 evenly-spaced points** — scipy `splprep`/`splev`
   resamples uniformly along arc length so the pen moves at constant
   visual speed.
4. **Points → coefficients** — `numpy.fft.fft`, normalized and sorted by
   amplitude so the largest contributors come first.
5. **CSV** — the locked `k, re, im` schema, with a round-then-resort step
   that makes the Rust loader's ordering match the Python producer's
   ordering byte-for-byte.

**Renderer** (`src/`):

6. **CSV → frames** — [`src/main.rs`](src/main.rs) loads the coefficients;
   [`src/render.rs`](src/render.rs) evaluates the inverse DFT
   ([`src/dft.rs:evaluate_at`](src/dft.rs)) once for the head of the trace
   and again for a short tail behind it.
   [`tiny-skia`](https://crates.io/crates/tiny-skia) paints the result, plus
   the rotating epicycle apparatus on top.
7. **Frames → MP4 + GIF** — ffmpeg encodes libx264/yuv420p/faststart at
   CRF 18, gifski produces a 600px GIF. Both gated by assertion scripts
   that refuse to ship if codec, dimensions, duration, or file size drift
   from spec.

---

## The math, briefly

Any closed curve traced over time is a periodic complex-valued function
`f(t)`, mapping `t ∈ [0, 1)` to a point in the plane. Fourier showed that
every such function decomposes into a sum of pure rotations:

```
f(t) = Σ c_k · exp(i · k · 2π · t)
```

Each complex coefficient `c_k` describes one rotation; the integer `k`
indexes its frequency. The magnitude `|c_k|` is the arrow's length, the
argument `arg(c_k)` is its starting phase, and `k` is how many times per
period it spins. Adding the arrows tip-to-tail gives a chain whose
endpoint, plotted as `t` advances, draws the original curve. Negative and
positive `k` are independent terms — they spin opposite directions, and
most real images need both halves of the spectrum to close cleanly.

The DFT is hand-rolled in [`src/dft.rs`](src/dft.rs) rather than calling a
black-box FFT, because at N=2,048 the loop reads better than the
optimization. At 30fps for 35 seconds that's just over a million
coefficient evaluations per render — a few minutes on a laptop.

---

## License & credits

MIT — see [LICENSE](LICENSE).

Batman © DC Comics, Pikachu © Nintendo/The Pokémon Company, and Shego
(from *Kim Possible*) © Disney. Used here for non-commercial
personal/educational purposes (fair use). The pipeline is general-purpose
and works on any image with a clean silhouette — point it at your own
input.
