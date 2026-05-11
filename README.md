# Scriptorium

[![CI](https://github.com/m2moiz/scriptorium/actions/workflows/ci.yml/badge.svg)](https://github.com/m2moiz/scriptorium/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/rust-2024-orange.svg)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A small scribe of curves. Silhouettes drawn by 4,096 rotating arrows — math
made visible, one frame at a time.

<table width="100%">
  <tr>
    <td align="center" width="33%"><b>Batman</b></td>
    <td align="center" width="33%"><b>Pikachu</b></td>
    <td align="center" width="33%"><b>Shego</b></td>
  </tr>
  <tr>
    <td width="33%"><img src="docs/screenshots/batman.gif" width="100%" alt="Batman silhouette traced by Fourier epicycles" /></td>
    <td width="33%"><img src="docs/screenshots/pikachu.gif" width="100%" alt="Pikachu silhouette traced by Fourier epicycles" /></td>
    <td width="33%"><img src="docs/screenshots/shego.gif" width="100%" alt="Shego silhouette traced by Fourier epicycles" /></td>
  </tr>
</table>

I wanted to *see* the discrete Fourier transform, not just compute it. So I
built a thing that does. Each arrow above is one term in a Fourier series.
They spin at fixed frequencies, tip-to-tail, and the point at the end of the
chain traces out the image — one frame at a time, the way Fourier intended.

## Try it

```bash
brew install ffmpeg gifski
uv sync
cargo build --release

make ship                       # Batman, the default
make ship SUBJECT=pikachu       # any other subject under inputs/
make ship-all                   # render the whole gallery
```

Drop your own image at `inputs/<name>.png` (or `.jpg`) and `make ship` will
take it from there. A render is ~3 minutes per subject on an M-series Mac
and produces an MP4 + GIF in `out/<name>/`. Anything with a clean foreground
works — photos, vector art, line drawings.

Requirements: macOS, Rust stable, Python 3.12, and
[`uv`](https://github.com/astral-sh/uv) for Python deps.

## How it works

Rust does the rendering, Python does the preprocessing. They communicate
through a CSV file — `coeffs.csv`, three columns, ~4,000 rows. That CSV is
the entire interface between the two halves, which means you can `cat` it
to see what one half handed to the other, swap either side independently,
or feed coefficients from somewhere else entirely.

<p align="center">
  <img src="docs/diagrams/pipeline.svg" alt="Pipeline diagram: Python preprocesses image into coeffs.csv; Rust reads it and produces MP4 + GIF" width="95%" />
</p>

<sub>Source: <a href="docs/diagrams/pipeline.d2"><code>docs/diagrams/pipeline.d2</code></a> — rendered with <a href="https://d2lang.com">d2</a>.</sub>

The two halves are honest about their boundaries. `rembg` runs a neural
segmentation model (U2Net) when the input is a photograph; for flat-coloured
cartoons with strong outlines, Otsu thresholding handles the shape more
cleanly than the learned model — Pikachu's ears stay connected to his head.
The contour gets resampled to 2,048 points uniformly along arc length so the
pen moves at constant visual speed instead of constant point spacing. numpy's
FFT lifts that to ~4,000 Fourier coefficients, sorted by amplitude.

On the Rust side, the inverse DFT is hand-rolled in
[`src/dft.rs`](src/dft.rs). I wrote it that way because `numpy.fft.ifft`
doesn't easily give you the partial sum at an arbitrary `t` — and the partial
sum at an arbitrary `t` is *the entire point* of this visualization. The
trace catches up to the pen frame by frame, and you watch the partial-sum
approximation converge. [`tiny-skia`](https://crates.io/crates/tiny-skia)
paints 1,080×1,080 frames with no GPU dependency — pure-Rust software
rendering, identical pixels on every machine. ffmpeg encodes the MP4
(libx264, CRF 18); gifski encodes the GIF with a per-frame palette and a
hard 5 MB cap so it stays embeddable in this README.

## The math, briefly

Any closed curve traced over time is a periodic complex-valued function
`f(t)`, mapping `t ∈ [0, 1)` to a point in the plane. Fourier's theorem says
every such function is a sum of pure rotations:

```
f(t) = Σ c_k · exp(i · k · 2π · t)
```

Each `c_k` is one rotating arrow. `|c_k|` is its length, `arg(c_k)` is its
starting phase, `k` is how many times per period it spins. Negative and
positive `k` spin opposite directions, and most real images need both halves
of the spectrum to close cleanly. Add them tip-to-tail and the endpoint
draws the curve.

The DFT specialises this for a discrete set of points; the inverse DFT then
turns those coefficients back into a continuous function you can sample at
any `t`. That's what the renderer does, 1,025 times per frame, 1,050 times
per render — about 1.08 million coefficient evaluations to produce a single
35-second GIF.

## License & credits

MIT — see [LICENSE](LICENSE).

Batman © DC Comics, Pikachu © Nintendo / The Pokémon Company, and Shego
(from *Kim Possible*) © Disney. Used here for non-commercial personal /
educational purposes under fair use.
