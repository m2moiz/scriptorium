"""CSV writer for the Rust renderer.

LOCKED schema (verified against src/path.rs::load_coeffs):
    Header: k,re,im   (literal lowercase, no spaces)
    Data:   <int>,<float:.9f>,<float:.9f>
    NO `#` comment line — Rust csv::Reader does NOT skip it.

Precision history:
    .6f was originally chosen for human-readable diff; with ML-backend
    contours producing many tiny near-equal amplitudes (e.g., rembg masks),
    6-decimal rounding can cause adjacent magnitudes to flip ordering,
    triggering the Rust loader's strict-descending check. Bumped to .9f
    (sub-nanometer in normalized canvas units — well under any visual gate)
    while still re-verifying sort against the rounded magnitudes the Rust
    loader will actually see (defense in depth).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .coeffs import CoefficientSet

WRITE_PRECISION = 9


def write_csv(coeffs: CoefficientSet, path: Path) -> None:
    """Write the coeff set to `path`. Overwrites if present."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # TS-04 invariant check on the in-memory complex coeffs.
    mags = np.abs(coeffs.cs)
    if not np.all(mags[:-1] >= mags[1:] - 1e-12):
        raise RuntimeError("write_csv: refusing to write unsorted coeffs (TS-04)")

    # Defense-in-depth: rounding to WRITE_PRECISION decimals can flip the
    # magnitude order of adjacent near-equal coefficients (common with ML
    # backends that produce many tiny rembg-mask harmonics). Re-sort by the
    # *rounded* magnitudes — the same magnitudes the Rust loader will compute
    # from the written CSV — to guarantee strict-descending order on disk.
    rounded_re = np.round(coeffs.cs.real, WRITE_PRECISION)
    rounded_im = np.round(coeffs.cs.imag, WRITE_PRECISION)
    rounded_mags = np.hypot(rounded_re, rounded_im)
    if not np.all(rounded_mags[:-1] >= rounded_mags[1:] - 1e-15):
        # Stable re-sort by rounded magnitude descending.
        order = np.argsort(-rounded_mags, kind="stable")
        ks = coeffs.ks[order]
        rounded_re = rounded_re[order]
        rounded_im = rounded_im[order]
    else:
        ks = coeffs.ks

    fmt = f"{{:.{WRITE_PRECISION}f}}"
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["k", "re", "im"])
        for k, re, im in zip(ks, rounded_re, rounded_im, strict=True):
            w.writerow([int(k), fmt.format(float(re)), fmt.format(float(im))])
