"""FFT coefficient computation with normalization, sort, invariant checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CoefficientSet:
    ks: np.ndarray  # int64, signed frequencies, len N
    cs: np.ndarray  # complex128, amplitude-descending sorted, len N

    def __len__(self) -> int:
        return len(self.ks)


def compute_coefficients(points: np.ndarray) -> CoefficientSet:
    """Centroid-center, y-flip, max-radius normalize, FFT, signed-k map, amplitude sort.

    Args:
        points: (N, 2) float — uniformly arc-length-resampled, closed loop, image coords.

    Returns:
        CoefficientSet with ks (signed) and cs (amplitude-descending, |c_0| ~ 0).

    Pitfalls mitigated: 4 (forgetting /N), 5 (y-flip exactly once), 6 (paired sort).
    """
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"expected (N, 2) array, got {points.shape}")
    n = len(points)
    if n < 4:
        raise ValueError(f"need >= 4 points, got {n}")

    xs = points[:, 0].astype(np.float64).copy()
    ys = points[:, 1].astype(np.float64).copy()

    # 1. Centroid centering -> c_0 ~ 0 (CONTEXT).
    xs -= xs.mean()
    ys -= ys.mean()

    # 2. Y-axis flip (Pitfall 5 — exactly once, here, image-y-down -> unit-circle-y-up).
    ys = -ys

    # 3. Max-radius scaling — guarantee max |z_i| == 1.
    radii = np.sqrt(xs * xs + ys * ys)
    max_r = float(radii.max())
    if max_r <= 0:
        raise ValueError("normalized path has zero radius (degenerate)")
    xs /= max_r
    ys /= max_r

    # 4. Form complex point sequence and FFT (Pitfall 4: /N is critical).
    z = xs + 1j * ys
    c_unsigned = np.fft.fft(z) / n  # length n

    # 5. Signed-frequency mapping: k=0..n//2 stay; k=n//2+1..n-1 -> k-n.
    ks_unsigned = np.arange(n)
    ks_signed = np.where(ks_unsigned <= n // 2, ks_unsigned, ks_unsigned - n).astype(np.int64)

    # 6. Amplitude-descending stable sort, paired (Pitfall 6).
    order = np.argsort(-np.abs(c_unsigned), kind="stable")
    ks_sorted = ks_signed[order]
    cs_sorted = c_unsigned[order]

    # TS-04 self-check (renderer asserts on load).
    mags = np.abs(cs_sorted)
    if not np.all(mags[:-1] >= mags[1:] - 1e-12):
        raise RuntimeError("compute_coefficients: post-sort invariant violation (not desc by |c|)")

    return CoefficientSet(ks=ks_sorted, cs=cs_sorted)
