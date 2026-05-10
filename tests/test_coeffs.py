"""Phase 3 plan 02 — Fourier coefficient computation."""

import numpy as np

from preprocess.coeffs import compute_coefficients


def test_unit_circle_has_c1_dominant():
    """PRE-05 mathematical assertion: synthetic circle -> |c_1| ~ 1, others ~ 0."""
    n = 2048
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # Image-y-down convention: pretend this is a contour from cv2 (y increases downward).
    # The y-flip inside compute_coefficients undoes this to unit-circle-y-up.
    xs = 50.0 + 30.0 * np.cos(t)
    ys = 50.0 - 30.0 * np.sin(t)  # y-down -> trace in image coords

    pts = np.column_stack([xs, ys])
    cs = compute_coefficients(pts)

    idx_k1 = int(np.where(cs.ks == 1)[0][0])
    idx_k0 = int(np.where(cs.ks == 0)[0][0])
    mag_k1 = abs(cs.cs[idx_k1])
    mag_k0 = abs(cs.cs[idx_k0])

    assert abs(mag_k1 - 1.0) < 1e-3, f"|c_1| should be ~1.0, got {mag_k1}"
    assert mag_k0 < 1e-9, f"|c_0| should be ~0, got {mag_k0}"

    other = np.abs(cs.cs).copy()
    other[idx_k1] = 0
    other[idx_k0] = 0
    assert other.max() < 0.05, f"non-circle coeffs too large: max={other.max()}"


def test_amplitude_descending_sort_invariant():
    n = 1024
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs = np.cos(t) + 0.3 * np.cos(3 * t)
    ys = np.sin(t) + 0.3 * np.sin(3 * t)
    cs = compute_coefficients(np.column_stack([xs, ys]))
    mags = np.abs(cs.cs)
    assert np.all(mags[:-1] >= mags[1:] - 1e-12)


def test_signed_k_mapping_includes_negatives():
    n = 256
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([np.cos(t), -np.sin(t)])
    cs = compute_coefficients(pts)
    assert (cs.ks < 0).any(), "expected some negative signed frequencies"
    assert (cs.ks >= 0).any(), "expected some non-negative signed frequencies"
