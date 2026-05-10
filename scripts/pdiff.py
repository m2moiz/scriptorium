#!/usr/bin/env python3
"""Chamfer-distance pixel diff for thin-stroke line art.

Produces:
- score.txt: single float, lower = better. ~0 means identical, 50+ means
  shape-class divergence. Range bounded by ~764 (diagonal of 540x540 down).
- composite.png: 3-panel target | rendered | diff (overlay).

Why Chamfer over RMSE/SSIM/Hu: see PHASE 1 RESEARCH "Pattern 6" + PITFALL 3.
Tolerates 1px misalignment (RMSE doesn't), punishes wrong shapes
(Hu doesn't), fast (SSIM doesn't).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def chamfer_score(a_path: Path, b_path: Path, threshold: int = 128, downscale: int = 2) -> float:
    a = np.array(Image.open(a_path).convert("L"))
    b = np.array(Image.open(b_path).convert("L"))
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if downscale > 1:
        a = a[::downscale, ::downscale]
        b = b[::downscale, ::downscale]
    # "Ink" = darker than threshold. Cream bg luminance ~232; coral trace ~95.
    a_ink = a < threshold
    b_ink = b < threshold
    if not a_ink.any() or not b_ink.any():
        return float("inf")
    dt_a = distance_transform_edt(~a_ink)  # for each non-ink, distance to nearest A-ink
    dt_b = distance_transform_edt(~b_ink)
    # Symmetric mean: forward (B-ink to nearest A-ink) + reverse (A-ink to nearest B-ink)
    forward = float(dt_a[b_ink].mean())
    reverse = float(dt_b[a_ink].mean())
    return 0.5 * (forward + reverse)


def make_composite(a_path: Path, b_path: Path, out_path: Path) -> None:
    """3-panel: target | rendered | diff (red-on-faded-rendered overlay)."""
    a = Image.open(a_path).convert("RGB")
    b = Image.open(b_path).convert("RGB")
    if a.size != b.size:
        b = b.resize(a.size)
    # Diff overlay: faded rendered + bright red where pixels differ
    a_arr = np.array(a)
    b_arr = np.array(b)
    diff_mask = np.abs(a_arr.astype(int) - b_arr.astype(int)).sum(axis=-1) > 30
    overlay = (b_arr * 0.5).astype(np.uint8)
    overlay[diff_mask] = [232, 73, 46]  # TRACE_CORAL — diffs glow coral
    diff_img = Image.fromarray(overlay)
    w, h = a.size
    comp = Image.new("RGB", (w * 3, h), (248, 239, 216))
    comp.paste(a, (0, 0))           # target
    comp.paste(b, (w, 0))           # rendered
    comp.paste(diff_img, (w * 2, 0))  # diff
    comp.save(out_path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("rendered", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--composite-out", type=Path, required=True)
    p.add_argument("--score-out", type=Path, required=True)
    args = p.parse_args()

    args.composite_out.parent.mkdir(parents=True, exist_ok=True)
    args.score_out.parent.mkdir(parents=True, exist_ok=True)

    if not args.target.exists():
        # First-run case: no baseline approved yet (Task 3 of this plan creates them).
        # Write a sentinel score and use rendered-only for composite. Exit 0 — this
        # is not an error, it's the "no baseline yet" state.
        args.score_out.write_text("no-target\n")
        Image.open(args.rendered).save(args.composite_out)
        print(f"pdiff: target {args.target} not found — wrote no-target sentinel", file=sys.stderr)
        return 0

    score = chamfer_score(args.rendered, args.target)
    make_composite(args.target, args.rendered, args.composite_out)
    args.score_out.write_text(f"{score:.4f}\n")
    print(f"pdiff: chamfer={score:.4f} composite={args.composite_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
