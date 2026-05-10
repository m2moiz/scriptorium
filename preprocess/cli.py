"""CLI entry point.

Usage examples:
  uv run python -m preprocess inputs/sig.png
  uv run python -m preprocess inputs/sig.png --backend threshold --debug-contours
  uv run python -m preprocess photo.jpg --backend clipseg --prompt "the dog"

Schema produced (locked, see src/path.rs):
  Header: k,re,im
  N=2048 data rows, sorted by |c_k| descending, unit-circle normalized, y-axis-up.
  NO `#` comment line — Rust loader does not skip it (verified in 03-CONTEXT.md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from preprocess.pipeline import Pipeline
from preprocess.segment import BACKENDS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="preprocess",
        description=(
            "Convert an image into a Fourier-coefficient CSV for the Fourier-Drawing Rust renderer."
        ),
    )
    p.add_argument("image_path", type=Path, help="Input image (PNG/JPG/RGBA OK)")
    p.add_argument(
        "--backend",
        choices=sorted(BACKENDS.keys()),
        default="auto",
        help="Segmentation backend (default: auto)",
    )
    p.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Required for --backend clipseg: text describing the subject.",
    )
    p.add_argument(
        "--debug-contours",
        action="store_true",
        help="Write <basename>.debug.png with contours overlaid (PRE-04).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override CSV output path. Default: <input_dir>/<basename>.coeffs.csv",
    )
    return p


def _load_image(path: Path) -> np.ndarray:
    """Load as RGB or RGBA uint8 ndarray. cv2 returns BGR(A); we swap to RGB(A)."""
    if not path.exists():
        raise RuntimeError(f"Input image not found: {path}")
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Failed to decode image: {path}")
    if img.ndim == 2:
        return img  # grayscale
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Validate clipseg prompt at the CLI layer (CONTEXT decision).
    if args.backend == "clipseg" and not args.prompt:
        print(
            "ERROR: --backend clipseg requires --prompt 'text describing the subject'",
            file=sys.stderr,
        )
        return 2

    if args.output is None:
        out_csv = args.image_path.with_suffix("").parent / (args.image_path.stem + ".coeffs.csv")
    else:
        out_csv = args.output

    debug_path = None
    if args.debug_contours:
        debug_path = args.image_path.with_suffix("").parent / (args.image_path.stem + ".debug.png")

    try:
        image = _load_image(args.image_path)
        result = Pipeline(backend=args.backend, prompt=args.prompt).run(
            image,
            output_csv=out_csv,
            debug_overlay_path=debug_path,
        )
    except (RuntimeError, NotImplementedError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"wrote {result.csv_path}")
    if result.debug_path is not None:
        print(f"wrote {result.debug_path}")
    return 0
