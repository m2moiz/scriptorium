"""Emit a horizontal triptych [frame_0 | last_frame | absdiff] for visual seam check.

Usage: seam_composite.py FRAME_DIR OUT_PATH

FRAME_DIR contains frame_0000.png .. frame_NNNN.png. We pick the lowest-index
frame as 'first' and the highest-index as 'last'. absdiff is the per-channel
absolute difference (uint8) between them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: seam_composite.py FRAME_DIR OUT_PATH", file=sys.stderr)
        return 2
    frame_dir = Path(argv[1])
    out_path = Path(argv[2])

    frames = sorted(frame_dir.glob("frame_*.png"))
    if len(frames) < 2:
        print(f"need at least 2 frames in {frame_dir}, found {len(frames)}", file=sys.stderr)
        return 1

    first = np.array(Image.open(frames[0]).convert("RGB"))
    last = np.array(Image.open(frames[-1]).convert("RGB"))
    if first.shape != last.shape:
        print(f"shape mismatch: {first.shape} vs {last.shape}", file=sys.stderr)
        return 1

    absdiff = np.abs(first.astype(np.int16) - last.astype(np.int16)).astype(np.uint8)
    triptych = np.concatenate([first, last, absdiff], axis=1)
    Image.fromarray(triptych).save(out_path)
    print(f"wrote {out_path} ({triptych.shape[1]}x{triptych.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
