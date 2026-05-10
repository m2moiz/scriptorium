"""End-to-end pipeline: image -> mask -> contours -> stitched -> resampled -> coeffs -> CSV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .coeffs import CoefficientSet, compute_coefficients
from .contours import extract_contours, stitch_contours
from .csv_writer import write_csv
from .debug import render_debug_overlay
from .resample import arc_length_resample
from .segment import resolve_backend

N_SAMPLES = 2048


@dataclass(frozen=True)
class PipelineResult:
    csv_path: Path
    debug_path: Path | None
    coeffs: CoefficientSet


class Pipeline:
    def __init__(self, backend: str = "auto", *, prompt: str | None = None) -> None:
        self.backend_name = backend
        self.prompt = prompt

    def run(
        self,
        image: np.ndarray,
        *,
        output_csv: Path,
        debug_overlay_path: Path | None = None,
    ) -> PipelineResult:
        seg = resolve_backend(self.backend_name, prompt=self.prompt)
        mask = seg.segment(image)

        contours = extract_contours(mask)
        stitched, is_jump = stitch_contours(contours)
        cx = float(stitched[:, 0].mean())
        cy = float(stitched[:, 1].mean())

        resampled = arc_length_resample(stitched, n=N_SAMPLES)
        cs = compute_coefficients(resampled)
        write_csv(cs, output_csv)

        if debug_overlay_path is not None:
            render_debug_overlay(
                image=image,
                contours=contours,
                stitched_pts=stitched,
                is_jump=is_jump,
                centroid_xy=(cx, cy),
                output_path=debug_overlay_path,
            )

        return PipelineResult(
            csv_path=output_csv,
            debug_path=debug_overlay_path,
            coeffs=cs,
        )
