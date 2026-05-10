"""CLIPSegSegmenter — text-prompt-driven segmentation via CIDAS/clipseg-rd64-refined.

Prompt validation runs BEFORE the heavy import (defense-in-depth: users get the
prompt-required message even when extras ARE installed). Lazy-imports
torch/transformers (Pitfall 7). MPS-aware with CPU fallback on RuntimeError.
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from .base import assert_nonempty_mask

MODEL_ID = "CIDAS/clipseg-rd64-refined"


class CLIPSegSegmenter:
    name = "clipseg"

    def __init__(self, prompt: str) -> None:
        # Validate prompt BEFORE importing heavy deps (CONTEXT decision: defense in depth).
        if not prompt:
            raise RuntimeError("--backend clipseg requires --prompt 'text describing the subject'")
        try:
            import torch
            from transformers import AutoProcessor, CLIPSegForImageSegmentation
        except ImportError as e:
            raise RuntimeError(
                "Backend 'clipseg' requires extra dependencies. "
                "Run: uv add 'fourier-preprocess[clipseg]'"
            ) from e

        self._torch = torch
        self._device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._proc = AutoProcessor.from_pretrained(MODEL_ID)
        # MPS rule (RESEARCH §3.4 / Pitfall 11-style): float32 only.
        self._model = (
            CLIPSegForImageSegmentation.from_pretrained(MODEL_ID).to(self._device).float().eval()
        )
        self._prompt = prompt

    def segment(self, image: np.ndarray) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        rgb = image[..., :3] if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        h, w = rgb.shape[:2]
        pil = Image.fromarray(rgb)
        inputs = self._proc(text=[self._prompt], images=[pil], return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        try:
            with torch.no_grad():
                logits = self._model(**inputs).logits  # [1, 352, 352] or [352, 352]
        except RuntimeError as e:
            if self._device == "mps" and "MPS" in str(e):
                warnings.warn(
                    f"CLIPSeg MPS execution failed ({e}); falling back to CPU.",
                    stacklevel=2,
                )
                self._model = self._model.to("cpu")
                self._device = "cpu"
                inputs = {k: v.to("cpu") for k, v in inputs.items()}
                with torch.no_grad():
                    logits = self._model(**inputs).logits
            else:
                raise

        # Squeeze any leading batch dim, then sigmoid -> resize to source size.
        prob = logits.sigmoid().squeeze().cpu().numpy()
        if prob.ndim != 2:
            # Defensive: if model returns multi-prompt output, take first.
            prob = prob[0]
        mask = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        bool_mask = mask > 0.5
        assert_nonempty_mask(bool_mask, self.name)
        return bool_mask
