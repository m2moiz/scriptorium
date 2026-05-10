"""BiRefNetSegmenter — high-quality matting via ZhengPeng7/BiRefNet_lite.

MPS-aware (Apple Silicon) with CPU fallback on MPS runtime errors. Uses
.float() not .half() per RESEARCH §3.2. Lazy-imports torch/transformers
(Pitfall 7).
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from .base import assert_nonempty_mask

# CONTEXT discretion: default to lite (~180 MB) per RESEARCH Pitfall 10.
DEFAULT_MODEL_ID = "ZhengPeng7/BiRefNet_lite"
INPUT_SIZE = (1024, 1024)


class BiRefNetSegmenter:
    name = "birefnet"

    def __init__(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        try:
            import torch
            from torchvision import transforms
            from transformers import AutoModelForImageSegmentation
        except ImportError as e:
            raise RuntimeError(
                "Backend 'birefnet' requires extra dependencies. "
                "Run: uv add 'fourier-preprocess[birefnet]'"
            ) from e

        self._torch = torch
        self._device = self._select_device(torch)

        self._model = AutoModelForImageSegmentation.from_pretrained(
            model_id, trust_remote_code=True
        )
        # MPS rule (RESEARCH §3.2): .float() always, NEVER .half().
        self._model = self._model.to(self._device).float()
        self._model.eval()
        torch.set_float32_matmul_precision("high")
        self._tfm = transforms.Compose(
            [
                transforms.Resize(INPUT_SIZE),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    @staticmethod
    def _select_device(torch) -> str:
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def segment(self, image: np.ndarray) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        rgb = image[..., :3] if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        h, w = rgb.shape[:2]
        pil = Image.fromarray(rgb)
        x = self._tfm(pil).unsqueeze(0).to(self._device)

        try:
            with torch.no_grad():
                logits = self._model(x)[-1].sigmoid()
        except RuntimeError as e:
            # Common MPS placeholder/dtype errors — fall back to CPU.
            if self._device == "mps" and "MPS" in str(e):
                warnings.warn(
                    f"BiRefNet MPS execution failed ({e}); falling back to CPU.",
                    stacklevel=2,
                )
                self._model = self._model.to("cpu")
                self._device = "cpu"
                x = x.to("cpu")
                with torch.no_grad():
                    logits = self._model(x)[-1].sigmoid()
            else:
                raise

        mask_low = logits[0, 0].cpu().numpy()
        mask = cv2.resize(mask_low, (w, h), interpolation=cv2.INTER_LINEAR)
        bool_mask = mask > 0.5
        assert_nonempty_mask(bool_mask, self.name)
        return bool_mask
