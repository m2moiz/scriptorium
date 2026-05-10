"""SAM2Segmenter.

Two install paths:

  Primary (preferred on macOS):
      uv add 'fourier-preprocess[sam2-coreml]'
      Uses Apple's CoreML port `apple/coreml-sam2-tiny` from HuggingFace.
      Native Apple Silicon, no MPS issues, ~155 MB compiled .mlpackage.

  Fallback (Linux + CUDA, or experimental on Apple Silicon):
      uv add 'fourier-preprocess[sam2-meta]'
      uv pip install 'git+https://github.com/facebookresearch/sam2.git'
      Uses Meta's official PyTorch + SAM2AutomaticMaskGenerator.
      Apple Silicon MPS is broken (issue facebookresearch/sam2#687) — falls
      back to CPU automatically; expect ~30s/image.

The constructor probes for the CoreML path first, then falls back to the Meta
path. If neither is installed (or both fail), raises with both install
instructions and the captured underlying errors.

Caveat: the Apple CoreML SAM2 port has an evolving I/O schema. If the decoder
input/output keys differ from this driver's assumptions at runtime, the user
should fall back to sam2-meta until this driver is updated against the current
README of apple/coreml-sam2-tiny.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from .base import assert_nonempty_mask

COREML_REPO = "apple/coreml-sam2-tiny"


class SAM2Segmenter:
    name = "sam2"

    def __init__(self) -> None:
        # Try CoreML path first.
        coreml_err: Exception | None = None
        try:
            self._impl: object = _CoreMLSam2Impl()
            return
        except (ImportError, RuntimeError) as e:
            coreml_err = e

        # Fallback to Meta path.
        meta_err: Exception | None = None
        try:
            self._impl = _MetaSam2Impl()
            return
        except (ImportError, RuntimeError) as e:
            meta_err = e

        raise RuntimeError(
            "Backend 'sam2' requires one of two extras:\n"
            "  uv add 'fourier-preprocess[sam2-coreml]'  (preferred on macOS)\n"
            "  uv add 'fourier-preprocess[sam2-meta]'     (PyTorch; Apple Silicon MPS-flaky)\n"
            "    plus: uv pip install 'git+https://github.com/facebookresearch/sam2.git'\n"
            f"CoreML attempt failed with: {type(coreml_err).__name__}: {coreml_err}\n"
            f"Meta attempt failed with:   {type(meta_err).__name__}: {meta_err}"
        )

    def segment(self, image: np.ndarray) -> np.ndarray:
        mask = self._impl.segment(image)  # type: ignore[attr-defined]
        assert_nonempty_mask(mask, self.name)
        return mask


# ----------------------------------------------------------------------------
# Apple CoreML SAM2 implementation
# ----------------------------------------------------------------------------


class _CoreMLSam2Impl:
    def __init__(self) -> None:
        # Lazy imports.
        try:
            import coremltools as ct
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise ImportError(
                "sam2-coreml extras not installed: coremltools or huggingface_hub missing"
            ) from e

        # Download the CoreML package on first run; cached afterward in HF cache.
        self._model_dir = snapshot_download(repo_id=COREML_REPO)

        # Locate the image encoder and prompt-encoder/mask-decoder mlpackages.
        encoder_path = self._find_mlpackage(Path(self._model_dir), "ImageEncoder")
        decoder_path = self._find_mlpackage(Path(self._model_dir), "PromptEncoder_MaskDecoder")
        self._encoder = ct.models.MLModel(str(encoder_path))
        self._decoder = ct.models.MLModel(str(decoder_path))

    @staticmethod
    def _find_mlpackage(root: Path, hint: str) -> Path:
        # Match any .mlpackage whose name contains `hint` (case-insensitive).
        for p in Path(root).rglob("*.mlpackage"):
            if hint.lower() in p.name.lower():
                return p
        raise RuntimeError(
            f"Could not find a .mlpackage matching '{hint}' inside {root}. "
            "The apple/coreml-sam2-tiny repo layout may have changed; "
            "check its README and update preprocess/segment/sam2.py."
        )

    def segment(self, image: np.ndarray) -> np.ndarray:
        import cv2

        rgb = image[..., :3] if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        h, w = rgb.shape[:2]

        # SAM2 image encoder expects 1024x1024 NCHW float32 in [0,1].
        encoder_input = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR)
        encoder_input = encoder_input.astype(np.float32) / 255.0
        encoder_input = encoder_input.transpose(2, 0, 1)[None, ...]
        emb = self._encoder.predict({"image": encoder_input})

        # Apple's CoreML port does NOT ship an AutomaticMaskGenerator-equivalent
        # at the mlpackage level — drive the decoder over a sparse 8x8 prompt
        # grid and pick the largest connected mask. Matches CONTEXT's
        # "AutomaticMaskGenerator + largest mask" decision.
        best_mask: np.ndarray | None = None
        best_area = -1
        for gy in np.linspace(0.1, 0.9, 8):
            for gx in np.linspace(0.1, 0.9, 8):
                point_coords = np.array([[gx * 1024, gy * 1024]], dtype=np.float32)[None]
                point_labels = np.array([[1]], dtype=np.int32)
                try:
                    out = self._decoder.predict(
                        {
                            "image_embeddings": emb["image_embeddings"],
                            "point_coords": point_coords,
                            "point_labels": point_labels,
                        }
                    )
                except Exception as e:
                    raise RuntimeError(
                        "Apple CoreML SAM2 decoder API mismatch — input keys differ "
                        "from this implementation's assumptions. Fall back to "
                        "uv add 'fourier-preprocess[sam2-meta]' for now, or update "
                        "preprocess/segment/sam2.py against apple/coreml-sam2-tiny's "
                        f"current README. Underlying: {type(e).__name__}: {e}"
                    ) from e
                mask_low = self._extract_mask_from_outputs(out)
                area = int(mask_low.sum())
                if area > best_area:
                    best_area = area
                    best_mask = mask_low

        if best_mask is None or best_area <= 0:
            raise RuntimeError("SAM2 (CoreML) produced no non-empty masks.")
        # Resize back to original H,W
        mask = cv2.resize(best_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        return mask > 0

    @staticmethod
    def _extract_mask_from_outputs(out: dict) -> np.ndarray:
        # Return the largest 2D bool-ish output we find.
        for v in out.values():
            arr = np.asarray(v).squeeze()
            if arr.ndim == 2:
                return arr > 0  # logits or sigmoid-thresholded
        raise RuntimeError("could not locate 2D mask in CoreML decoder output")


# ----------------------------------------------------------------------------
# Meta PyTorch SAM2 implementation (fallback)
# ----------------------------------------------------------------------------


class _MetaSam2Impl:
    """Meta's facebookresearch/sam2 path. Pitfall 11: MPS broken; auto CPU fallback."""

    def __init__(self) -> None:
        try:
            import torch
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            from sam2.build_sam import build_sam2
        except ImportError as e:
            raise ImportError(
                "sam2-meta extras not installed: torch or sam2 missing. "
                "Run: uv add 'fourier-preprocess[sam2-meta]' && "
                "uv pip install 'git+https://github.com/facebookresearch/sam2.git'"
            ) from e

        self._torch = torch
        # Pitfall 11: MPS placeholder bug. Default to CPU on Apple Silicon.
        if torch.backends.mps.is_available():
            warnings.warn(
                "SAM2 (Meta) on Apple Silicon: MPS has known issues "
                "(facebookresearch/sam2#687). Using CPU; expect ~30s/image. "
                "Use sam2-coreml for native Apple Silicon performance.",
                stacklevel=2,
            )
            device = "cpu"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

        # Caller is responsible for sam2.1_hiera_tiny.pt checkpoint download
        # per facebookresearch/sam2 README.
        try:
            sam = build_sam2(
                "configs/sam2.1/sam2.1_hiera_t.yaml",
                "checkpoints/sam2.1_hiera_tiny.pt",
                device=device,
            )
        except FileNotFoundError as e:
            raise RuntimeError(
                "SAM2 (Meta) checkpoint missing. Download per facebookresearch/sam2 README:\n"
                "  cd checkpoints && bash download_ckpts.sh\n"
                f"Original error: {e}"
            ) from e

        self._gen = SAM2AutomaticMaskGenerator(sam)

    def segment(self, image: np.ndarray) -> np.ndarray:
        with self._torch.inference_mode():
            masks = self._gen.generate(image[..., :3] if image.ndim == 3 else image)
        if not masks:
            raise RuntimeError("SAM2 (Meta) produced no masks.")
        best = max(masks, key=lambda m: m["area"])
        return best["segmentation"].astype(bool)
