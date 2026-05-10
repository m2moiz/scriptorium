"""Backend registry. CLI looks up backends here.

Lazy import discipline: this module imports ONLY classical backends + AutoSegmenter
at top level. ML backend stubs are imported lazily inside resolve_backend so that
`python -m preprocess --help` does not pay the import cost.
"""

from .alpha import AlphaSegmenter
from .auto import AutoSegmenter
from .base import Segmenter, assert_nonempty_mask  # noqa: F401
from .threshold import ThresholdSegmenter

BACKENDS = {
    "auto": AutoSegmenter,
    "alpha": AlphaSegmenter,
    "threshold": ThresholdSegmenter,
    # ML backends resolved lazily — see resolve_backend below.
    "rembg": None,
    "birefnet": None,
    "sam2": None,
    "clipseg": None,
}


def resolve_backend(name: str, *, prompt: str | None = None) -> Segmenter:
    if name == "auto":
        return AutoSegmenter()
    if name == "alpha":
        return AlphaSegmenter()
    if name == "threshold":
        return ThresholdSegmenter()
    if name == "rembg":
        from .rembg_backend import RembgSegmenter

        return RembgSegmenter()
    if name == "birefnet":
        from .birefnet import BiRefNetSegmenter

        return BiRefNetSegmenter()
    if name == "sam2":
        from .sam2 import SAM2Segmenter

        return SAM2Segmenter()
    if name == "clipseg":
        from .clipseg import CLIPSegSegmenter

        return CLIPSegSegmenter(prompt=prompt or "")
    raise RuntimeError(f"Unknown backend '{name}'. Available: {sorted(k for k in BACKENDS)}")
