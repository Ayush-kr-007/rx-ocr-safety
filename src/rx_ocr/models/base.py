"""Base recognizer interface and model factory."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence

if TYPE_CHECKING:
    from PIL import Image


@dataclass
class PredictionResult:
    """Single-image OCR prediction output."""

    raw_text: str
    confidence: Optional[float] = None
    latency_ms: float = 0.0


class BaseRecognizer(ABC):
    """Abstract base class for open-weight handwriting recognition models."""

    def __init__(self, model_id_or_path: str, device: Optional[str] = None, **kwargs: Any) -> None:
        self.model_id_or_path = model_id_or_path
        self.device = device
        self.kwargs = kwargs
        self._loaded = False

    @abstractmethod
    def load(self) -> None:
        """Load model weights and processor onto the target device."""

    @abstractmethod
    def predict_one(self, image: Image.Image) -> PredictionResult:
        """Run inference on a single PIL image."""

    def predict_batch(self, images: Sequence[Image.Image]) -> List[PredictionResult]:
        """Run inference on a sequence of PIL images."""
        if not self._loaded:
            self.load()
        results: List[PredictionResult] = []
        for img in images:
            t0 = time.perf_counter()
            res = self.predict_one(img)
            if res.latency_ms == 0.0:
                res.latency_ms = (time.perf_counter() - t0) * 1000.0
            results.append(res)
        return results


_REGISTRY: Dict[str, Callable[..., BaseRecognizer]] = {}


def register_recognizer(name: str):
    """Decorator to register a recognizer backend."""

    def _decorator(cls: Callable[..., BaseRecognizer]):
        _REGISTRY[name.lower()] = cls
        return cls

    return _decorator


def build_recognizer(
    backend: str,
    model_id_or_path: str,
    device: Optional[str] = None,
    **kwargs: Any,
) -> BaseRecognizer:
    """Instantiate a registered recognizer backend."""
    # Ensure built-in adapters are imported and registered
    from rx_ocr.models import parseq_adapter, trocr_adapter, vlm_adapter  # noqa: F401

    key = backend.lower()
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown backend '{backend}'. Available: {available}")
    return _REGISTRY[key](model_id_or_path=model_id_or_path, device=device, **kwargs)
