"""TrOCR adapter (HuggingFace VisionEncoderDecoderModel)."""

from __future__ import annotations

import time
from typing import Any, Optional

from PIL import Image

from rx_ocr.models.base import BaseRecognizer, PredictionResult, register_recognizer


@register_recognizer("trocr")
class TrOCRRecognizer(BaseRecognizer):
    """Adapter for microsoft/trocr-* and fine-tuned TrOCR checkpoints."""

    def __init__(
        self,
        model_id_or_path: str = "microsoft/trocr-base-handwritten",
        device: Optional[str] = None,
        max_new_tokens: int = 32,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_id_or_path=model_id_or_path, device=device, **kwargs)
        self.max_new_tokens = max_new_tokens
        self.processor = None
        self.model = None

    def load(self) -> None:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = TrOCRProcessor.from_pretrained(self.model_id_or_path)
        self.model = VisionEncoderDecoderModel.from_pretrained(self.model_id_or_path)
        self.model.to(self.device)
        self.model.eval()
        self._loaded = True

    def predict_one(self, image: Image.Image) -> PredictionResult:
        import torch

        if not self._loaded:
            self.load()
        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        pixel_values = self.processor(images=rgb, return_tensors="pt").pixel_values.to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                pixel_values,
                max_new_tokens=self.max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
            )
        text = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0].strip()
        confidence: Optional[float] = None
        seq_scores = getattr(outputs, "sequences_scores", None)
        if seq_scores is not None:
            confidence = float(torch.exp(seq_scores[0]).item())
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(raw_text=text, confidence=confidence, latency_ms=latency_ms)
