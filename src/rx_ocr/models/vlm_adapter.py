"""Compact open-weight Vision-Language Model (VLM) adapter for prescription OCR."""

from __future__ import annotations

import time
from typing import Any, Optional

from PIL import Image

from rx_ocr.models.base import BaseRecognizer, PredictionResult, register_recognizer

DEFAULT_PROMPT = (
    "Transcribe the single handwritten medicine name in this image. "
    "Output ONLY the medicine name, with no extra words or punctuation."
)


@register_recognizer("vlm")
class VLMRecognizer(BaseRecognizer):
    """Adapter for compact open-weight VLMs (e.g., Qwen2-VL-2B-Instruct)."""

    def __init__(
        self,
        model_id_or_path: str = "Qwen/Qwen2-VL-2B-Instruct",
        device: Optional[str] = None,
        prompt: str = DEFAULT_PROMPT,
        max_new_tokens: int = 32,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_id_or_path=model_id_or_path, device=device, **kwargs)
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.processor = None
        self.model = None

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as AutoVLMModel
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLMModel

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(self.model_id_or_path)
        self.model = AutoVLMModel.from_pretrained(
            self.model_id_or_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()
        self._loaded = True

    def predict_one(self, image: Image.Image) -> PredictionResult:
        import torch

        if not self._loaded:
            self.load()
        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_prompt], images=[rgb], padding=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        trimmed = generated_ids[:, inputs.input_ids.shape[1] :]
        output_text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(raw_text=output_text, confidence=None, latency_ms=latency_ms)
