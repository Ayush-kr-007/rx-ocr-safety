"""PARSeq scene/handwriting text recognition adapter."""

from __future__ import annotations

import time
from typing import Any, Optional

from PIL import Image

from rx_ocr.models.base import BaseRecognizer, PredictionResult, register_recognizer


@register_recognizer("parseq")
class PARSeqRecognizer(BaseRecognizer):
    """Adapter for baudm/parseq (or local PARSeq weights)."""

    def __init__(
        self,
        model_id_or_path: str = "baudm/parseq",
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_id_or_path=model_id_or_path, device=device, **kwargs)
        self.model = None
        self.transform = None

    def load(self) -> None:
        from pathlib import Path

        import torch
        from torchvision import transforms as T

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights_path = Path(self.model_id_or_path)
        local_repo = weights_path / "parseq_repo"
        local_ckpt = weights_path / "parseq_state.pt"
        if weights_path.is_file():
            local_ckpt = weights_path
            local_repo = weights_path.parent / "parseq_repo"

        if local_repo.exists() and local_ckpt.exists():
            self.model = torch.hub.load(
                str(local_repo), "parseq", source="local", pretrained=False
            )
            state = torch.load(local_ckpt, map_location=self.device)
            self.model.load_state_dict(state)
        elif local_ckpt.exists():
            self.model = torch.hub.load(
                "baudm/parseq", "parseq", pretrained=False, trust_repo=True
            )
            state = torch.load(local_ckpt, map_location=self.device)
            self.model.load_state_dict(state)
        else:
            self.model = torch.hub.load(
                "baudm/parseq", "parseq", pretrained=True, trust_repo=True
            )

        self.model = self.model.eval().to(self.device)
        img_size = tuple(self.model.hparams.img_size)
        self.transform = T.Compose(
            [
                T.Resize(img_size, T.InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(0.5, 0.5),
            ]
        )
        self._loaded = True

    def predict_one(self, image: Image.Image) -> PredictionResult:
        import torch

        if not self._loaded:
            self.load()
        t0 = time.perf_counter()
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = logits.softmax(-1)
            preds, probs_out = self.model.tokenizer.decode(probs)
        text = preds[0].strip()
        confidence = float(probs_out[0].mean().item()) if len(probs_out) > 0 else None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(raw_text=text, confidence=confidence, latency_ms=latency_ms)
