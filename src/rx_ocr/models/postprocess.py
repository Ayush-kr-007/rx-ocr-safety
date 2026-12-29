"""Safety-aware lexicon post-processing for OCR predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rx_ocr.data.lexicon import MedicineLexicon, normalize_medicine_name


@dataclass
class PostprocessResult:
    """Result after lexicon matching and safety thresholding."""

    prediction: str
    raw_text: str
    matched_lexicon: bool
    match_score: float
    abstained: bool = False


def postprocess_prediction(
    raw_text: str,
    lexicon: Optional[MedicineLexicon],
    fuzzy_cutoff: float = 80.0,
    abstain_on_low_confidence: bool = False,
    confidence: Optional[float] = None,
    min_confidence: float = 0.0,
) -> PostprocessResult:
    """Map raw OCR text to a lexicon entry only when similarity exceeds fuzzy_cutoff.

    If abstain_on_low_confidence is True and confidence < min_confidence,
    returns 'ABSTAIN' to avoid a dangerous valid-medicine substitution.
    """
    cleaned = normalize_medicine_name(raw_text)
    if abstain_on_low_confidence and confidence is not None and confidence < min_confidence:
        return PostprocessResult(
            prediction="ABSTAIN",
            raw_text=raw_text,
            matched_lexicon=False,
            match_score=0.0,
            abstained=True,
        )

    if lexicon is None or not cleaned:
        return PostprocessResult(
            prediction=raw_text.strip(" \t\r\n\"'"),
            raw_text=raw_text,
            matched_lexicon=False,
            match_score=0.0,
        )

    exact = lexicon.canonical(cleaned)
    if exact is not None:
        return PostprocessResult(
            prediction=exact,
            raw_text=raw_text,
            matched_lexicon=True,
            match_score=100.0,
        )

    matched, score = lexicon.match_closest(cleaned, cutoff=fuzzy_cutoff)
    if matched is not None:
        return PostprocessResult(
            prediction=matched,
            raw_text=raw_text,
            matched_lexicon=True,
            match_score=score,
        )

    return PostprocessResult(
        prediction=raw_text.strip(" \t\r\n\"'"),
        raw_text=raw_text,
        matched_lexicon=False,
        match_score=score,
    )
