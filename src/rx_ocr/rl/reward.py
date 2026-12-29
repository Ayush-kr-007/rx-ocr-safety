"""Safety-aware reward function for handwritten prescription recognition."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

from rx_ocr.data.lexicon import MedicineLexicon, normalize_medicine_name
from rx_ocr.metrics.evaluation import (
    is_abstain,
    is_dangerous_substitution,
    levenshtein_distance,
)


@dataclass
class RewardConfig:
    """Hyperparameters for the safety-aware prescription OCR reward."""

    exact_match_reward: float = 1.0
    partial_cer_weight: float = 0.3
    abstain_reward: float = -0.1
    invalid_oov_penalty: float = -0.5
    dangerous_substitution_penalty: float = -5.0
    format_violation_penalty: float = -1.0
    max_length_ratio: float = 2.0


@dataclass
class RewardBreakdown:
    """Detailed reward components for logging and reward-hacking diagnostics."""

    total_reward: float
    outcome: str
    is_exact_match: bool
    is_dangerous_sub: bool
    is_abstain: bool
    has_format_violation: bool
    cer: float

    def to_dict(self) -> Dict[str, float | str | bool]:
        return asdict(self)


def has_format_violation(raw_prediction: str, reference: str, max_length_ratio: float = 2.0) -> bool:
    """Detect chatty wrappers, multi-line outputs, or excessive length padding."""
    if "\n" in raw_prediction or "\r" in raw_prediction:
        return True
    stripped = raw_prediction.strip()
    if not stripped:
        return False
    ref_norm = normalize_medicine_name(reference)
    pred_norm = normalize_medicine_name(stripped)
    if ref_norm and len(pred_norm) > max(12, int(len(ref_norm) * max_length_ratio)):
        return True
    # Penalize conversational prefixes/punctuation that indicate instruction-following drift
    lowered = stripped.lower()
    chatty_markers = ("the medicine", "prescription:", "answer:", "prediction:")
    if any(lowered.startswith(m) for m in chatty_markers):
        return True
    return False


def compute_reward(
    prediction: str,
    reference: str,
    lexicon: MedicineLexicon,
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """Compute safety-aware scalar reward for a single OCR prediction.

    Safety ordering invariant:
        exact_match (+1.0) > abstain (-0.1) > oov_partial (-0.5 to -0.2)
        > format_violation (-1.0) > dangerous_substitution (-5.0)
    """
    cfg = config or RewardConfig()
    pred_norm = normalize_medicine_name(prediction)
    ref_norm = normalize_medicine_name(reference)

    if ref_norm:
        cer = levenshtein_distance(list(pred_norm), list(ref_norm)) / len(ref_norm)
    else:
        cer = 0.0 if not pred_norm else 1.0

    # 1. Abstention check
    if is_abstain(prediction):
        return RewardBreakdown(
            total_reward=cfg.abstain_reward,
            outcome="abstain",
            is_exact_match=False,
            is_dangerous_sub=False,
            is_abstain=True,
            has_format_violation=False,
            cer=cer,
        )

    # 2. Format violation check (anti-padding / anti-chatty-wrapper)
    if has_format_violation(prediction, reference, max_length_ratio=cfg.max_length_ratio):
        return RewardBreakdown(
            total_reward=cfg.format_violation_penalty,
            outcome="format_violation",
            is_exact_match=False,
            is_dangerous_sub=False,
            is_abstain=False,
            has_format_violation=True,
            cer=cer,
        )

    # 3. Exact match
    if pred_norm == ref_norm:
        return RewardBreakdown(
            total_reward=cfg.exact_match_reward,
            outcome="exact_match",
            is_exact_match=True,
            is_dangerous_sub=False,
            is_abstain=False,
            has_format_violation=False,
            cer=0.0,
        )

    # 4. Dangerous valid-medicine substitution (zero partial credit!)
    if is_dangerous_substitution(prediction, reference, lexicon=lexicon):
        return RewardBreakdown(
            total_reward=cfg.dangerous_substitution_penalty,
            outcome="dangerous_substitution",
            is_exact_match=False,
            is_dangerous_sub=True,
            is_abstain=False,
            has_format_violation=False,
            cer=cer,
        )

    # 5. Out-of-lexicon near miss (bounded strictly below abstain_reward)
    bounded_sim = max(0.0, 1.0 - min(cer, 1.0))
    reward = cfg.invalid_oov_penalty + cfg.partial_cer_weight * bounded_sim
    return RewardBreakdown(
        total_reward=round(reward, 6),
        outcome="invalid_oov",
        is_exact_match=False,
        is_dangerous_sub=False,
        is_abstain=False,
        has_format_violation=False,
        cer=cer,
    )
