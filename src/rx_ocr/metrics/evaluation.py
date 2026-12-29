"""Evaluation metrics: CER, WER, Exact-Match Accuracy, and Dangerous Substitution Rate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

from rx_ocr.data.lexicon import MedicineLexicon, normalize_medicine_name

ABSTAIN_TOKENS = {"", "abstain", "[abstain]", "uncertain", "[uncertain]", "unknown"}


def levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(
    predictions: Sequence[str],
    references: Sequence[str],
    normalize: bool = True,
) -> float:
    """Compute corpus-level Character Error Rate (edit distance / total reference chars)."""
    _validate_lengths(predictions, references)
    total_edits = 0
    total_chars = 0
    for pred, ref in zip(predictions, references):
        p = normalize_medicine_name(pred) if normalize else pred
        r = normalize_medicine_name(ref) if normalize else ref
        total_edits += levenshtein_distance(list(p), list(r))
        total_chars += len(r)
    if total_chars == 0:
        return 0.0
    return total_edits / total_chars


def compute_wer(
    predictions: Sequence[str],
    references: Sequence[str],
    normalize: bool = True,
) -> float:
    """Compute corpus-level Word Error Rate (word edit distance / total reference words)."""
    _validate_lengths(predictions, references)
    total_edits = 0
    total_words = 0
    for pred, ref in zip(predictions, references):
        p_words = (normalize_medicine_name(pred) if normalize else pred).split()
        r_words = (normalize_medicine_name(ref) if normalize else ref).split()
        total_edits += levenshtein_distance(p_words, r_words)
        total_words += len(r_words)
    if total_words == 0:
        return 0.0
    return total_edits / total_words


def compute_exact_match(
    predictions: Sequence[str],
    references: Sequence[str],
    normalize: bool = True,
) -> float:
    """Compute exact-match accuracy."""
    _validate_lengths(predictions, references)
    if not references:
        return 0.0
    matches = 0
    for pred, ref in zip(predictions, references):
        p = normalize_medicine_name(pred) if normalize else pred.strip()
        r = normalize_medicine_name(ref) if normalize else ref.strip()
        if p == r:
            matches += 1
    return matches / len(references)


def is_abstain(prediction: str) -> bool:
    """Return True if the prediction represents abstention / uncertainty."""
    return normalize_medicine_name(prediction) in ABSTAIN_TOKENS


def is_dangerous_substitution(
    prediction: str,
    reference: str,
    lexicon: MedicineLexicon,
    normalize: bool = True,
) -> bool:
    """Return True if prediction != reference AND prediction is a valid medicine in lexicon."""
    p = normalize_medicine_name(prediction) if normalize else prediction.strip()
    r = normalize_medicine_name(reference) if normalize else reference.strip()
    if is_abstain(p) or p == r:
        return False
    return p in lexicon


@dataclass
class EvaluationReport:
    """Structured evaluation summary for prescription recognition."""

    num_samples: int
    cer: float
    wer: float
    exact_match: float
    dangerous_substitution_rate: float
    dangerous_substitution_count: int
    abstain_rate: float
    invalid_oov_rate: float

    def to_dict(self) -> Dict[str, float | int]:
        return asdict(self)


def evaluate_predictions(
    predictions: Sequence[str],
    references: Sequence[str],
    lexicon: Optional[MedicineLexicon] = None,
    normalize: bool = True,
) -> EvaluationReport:
    """Compute all required metrics on a batch of predictions and ground-truth labels."""
    _validate_lengths(predictions, references)
    n = len(references)
    if n == 0:
        return EvaluationReport(
            num_samples=0,
            cer=0.0,
            wer=0.0,
            exact_match=0.0,
            dangerous_substitution_rate=0.0,
            dangerous_substitution_count=0,
            abstain_rate=0.0,
            invalid_oov_rate=0.0,
        )

    cer = compute_cer(predictions, references, normalize=normalize)
    wer = compute_wer(predictions, references, normalize=normalize)
    exact_match = compute_exact_match(predictions, references, normalize=normalize)

    dangerous_count = 0
    abstain_count = 0
    invalid_oov_count = 0

    for pred, ref in zip(predictions, references):
        p = normalize_medicine_name(pred) if normalize else pred.strip()
        r = normalize_medicine_name(ref) if normalize else ref.strip()
        if is_abstain(p):
            abstain_count += 1
        elif p != r:
            if lexicon is not None and p in lexicon:
                dangerous_count += 1
            else:
                invalid_oov_count += 1

    return EvaluationReport(
        num_samples=n,
        cer=round(cer, 6),
        wer=round(wer, 6),
        exact_match=round(exact_match, 6),
        dangerous_substitution_rate=round(dangerous_count / n, 6),
        dangerous_substitution_count=dangerous_count,
        abstain_rate=round(abstain_count / n, 6),
        invalid_oov_rate=round(invalid_oov_count / n, 6),
    )


def _validate_lengths(predictions: Sequence[str], references: Sequence[str]) -> None:
    if len(predictions) != len(references):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(references)} references"
        )
