"""Lexicon loading, normalization, and fuzzy matching utilities."""

from __future__ import annotations

import csv
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

try:
    from rapidfuzz import fuzz, process as rf_process

    _HAS_RAPIDFUZZ = True
except ImportError:  # pragma: no cover - fallback for minimal environments
    _HAS_RAPIDFUZZ = False


def normalize_medicine_name(text: str) -> str:
    """Normalize a medicine name for comparison and lexicon lookup."""
    if text is None:
        return ""
    cleaned = text.strip().strip("\"'`").strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


class MedicineLexicon:
    """Container for valid medicine names with exact and fuzzy lookup."""

    def __init__(self, entries: Iterable[str], normalize: bool = True) -> None:
        self.normalize = normalize
        self._raw_by_norm: dict[str, str] = {}
        for entry in entries:
            raw = str(entry).strip()
            if not raw:
                continue
            key = normalize_medicine_name(raw) if normalize else raw
            if key not in self._raw_by_norm:
                self._raw_by_norm[key] = raw
        self._keys: List[str] = list(self._raw_by_norm.keys())

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        column: Optional[str] = None,
        normalize: bool = True,
    ) -> "MedicineLexicon":
        """Load a lexicon from a .txt (one per line), .csv, or .json file."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Lexicon file not found: {file_path}")

        suffix = file_path.suffix.lower()
        entries: List[str] = []

        if suffix == ".csv":
            with file_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or []
                if not fieldnames:
                    return cls([], normalize=normalize)
                target_col = column if column and column in fieldnames else fieldnames[0]
                for row in reader:
                    val = (row.get(target_col) or "").strip()
                    if val:
                        entries.append(val)
        elif suffix == ".json":
            data = json.loads(file_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                entries = [str(item).strip() for item in data if str(item).strip()]
            elif isinstance(data, dict):
                entries = [str(k).strip() for k in data.keys() if str(k).strip()]
            else:
                raise ValueError(f"Unsupported JSON lexicon structure in {file_path}")
        else:
            with file_path.open("r", encoding="utf-8") as f:
                entries = [line.strip() for line in f if line.strip()]

        return cls(entries, normalize=normalize)

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, item: str) -> bool:
        key = normalize_medicine_name(item) if self.normalize else item.strip()
        return key in self._raw_by_norm

    @property
    def entries(self) -> List[str]:
        """Return canonical raw entries in insertion order."""
        return list(self._raw_by_norm.values())

    def canonical(self, text: str) -> Optional[str]:
        """Return the canonical lexicon entry if an exact (normalized) match exists."""
        key = normalize_medicine_name(text) if self.normalize else text.strip()
        return self._raw_by_norm.get(key)

    def match_closest(
        self, text: str, cutoff: float = 70.0
    ) -> Tuple[Optional[str], float]:
        """Return (canonical_entry, score_0_to_100) for the closest lexicon match."""
        query = normalize_medicine_name(text) if self.normalize else text.strip()
        if not query or not self._keys:
            return None, 0.0

        if query in self._raw_by_norm:
            return self._raw_by_norm[query], 100.0

        if _HAS_RAPIDFUZZ:
            res = rf_process.extractOne(
                query, self._keys, scorer=fuzz.WRatio, score_cutoff=cutoff
            )
            if res is None:
                return None, 0.0
            matched_key, score, _ = res
            return self._raw_by_norm[matched_key], float(score)

        best_key: Optional[str] = None
        best_score = 0.0
        for key in self._keys:
            score = SequenceMatcher(None, query, key).ratio() * 100.0
            if score > best_score:
                best_score = score
                best_key = key
        if best_key is not None and best_score >= cutoff:
            return self._raw_by_norm[best_key], best_score
        return None, best_score
