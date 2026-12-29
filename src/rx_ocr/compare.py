"""Model comparison framework for Task 1 (held-out validation split)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from PIL import Image

from rx_ocr.data.lexicon import MedicineLexicon, normalize_medicine_name
from rx_ocr.metrics.evaluation import EvaluationReport, evaluate_predictions
from rx_ocr.models.base import BaseRecognizer, build_recognizer
from rx_ocr.models.postprocess import postprocess_prediction


def create_stratified_split(
    records: List[Tuple[Path, str]],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, str]], List[Tuple[Path, str]]]:
    """Split (image_path, label) records into train and validation sets, stratified by label."""
    rng = random.Random(seed)
    by_label: Dict[str, List[Tuple[Path, str]]] = {}
    for item in records:
        key = normalize_medicine_name(item[1])
        by_label.setdefault(key, []).append(item)

    train_records: List[Tuple[Path, str]] = []
    val_records: List[Tuple[Path, str]] = []

    for _, group in sorted(by_label.items()):
        shuffled = list(group)
        rng.shuffle(shuffled)
        if len(shuffled) == 1:
            train_records.extend(shuffled)
            continue
        n_val = max(1, int(round(len(shuffled) * val_ratio)))
        n_val = min(n_val, len(shuffled) - 1)
        val_records.extend(shuffled[:n_val])
        train_records.extend(shuffled[n_val:])

    return train_records, val_records


def load_dataset_records(
    images_dir: Path,
    labels_csv: Path,
    image_col: str,
    label_col: str,
) -> List[Tuple[Path, str]]:
    """Load (image_path, label) pairs from a CSV file."""
    records: List[Tuple[Path, str]] = []
    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_name = (row.get(image_col) or "").strip()
            label = (row.get(label_col) or "").strip()
            if not img_name or not label:
                continue
            img_path = images_dir / img_name
            if img_path.exists():
                records.append((img_path, label))
    return records


def evaluate_model_on_split(
    recognizer: BaseRecognizer,
    val_records: List[Tuple[Path, str]],
    lexicon: Optional[MedicineLexicon] = None,
    fuzzy_cutoff: float = 80.0,
) -> Dict[str, Any]:
    """Evaluate a recognizer (raw and lexicon-postprocessed) on validation records."""
    images: List[Image.Image] = []
    references: List[str] = []
    for img_path, label in val_records:
        with Image.open(img_path) as img:
            images.append(img.convert("RGB"))
        references.append(label)

    results = recognizer.predict_batch(images)
    raw_preds = [r.raw_text for r in results]
    post_preds = [
        postprocess_prediction(r.raw_text, lexicon=lexicon, fuzzy_cutoff=fuzzy_cutoff).prediction
        for r in results
    ]

    raw_report: EvaluationReport = evaluate_predictions(raw_preds, references, lexicon=lexicon)
    post_report: EvaluationReport = evaluate_predictions(post_preds, references, lexicon=lexicon)
    avg_latency_ms = (
        round(sum(r.latency_ms for r in results) / len(results), 2) if results else 0.0
    )

    return {
        "avg_latency_ms": avg_latency_ms,
        "raw": raw_report.to_dict(),
        "postprocessed": post_report.to_dict(),
    }


def select_best_model(comparison_results: List[Dict[str, Any]]) -> Optional[str]:
    """Select the best model prioritizing safety (low dangerous substitution) and accuracy.

    Ranking key (on postprocessed metrics):
      1. Lowest dangerous_substitution_rate
      2. Highest exact_match
      3. Lowest cer
      4. Lowest avg_latency_ms
    """
    if not comparison_results:
        return None

    ranked = sorted(
        comparison_results,
        key=lambda item: (
            item["postprocessed"]["dangerous_substitution_rate"],
            -item["postprocessed"]["exact_match"],
            item["postprocessed"]["cer"],
            item["avg_latency_ms"],
        ),
    )
    return ranked[0]["model_name"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare open-weight OCR models on val split.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out", type=Path, default=Path("comparison_results.json"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    if "TODO_" in str(data_cfg["train_dir"]) or "TODO_" in str(data_cfg["train_labels_csv"]):
        raise RuntimeError(
            "Dataset placeholders in config are not populated yet. "
            "Provide the dataset and update configs/default.yaml first."
        )

    records = load_dataset_records(
        images_dir=Path(data_cfg["train_dir"]),
        labels_csv=Path(data_cfg["train_labels_csv"]),
        image_col=data_cfg["image_col"],
        label_col=data_cfg["label_col"],
    )
    _, val_records = create_stratified_split(
        records, val_ratio=float(data_cfg["val_split_ratio"]), seed=int(cfg["seed"])
    )
    lexicon = MedicineLexicon.from_file(data_cfg["lexicon_path"])
    fuzzy_cutoff = float(cfg["lexicon"]["fuzzy_cutoff"])

    all_results: List[Dict[str, Any]] = []
    for candidate in cfg["models"]["candidates"]:
        recognizer = build_recognizer(
            backend=candidate["backend"],
            model_id_or_path=candidate["model_id_or_path"],
        )
        metrics = evaluate_model_on_split(
            recognizer=recognizer,
            val_records=val_records,
            lexicon=lexicon,
            fuzzy_cutoff=fuzzy_cutoff,
        )
        all_results.append({"model_name": candidate["name"], **metrics})
        del recognizer
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    best_model = select_best_model(all_results)
    payload = {"best_model": best_model, "results": all_results}
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
