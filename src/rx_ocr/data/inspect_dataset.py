"""Dataset inspection script for handwritten prescription images, labels, and lexicon.

Run after placing the dataset to inspect schema, image stats, class balance,
and lexicon coverage without hardcoding dataset assumptions.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, UnidentifiedImageError

from rx_ocr.data.lexicon import MedicineLexicon, normalize_medicine_name

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def inspect_images(images_dir: Path, sample_limit: Optional[int] = None) -> Dict[str, Any]:
    """Inspect image files, dimensions, color modes, and readability."""
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    files = sorted(
        p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if sample_limit is not None:
        files = files[:sample_limit]

    widths: List[int] = []
    heights: List[int] = []
    modes: Counter[str] = Counter()
    extensions: Counter[str] = Counter()
    corrupt_files: List[str] = []

    for img_path in files:
        extensions[img_path.suffix.lower()] += 1
        try:
            with Image.open(img_path) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
                modes[img.mode] += 1
        except (UnidentifiedImageError, OSError):
            corrupt_files.append(str(img_path))

    def _stats(vals: List[int]) -> Dict[str, float]:
        if not vals:
            return {"min": 0, "max": 0, "mean": 0.0}
        return {
            "min": min(vals),
            "max": max(vals),
            "mean": round(sum(vals) / len(vals), 2),
        }

    return {
        "total_images_scanned": len(files),
        "extensions": dict(extensions),
        "modes": dict(modes),
        "width_stats": _stats(widths),
        "height_stats": _stats(heights),
        "corrupt_count": len(corrupt_files),
        "corrupt_samples": corrupt_files[:10],
    }


def inspect_labels(
    labels_csv: Path,
    image_col: Optional[str] = None,
    label_col: Optional[str] = None,
    lexicon: Optional[MedicineLexicon] = None,
) -> Dict[str, Any]:
    """Inspect label CSV schema, missing values, class distribution, and lexicon overlap."""
    if not labels_csv.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_csv}")

    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        rows = list(reader)

    summary: Dict[str, Any] = {
        "total_rows": len(rows),
        "columns": columns,
    }

    if not rows or not columns:
        return summary

    resolved_img_col = image_col if image_col in columns else columns[0]
    resolved_lbl_col = (
        label_col
        if label_col in columns
        else (columns[1] if len(columns) > 1 else columns[0])
    )

    missing_images = sum(1 for r in rows if not (r.get(resolved_img_col) or "").strip())
    labels = [(r.get(resolved_lbl_col) or "").strip() for r in rows]
    missing_labels = sum(1 for lbl in labels if not lbl)
    non_empty_labels = [lbl for lbl in labels if lbl]
    norm_counts = Counter(normalize_medicine_name(lbl) for lbl in non_empty_labels)

    char_vocab = sorted({ch for lbl in non_empty_labels for ch in lbl})

    summary.update(
        {
            "resolved_image_col": resolved_img_col,
            "resolved_label_col": resolved_lbl_col,
            "missing_image_entries": missing_images,
            "missing_label_entries": missing_labels,
            "unique_raw_labels": len(set(non_empty_labels)),
            "unique_normalized_labels": len(norm_counts),
            "top_10_labels": norm_counts.most_common(10),
            "singleton_label_count": sum(1 for _, c in norm_counts.items() if c == 1),
            "char_vocab_size": len(char_vocab),
            "char_vocab": "".join(char_vocab),
        }
    )

    if lexicon is not None:
        in_lexicon = sum(1 for lbl in non_empty_labels if lbl in lexicon)
        oov_labels = sorted({lbl for lbl in non_empty_labels if lbl not in lexicon})
        summary["lexicon_size"] = len(lexicon)
        summary["labels_in_lexicon_count"] = in_lexicon
        summary["labels_in_lexicon_rate"] = (
            round(in_lexicon / len(non_empty_labels), 4) if non_empty_labels else 0.0
        )
        summary["oov_unique_labels_sample"] = oov_labels[:20]

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect prescription OCR dataset.")
    parser.add_argument("--images", type=Path, required=True, help="Directory of images.")
    parser.add_argument("--labels", type=Path, default=None, help="Optional labels CSV.")
    parser.add_argument("--lexicon", type=Path, default=None, help="Optional lexicon file.")
    parser.add_argument("--image-col", type=str, default=None, help="Image filename column.")
    parser.add_argument("--label-col", type=str, default=None, help="Medicine label column.")
    parser.add_argument("--sample-limit", type=int, default=None, help="Max images to scan.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    lexicon = MedicineLexicon.from_file(args.lexicon) if args.lexicon else None
    report: Dict[str, Any] = {
        "images": inspect_images(args.images, sample_limit=args.sample_limit),
    }
    if args.labels is not None:
        report["labels"] = inspect_labels(
            args.labels,
            image_col=args.image_col,
            label_col=args.label_col,
            lexicon=lexicon,
        )
    elif lexicon is not None:
        report["lexicon"] = {"size": len(lexicon), "sample": lexicon.entries[:10]}

    formatted = json.dumps(report, indent=2, ensure_ascii=False)
    print(formatted)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(formatted, encoding="utf-8")


if __name__ == "__main__":
    main()
