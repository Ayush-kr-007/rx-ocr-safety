"""CLI entry point for handwritten prescription medicine-name prediction.

Required interface:
    python predict.py --images DIR --lexicon FILE --out preds.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Optional

from PIL import Image

# Ensure src/ is importable when running `python predict.py` in a clean environment
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from rx_ocr.data.lexicon import MedicineLexicon  # noqa: E402
from rx_ocr.models.base import BaseRecognizer, build_recognizer  # noqa: E402
from rx_ocr.models.postprocess import postprocess_prediction  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def collect_image_paths(images_dir: Path) -> List[Path]:
    """Collect sorted image file paths from a directory."""
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    return sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def run_inference(
    images_dir: Path,
    lexicon_path: Path,
    out_csv: Path,
    recognizer: BaseRecognizer,
    fuzzy_cutoff: float = 80.0,
) -> int:
    """Run prediction on all images in images_dir and write results to out_csv."""
    image_paths = collect_image_paths(images_dir)
    lexicon = MedicineLexicon.from_file(lexicon_path)

    images: List[Image.Image] = []
    for path in image_paths:
        with Image.open(path) as img:
            images.append(img.convert("RGB"))

    results = recognizer.predict_batch(images) if images else []

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "prediction"])
        for path, res in zip(image_paths, results):
            post = postprocess_prediction(
                res.raw_text,
                lexicon=lexicon,
                fuzzy_cutoff=fuzzy_cutoff,
            )
            writer.writerow([path.name, post.prediction])

    return len(image_paths)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict medicine names from handwritten prescription images."
    )
    parser.add_argument("--images", type=Path, required=True, help="Directory of test images.")
    parser.add_argument("--lexicon", type=Path, required=True, help="Path to medicine lexicon.")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV path (e.g. preds.csv).")
    parser.add_argument(
        "--backend",
        type=str,
        default="parseq",
        help="Model backend (trocr, parseq, vlm).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="weights/best_model",
        help="Path to bundled local model weights or HuggingFace model ID.",
    )
    parser.add_argument(
        "--fuzzy-cutoff",
        type=float,
        default=80.0,
        help="Minimum similarity (0-100) to snap raw OCR text to lexicon.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    recognizer = build_recognizer(backend=args.backend, model_id_or_path=args.weights)
    count = run_inference(
        images_dir=args.images,
        lexicon_path=args.lexicon,
        out_csv=args.out,
        recognizer=recognizer,
        fuzzy_cutoff=args.fuzzy_cutoff,
    )
    print(f"Wrote {count} predictions to {args.out}")


if __name__ == "__main__":
    main()
