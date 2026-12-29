"""Build a deduplicated medicine lexicon file from a label CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rx_ocr.data.lexicon import normalize_medicine_name


def build_lexicon(csv_paths: list[Path], column: str, out_path: Path) -> int:
    seen: dict[str, str] = {}
    for csv_path in csv_paths:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw = (row.get(column) or "").strip()
                norm = normalize_medicine_name(raw)
                if norm and norm not in seen:
                    seen[norm] = raw

    out_path.parent.mkdir(parents=True, exist_ok=True)
    entries = sorted(seen.values(), key=lambda s: s.lower())
    out_path.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return len(entries)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a lexicon .txt from label CSVs.")
    parser.add_argument("--csv", type=Path, nargs="+", required=True, help="Input label CSV(s).")
    parser.add_argument("--column", type=str, default="Text", help="Label column name.")
    parser.add_argument("--out", type=Path, required=True, help="Output lexicon .txt path.")
    args = parser.parse_args()

    count = build_lexicon(args.csv, args.column, args.out)
    print(f"Wrote {count} unique lexicon entries to {args.out}")


if __name__ == "__main__":
    main()
