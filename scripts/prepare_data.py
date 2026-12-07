"""PHASE 2: preprocessing + EDA dataset Goodbooks-10k.

    python -m scripts.prepare_data
"""
from __future__ import annotations

import argparse
import logging
import os

from app.ml.config import PreprocessConfig
from app.ml.preprocessing import DatasetNotFoundError, DatasetFormatError, run_preprocessing


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    parser = argparse.ArgumentParser(description="Preprocessing dataset Goodbooks-10k")
    parser.add_argument("--dataset-dir", default=os.getenv("DATASET_DIR", "data/raw"))
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--top-tags", type=int, default=PreprocessConfig().top_tags_per_book)
    args = parser.parse_args()

    try:
        report = run_preprocessing(args.dataset_dir, args.processed_dir,
                                   PreprocessConfig(top_tags_per_book=args.top_tags))
    except (DatasetNotFoundError, DatasetFormatError) as exc:
        raise SystemExit(f"\nERROR: {exc}\n")

    print("\nPreprocessing selesai. Ringkasan (lengkap di data/processed/preprocessing_report.json):")
    for key in ("books_raw_rows", "books_clean_rows", "ratings_raw_rows", "ratings_duplicates_removed",
                "ratings_invalid_value_removed", "ratings_clean_rows", "users_clean",
                "generic_tags_distinct_removed", "books_without_tags"):
        print(f"  {key:32s}: {report.get(key)}")


if __name__ == "__main__":
    main()
