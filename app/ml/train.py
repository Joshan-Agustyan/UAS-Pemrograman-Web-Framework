"""Training (dijalankan MANUAL dari terminal, tidak pernah otomatis saat website start).

    python -m scripts.prepare_data        # preprocessing + EDA (sekali)
    python -m app.ml.train                # training + evaluasi + simpan artefak

Alur training:
1. TF-IDF dibangun dari metadata semua buku (tidak memakai rating, jadi tidak ada kebocoran).
2. Evaluasi: split per pengguna -> tuning ridge_lambda & bobot hybrid di validation
   -> skor akhir di test. Hasil disimpan ke artifacts/evaluation.json.
3. Model final CF dilatih ulang memakai SEMUA rating bersih, lalu disimpan dengan Joblib.
"""
from __future__ import annotations

import argparse
import logging
import os
import platform
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from .collaborative import fit_cf
from .config import TrainConfig
from .content_based import build_tfidf
from .evaluation import run_evaluation
from .preprocessing import (DatasetNotFoundError, ProcessedData, build_text_features,
                            load_processed, run_preprocessing, save_json)

logger = logging.getLogger("bookwise.train")

ARTIFACT_NAME = "bookwise_model.joblib"
ARTIFACT_VERSION = 1
BOOK_COLUMNS = ["book_id", "title", "authors", "publication_year", "average_rating",
                "ratings_count", "image_url", "tags"]


def run_training(data: ProcessedData, config: TrainConfig, model_dir: str | Path,
                 dataset_stats: dict | None = None, do_eval: bool = True) -> dict:
    """Melatih semua komponen dan menyimpan artefak. Mengembalikan metadata training."""
    started = time.time()
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Membangun TF-IDF untuk %d buku ...", data.n_items)
    texts = build_text_features(data.books, config.preprocess.author_weight)
    vectorizer, tfidf = build_tfidf(texts, config.cb)

    evaluation = None
    cf_weight = config.default_cf_weight
    ridge_lambda = config.cf.ridge_lambda
    weight_source = "default (evaluasi di-skip)"
    if do_eval:
        logger.info("Menjalankan evaluasi (split per pengguna, tuning di validation) ...")
        evaluation = run_evaluation(
            data.user_idx, data.item_idx, data.ratings, data.n_users, data.n_items, tfidf,
            config.cf, config.cb, config.evaluation, config.ridge_lambda_grid, config.weight_grid,
        )
        cf_weight = evaluation["best"]["cf_weight"]
        ridge_lambda = evaluation["best"]["ridge_lambda"]
        weight_source = "tuning di validation set"
        save_json(model_dir / "evaluation.json", evaluation)

    logger.info("Melatih model CF final pada seluruh rating (lambda=%s) ...", ridge_lambda)
    cf_final = fit_cf(data.user_idx, data.item_idx, data.ratings, data.n_users, data.n_items,
                      replace(config.cf, ridge_lambda=ridge_lambda))

    metadata = {
        "artifact_version": ARTIFACT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_seconds": round(time.time() - started, 1),
        "n_books": data.n_items,
        "n_users": data.n_users,
        "n_ratings": int(len(data.ratings)),
        "tfidf_vocabulary_size": int(len(vectorizer.vocabulary_)),
        "svd_components": int(cf_final.svd.n_components),
        "svd_explained_variance_ratio": float(cf_final.svd.explained_variance_ratio_.sum()),
        "cf_weight": cf_weight,
        "cf_weight_source": weight_source,
        "ridge_lambda": ridge_lambda,
        "evaluated": bool(do_eval),
        "config": config.to_dict(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__},
    }
    bundle = {
        "artifact_version": ARTIFACT_VERSION,
        "svd": cf_final.svd,                      # model TruncatedSVD
        "item_factors": cf_final.item_factors,    # item latent factors
        "global_mean": cf_final.global_mean,      # global rating baseline
        "item_bias": cf_final.item_bias,
        "cf_config": cf_final.config.__dict__.copy(),
        "cb_config": config.cb.__dict__.copy(),
        "tfidf_vectorizer": vectorizer,
        "tfidf_matrix": tfidf,
        "book_ids": data.book_ids,                # mapping indeks -> book_id
        "books": data.books[BOOK_COLUMNS].reset_index(drop=True),
        "default_cf_weight": cf_weight,
        "evaluation": evaluation,
        "metadata": metadata,
    }
    joblib.dump(bundle, model_dir / ARTIFACT_NAME, compress=3)
    save_json(model_dir / "training_metadata.json", metadata)
    if dataset_stats:
        save_json(model_dir / "dataset_stats.json", dataset_stats)
    logger.info("Artefak disimpan di %s", model_dir)
    return metadata


def _build_parser() -> argparse.ArgumentParser:
    cfg = TrainConfig()
    p = argparse.ArgumentParser(description="Training BookWise (SVD + TF-IDF + Hybrid).")
    p.add_argument("--dataset-dir", default=os.getenv("DATASET_DIR", "data/raw"))
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--model-dir", default=os.getenv("MODEL_DIR", "artifacts"))
    p.add_argument("--n-components", type=int, default=cfg.cf.n_components)
    p.add_argument("--seed", type=int, default=cfg.cf.random_state)
    p.add_argument("--eval-users", type=int, default=cfg.evaluation.n_eval_users,
                   help="jumlah pengguna sampel untuk evaluasi")
    p.add_argument("--negatives", type=int, default=cfg.evaluation.n_negatives)
    p.add_argument("--default-weight", type=float, default=cfg.default_cf_weight,
                   help="bobot CF awal (dipakai bila --skip-eval)")
    p.add_argument("--skip-eval", action="store_true", help="lewati evaluasi (training cepat)")
    p.add_argument("--reprocess", action="store_true", help="paksa ulang preprocessing")
    return p


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:  # .env opsional
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    args = _build_parser().parse_args(argv)

    config = TrainConfig()
    config.cf.n_components = args.n_components
    config.cf.random_state = args.seed
    config.evaluation.seed = args.seed
    config.evaluation.n_eval_users = args.eval_users
    config.evaluation.n_negatives = args.negatives
    config.default_cf_weight = args.default_weight

    processed = Path(args.processed_dir)
    try:
        if args.reprocess or not (processed / "books_clean.csv").is_file():
            run_preprocessing(args.dataset_dir, processed, config.preprocess)
        data = load_processed(processed)
    except DatasetNotFoundError as exc:
        raise SystemExit(f"\nERROR: {exc}\n")

    stats_path = processed / "dataset_stats.json"
    stats = None
    if stats_path.is_file():
        import json
        stats = json.loads(stats_path.read_text(encoding="utf-8"))

    meta = run_training(data, config, args.model_dir, stats, do_eval=not args.skip_eval)
    print("\nTraining selesai.")
    print(f"  Artefak : {Path(args.model_dir) / ARTIFACT_NAME}")
    print(f"  Bobot CF: {meta['cf_weight']} ({meta['cf_weight_source']})")
    if not args.skip_eval:
        print(f"  Evaluasi: {Path(args.model_dir) / 'evaluation.json'}")


if __name__ == "__main__":
    main()
