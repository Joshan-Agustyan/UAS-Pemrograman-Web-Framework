"""Data sintetis KECIL khusus untuk unit test.

PENTING: data ini hanya dipakai di tests/ (folder sementara). Tidak pernah ditulis ke
data/raw atau artifacts/, dan bukan pengganti dataset Goodbooks-10k.
Formatnya meniru struktur file Goodbooks-10k agar pipeline asli bisa diuji.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from app.ml.config import TrainConfig
from app.ml.preprocessing import load_processed, run_preprocessing
from app.ml.train import run_training

N_BOOKS = 60
FANTASY = range(1, 31)   # book_id 1..30
SCIENCE = range(31, 61)  # book_id 31..60


def make_raw_dataset(raw_dir: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for b in range(1, N_BOOKS + 1):
        fantasy = b in FANTASY
        rows.append({
            "book_id": b, "goodreads_book_id": 1000 + b,
            "authors": f"Author {'F' if fantasy else 'S'}{(b - 1) % 10}",
            "original_publication_year": 1990.0 + b % 25,
            "original_title": "", "title": f"Book {b} of {'Dragons' if fantasy else 'Stars'}",
            "average_rating": 3.5 + (b % 10) / 10, "ratings_count": 1000 + 10 * b,
            "image_url": f"https://example.org/{b}.jpg",
        })
    pd.DataFrame(rows).to_csv(raw_dir / "books.csv", index=False)

    tags = pd.DataFrame({
        "tag_id": range(1, 11),
        "tag_name": ["fantasy", "magic", "dragons", "science", "space", "robots",
                     "to-read", "favorites", "currently-reading", "2014-reads"],
    })
    tags.to_csv(raw_dir / "tags.csv", index=False)

    bt = []
    for b in range(1, N_BOOKS + 1):
        own = [1, 2, 3] if b in FANTASY else [4, 5, 6]
        for t in own:
            bt.append((1000 + b, t, 50 + t))
        for t in (7, 8, 9, 10):            # tag generik dengan count besar
            bt.append((1000 + b, t, 5000))
    pd.DataFrame(bt, columns=["goodreads_book_id", "tag_id", "count"]).to_csv(
        raw_dir / "book_tags.csv", index=False)

    ratings = []
    for u in range(1, 161):
        likes_fantasy = u % 2 == 0
        liked, other = (FANTASY, SCIENCE) if likes_fantasy else (SCIENCE, FANTASY)
        for b in rng.choice(list(liked), size=14, replace=False):
            ratings.append((u, int(b), int(rng.choice([4, 5], p=[0.4, 0.6]))))
        for b in rng.choice(list(other), size=6, replace=False):
            ratings.append((u, int(b), int(rng.choice([1, 2]))))
    pd.DataFrame(ratings, columns=["user_id", "book_id", "rating"]).to_csv(
        raw_dir / "ratings.csv", index=False)


def small_config() -> TrainConfig:
    cfg = TrainConfig()
    cfg.cf.n_components = 8
    cfg.cb.min_df = 1
    cfg.cb.max_df = 1.0
    cfg.evaluation.min_user_ratings = 10
    cfg.evaluation.n_eval_users = 60
    cfg.evaluation.n_negatives = 20
    cfg.evaluation.top_k = (5, 10)
    cfg.evaluation.primary_k = 10
    return cfg


_CACHE: dict = {}


def trained_model_dir() -> Path:
    """Melatih model kecil sekali per proses test dan memakai ulang hasilnya."""
    if "dir" not in _CACHE:
        base = Path(tempfile.mkdtemp(prefix="bookwise_test_"))
        make_raw_dataset(base / "raw")
        cfg = small_config()
        run_preprocessing(base / "raw", base / "processed", cfg.preprocess)
        data = load_processed(base / "processed")
        stats = json.loads((base / "processed" / "dataset_stats.json").read_text(encoding="utf-8"))
        run_training(data, cfg, base / "artifacts", stats)
        _CACHE["dir"] = base / "artifacts"
        _CACHE["base"] = base
    return _CACHE["dir"]
