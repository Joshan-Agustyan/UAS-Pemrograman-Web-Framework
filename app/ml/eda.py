"""Exploratory Data Analysis: statistik dataset yang dihitung dari data asli (bukan hardcoded)."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .preprocessing import split_tags


def _describe(values: np.ndarray) -> dict:
    if len(values) == 0:
        return {"mean": 0.0, "median": 0.0, "min": 0, "max": 0}
    return {
        "mean": float(np.mean(values)), "median": float(np.median(values)),
        "min": int(np.min(values)), "max": int(np.max(values)),
    }


def compute_dataset_stats(books: pd.DataFrame, ratings: pd.DataFrame, top_tags: int = 20) -> dict:
    """Ringkasan dataset: total, distribusi rating, sebaran tag, tren tahun terbit."""
    n_ratings = int(len(ratings))
    n_users = int(ratings["user_id"].nunique()) if n_ratings else 0
    n_books = int(len(books))

    dist = ratings["rating"].value_counts().sort_index()
    rating_distribution = {str(k): int(dist.get(k, 0)) for k in range(1, 6)}

    per_user = ratings.groupby("user_id").size().to_numpy() if n_ratings else np.array([])
    per_book = ratings.groupby("book_id").size().to_numpy() if n_ratings else np.array([])

    tag_counter: Counter = Counter()
    for tags in books["tags"] if "tags" in books.columns else []:
        tag_counter.update(split_tags(tags))

    years = pd.to_numeric(books["publication_year"], errors="coerce").dropna().astype(int)
    modern = years[years >= 1900]
    decades = (modern // 10 * 10).value_counts().sort_index()
    year_trend = [{"label": f"{int(d)}s", "count": int(c)} for d, c in decades.items()]
    year_trend.insert(0, {"label": "<1900", "count": int((years < 1900).sum())})

    return {
        "n_books": n_books,
        "n_users": n_users,
        "n_ratings": n_ratings,
        "mean_rating": float(ratings["rating"].mean()) if n_ratings else 0.0,
        "rating_distribution": rating_distribution,
        "ratings_per_user": _describe(per_user),
        "ratings_per_book": _describe(per_book),
        "sparsity": float(1 - n_ratings / (n_users * n_books)) if n_users and n_books else 0.0,
        "tag_distribution": [{"tag": t, "books": int(c)} for t, c in tag_counter.most_common(top_tags)],
        "publication_trend": year_trend,
    }
