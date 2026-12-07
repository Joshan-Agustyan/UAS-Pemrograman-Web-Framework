"""Inference: memuat artefak SATU KALI dan menghasilkan rekomendasi untuk pengguna aplikasi.

Modul ini terpisah dari training. Tidak ada training, tidak ada data dummy.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np

from .collaborative import CFModel, fold_in_user, predict_ratings
from .config import CollaborativeConfig, ContentConfig
from .content_based import build_user_profile, content_scores
from .hybrid import combine_scores, top_n_indices, validate_weight
from .preprocessing import split_tags
from .train import ARTIFACT_NAME, ARTIFACT_VERSION

REQUIRED_KEYS = ("svd", "item_factors", "global_mean", "item_bias", "cf_config", "cb_config",
                 "tfidf_vectorizer", "tfidf_matrix", "book_ids", "books", "default_cf_weight",
                 "metadata")


class ModelNotAvailableError(RuntimeError):
    """Artefak model belum ada atau tidak dapat dibaca."""


class NotEnoughRatingsError(ValueError):
    """Jumlah rating pengguna belum cukup (cold start)."""


@dataclass
class RecommendedBook:
    book_id: int
    rank: int
    collaborative_score: float   # 0..1 (relatif terhadap kandidat), BUKAN rating Goodreads
    content_score: float         # 0..1
    hybrid_score: float          # 0..1
    reasons: list[str] = field(default_factory=list)


@dataclass
class RecommendationResult:
    items: list[RecommendedBook]
    cf_weight: float             # bobot yang diminta/dipakai
    effective_cf_weight: float   # 1.0 bila profil content-based tidak bisa dibentuk
    content_available: bool
    n_ratings_used: int
    ignored_book_ids: list[int]


class Recommender:
    def __init__(self, bundle: dict):
        missing = [k for k in REQUIRED_KEYS if k not in bundle]
        if missing:
            raise ModelNotAvailableError(
                f"The model file is incomplete (missing: {', '.join(missing)}). Retrain it with: python -m app.ml.train")
        if bundle.get("artifact_version") != ARTIFACT_VERSION:
            raise ModelNotAvailableError("The model file was made by a different version of BookWise. Retrain it with: python -m app.ml.train")

        self.cb_cfg = ContentConfig(**bundle["cb_config"])
        self.cf = CFModel(float(bundle["global_mean"]), np.asarray(bundle["item_bias"]),
                          np.asarray(bundle["item_factors"]), bundle["svd"],
                          CollaborativeConfig(**bundle["cf_config"]))
        self.tfidf = bundle["tfidf_matrix"].tocsr()
        self.vectorizer = bundle["tfidf_vectorizer"]
        self.book_ids = np.asarray(bundle["book_ids"], dtype=np.int64)
        self.books = bundle["books"]
        self.default_cf_weight = validate_weight(bundle["default_cf_weight"])
        self.evaluation = bundle.get("evaluation")
        self.metadata = bundle["metadata"]

        self.id_to_idx = {int(b): i for i, b in enumerate(self.book_ids)}
        self.titles = [str(t) for t in self.books["title"]]
        self.tag_sets = [set(split_tags(t)) for t in self.books["tags"]]
        self.author_sets = [
            {a.strip().lower() for a in str(s).split(",") if a.strip()} - {"unknown"}
            for s in self.books["authors"]
        ]

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, model_dir: str | Path) -> "Recommender":
        path = Path(model_dir) / ARTIFACT_NAME
        if not path.is_file():
            raise ModelNotAvailableError(
                f"No trained model found at '{path}'. Train it first with: "
                "python -m scripts.prepare_data, then python -m app.ml.train")
        try:
            bundle = joblib.load(path)
        except Exception as exc:  # file rusak / versi library berbeda
            raise ModelNotAvailableError(f"The model file could not be read ({exc}). Retrain the model with: python -m app.ml.train") from exc
        return cls(bundle)

    @property
    def n_books(self) -> int:
        return int(len(self.book_ids))

    # ------------------------------------------------------------------ recommend
    def recommend(self, ratings: Mapping[int, float], top_n: int = 10, cf_weight: float | None = None,
                  min_ratings: int = 3) -> RecommendationResult:
        """ratings: {book_id: rating 1..5}. Buku yang sudah dinilai tidak direkomendasikan."""
        idxs, vals, ignored = [], [], []
        for book_id, rating in ratings.items():
            i = self.id_to_idx.get(int(book_id))
            if i is None:
                ignored.append(int(book_id))
            else:
                idxs.append(i)
                vals.append(float(rating))
        if len(idxs) < min_ratings:
            raise NotEnoughRatingsError(
                f"Rate at least {min_ratings} books first (you have {len(idxs)}).")
        idxs, vals = np.array(idxs, dtype=np.int64), np.array(vals, dtype=np.float64)
        w = validate_weight(self.default_cf_weight if cf_weight is None else cf_weight)

        # Collaborative: estimasi profil laten pengguna dari rating yang diberikan
        b_user, p = fold_in_user(self.cf, idxs, vals)
        cf_raw = predict_ratings(self.cf, b_user, p, clip=False)

        # Content-based: profil TF-IDF berbobot rating
        profile = build_user_profile(self.tfidf, idxs, vals, self.cb_cfg.rating_center)
        cb_raw = content_scores(self.tfidf, profile) if profile is not None else None

        candidates = np.setdiff1d(np.arange(self.n_books), idxs)
        scores = combine_scores(cf_raw[candidates], None if cb_raw is None else cb_raw[candidates], w)
        order = top_n_indices(scores.hybrid, top_n)

        liked = [int(i) for i, r in zip(idxs, vals) if r >= self.cb_cfg.liked_threshold]
        rating_of = {int(i): float(r) for i, r in zip(idxs, vals)}
        items = []
        for rank, pos in enumerate(order, start=1):
            j = int(candidates[pos])
            items.append(RecommendedBook(
                book_id=int(self.book_ids[j]), rank=rank,
                collaborative_score=float(scores.cf[pos]),
                content_score=float(scores.cb[pos]),
                hybrid_score=float(scores.hybrid[pos]),
                reasons=self._reasons(j, liked, rating_of, cb_raw is not None),
            ))
        return RecommendationResult(items, w, scores.effective_cf_weight, cb_raw is not None,
                                    int(len(idxs)), ignored)

    # ------------------------------------------------------------------ alasan rekomendasi
    def _reasons(self, j: int, liked: list[int], rating_of: dict, has_profile: bool) -> list[str]:
        """Kesamaan yang terdeteksi antara buku j dan buku yang dinilai tinggi.

        Ini deskripsi kemiripan statistik, bukan klaim bahwa faktor tertentu
        menyebabkan pengguna menyukai buku tersebut.
        """
        reasons: list[str] = []
        if liked:
            counter: Counter = Counter()
            for li in liked:
                counter.update(self.tag_sets[li] & self.tag_sets[j])
            shared = [t for t, _ in counter.most_common(3)]
            if shared:
                reasons.append("Shares tags with books you rated highly: " + ", ".join(shared) + ".")

            for li in liked:
                if self.author_sets[li] & self.author_sets[j]:
                    reasons.append(f"Same author as \"{self.titles[li]}\" "
                                   f"(your rating: {int(rating_of[li])}).")
                    break

            sims = (self.tfidf[j] @ self.tfidf[liked].T).toarray().ravel()
            best = int(np.argmax(sims))
            if sims[best] >= 0.05:
                reasons.append(f"Closest text match (title, author, tags) to "
                               f"\"{self.titles[liked[best]]}\" (cosine {sims[best]:.2f}).")
        if not reasons:
            reasons.append("Scored highly mainly because readers with ratings similar to yours "
                           "rated it well (collaborative filtering).")
        return reasons
