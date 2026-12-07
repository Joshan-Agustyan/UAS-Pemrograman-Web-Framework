"""Content-Based Filtering: TF-IDF + Cosine Similarity (PHASE 3-B)."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import ContentConfig


def build_tfidf(texts: list[str], config: ContentConfig | None = None):
    """Fit TfidfVectorizer pada teks buku (judul + penulis + tag).

    Baris hasil sudah L2-normalized, sehingga dot product = cosine similarity.
    """
    config = config or ContentConfig()
    vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english", min_df=config.min_df, max_df=config.max_df,
        sublinear_tf=config.sublinear_tf, norm="l2",
    )
    matrix = vectorizer.fit_transform(texts).tocsr()
    # stop_words_ hanya berisi kata yang dibuang; bisa sangat besar dan tidak perlu disimpan.
    if hasattr(vectorizer, "stop_words_"):
        try:
            del vectorizer.stop_words_
        except AttributeError:
            pass
    return vectorizer, matrix


def build_user_profile(tfidf_matrix, item_idx, ratings, center: float = 3.0):
    """Profil preferensi pengguna di ruang TF-IDF (matriks sparse 1 x V, L2-normalized).

    Bobot tiap buku = rating - center. Rating tinggi memberi bobot positif besar,
    rating rendah memberi bobot negatif (preferensi negatif), rating = center netral.
    Mengembalikan None bila semua bobot nol (profil tidak informatif).
    """
    weights = np.asarray(ratings, dtype=np.float64) - center
    if not np.any(weights):
        return None
    profile = sparse.csr_matrix(weights) @ tfidf_matrix[np.asarray(item_idx)]
    norm = float(np.sqrt(profile.multiply(profile).sum()))
    if norm < 1e-12:
        return None
    return profile / norm


def content_scores(tfidf_matrix, profile, item_idx=None) -> np.ndarray:
    """Cosine similarity profil pengguna terhadap item (rentang -1..1 karena bobot negatif)."""
    rows = tfidf_matrix if item_idx is None else tfidf_matrix[np.asarray(item_idx)]
    return np.asarray((rows @ profile.T).todense()).ravel()


def predict_ratings_knn(tfidf_matrix, train_idx, train_ratings, target_idx,
                        k: int = 20, shrinkage: float = 0.1) -> np.ndarray:
    """Estimasi rating content-based: rata-rata rating pengguna + koreksi dari buku mirip.

    pred = mean_user + sum(sim * (rating - mean_user)) / (sum(sim) + shrinkage)
    dihitung hanya dari k buku terdekat yang sudah dinilai pengguna.
    """
    train_ratings = np.asarray(train_ratings, dtype=np.float64)
    mean_user = float(train_ratings.mean())
    sims = (tfidf_matrix[np.asarray(target_idx)] @ tfidf_matrix[np.asarray(train_idx)].T).toarray()
    if sims.shape[1] > k:
        kth = np.partition(sims, -k, axis=1)[:, -k][:, None]
        sims = np.where(sims >= kth, sims, 0.0)
    numerator = sims @ (train_ratings - mean_user)
    denominator = sims.sum(axis=1) + shrinkage
    return np.clip(mean_user + numerator / denominator, 1.0, 5.0)
