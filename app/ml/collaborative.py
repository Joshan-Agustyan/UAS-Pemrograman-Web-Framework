"""Collaborative Filtering berbasis TruncatedSVD (PHASE 3-A).

Alur:
1. Hitung baseline: rata-rata global + bias buku + bias pengguna (diredam / damped).
2. Centering: residual = rating - (mu + b_user + b_item), disimpan di matriks sparse.
3. TruncatedSVD pada matriks residual -> latent factors.
4. Pengguna baru (aplikasi) tidak ada di matriks latih. Profil latennya diestimasi dari
   rating yang ia berikan lewat regularized least squares (ridge) terhadap item factors.
   Tidak ada User ID dataset palsu yang dipakai.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD

from .config import CollaborativeConfig
from .preprocessing import build_interaction_matrix


@dataclass
class CFModel:
    global_mean: float
    item_bias: np.ndarray        # (n_items,)
    item_factors: np.ndarray     # (n_items, k) -> V * Sigma, diskalakan
    svd: TruncatedSVD
    config: CollaborativeConfig

    @property
    def n_items(self) -> int:
        return int(self.item_factors.shape[0])


def compute_baselines(user_idx, item_idx, ratings, n_users: int, n_items: int,
                      reg_item: float, reg_user: float):
    """Rata-rata global, bias buku, bias pengguna (dengan damping agar stabil untuk data sedikit)."""
    ratings = np.asarray(ratings, dtype=np.float64)
    mu = float(ratings.mean())
    item_sum = np.bincount(item_idx, weights=ratings - mu, minlength=n_items)
    item_cnt = np.bincount(item_idx, minlength=n_items)
    b_item = item_sum / (item_cnt + reg_item)
    resid = ratings - mu - b_item[item_idx]
    user_sum = np.bincount(user_idx, weights=resid, minlength=n_users)
    user_cnt = np.bincount(user_idx, minlength=n_users)
    b_user = user_sum / (user_cnt + reg_user)
    return mu, b_item, b_user


def scale_item_factors(svd: TruncatedSVD) -> np.ndarray:
    """Item factors = V * Sigma, lalu diskalakan agar rata-rata norma kuadrat = 1.

    Skala ini membuat ridge_lambda mudah ditafsirkan (lambda=1 ~ bobot satu rating).
    Prediksi tidak berubah oleh skala; hanya kekuatan regularisasi yang terpengaruh.
    """
    q = svd.components_.T * svd.singular_values_
    scale = np.sqrt(np.mean(np.sum(q ** 2, axis=1)))
    return q / scale if scale > 0 else q


def fit_cf(user_idx, item_idx, ratings, n_users: int, n_items: int,
           config: CollaborativeConfig | None = None) -> CFModel:
    config = config or CollaborativeConfig()
    mu, b_item, b_user = compute_baselines(
        user_idx, item_idx, ratings, n_users, n_items, config.reg_item_bias, config.reg_user_bias
    )
    residual = np.asarray(ratings, dtype=np.float64) - mu - b_item[item_idx] - b_user[user_idx]
    matrix = build_interaction_matrix(user_idx, item_idx, residual, n_users, n_items)

    k = max(1, min(config.n_components, min(matrix.shape) - 1))
    svd = TruncatedSVD(n_components=k, n_iter=config.n_iter, random_state=config.random_state)
    svd.fit(matrix)
    return CFModel(mu, b_item, scale_item_factors(svd), svd, config)


def fold_in_user(model: CFModel, item_idx, ratings, ridge_lambda: float | None = None):
    """Estimasi (bias_user, latent_vector) untuk pengguna yang tidak ada di data latih.

    Meminimalkan  sum_j (resid_j - p . q_j)^2 + lambda * ||p||^2  (regularized least squares).
    """
    item_idx = np.asarray(item_idx, dtype=np.int64)
    r = np.asarray(ratings, dtype=np.float64)
    lam = model.config.ridge_lambda if ridge_lambda is None else ridge_lambda

    resid0 = r - model.global_mean - model.item_bias[item_idx]
    b_user = float(resid0.sum() / (len(r) + model.config.reg_user_bias))
    resid = resid0 - b_user

    q = model.item_factors[item_idx]
    a = q.T @ q + lam * np.eye(q.shape[1])
    p = np.linalg.solve(a, q.T @ resid)
    return b_user, p


def predict_ratings(model: CFModel, b_user: float, p: np.ndarray, item_idx=None,
                    clip: bool = True) -> np.ndarray:
    """Estimasi rating untuk item tertentu (atau semua item). clip=False untuk ranking."""
    if item_idx is None:
        pred = model.global_mean + b_user + model.item_bias + model.item_factors @ p
    else:
        item_idx = np.asarray(item_idx, dtype=np.int64)
        pred = (model.global_mean + b_user + model.item_bias[item_idx]
                + model.item_factors[item_idx] @ p)
    return np.clip(pred, 1.0, 5.0) if clip else pred


def predict_baseline(model: CFModel, b_user: float, item_idx) -> np.ndarray:
    """Baseline tanpa latent factors (mu + b_user + b_item), dipakai sebagai pembanding."""
    item_idx = np.asarray(item_idx, dtype=np.int64)
    return np.clip(model.global_mean + b_user + model.item_bias[item_idx], 1.0, 5.0)
