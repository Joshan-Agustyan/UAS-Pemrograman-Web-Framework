"""Weighted Hybrid Recommendation (PHASE 3-C).

Hybrid Score = w_cf * CF_norm + (1 - w_cf) * CB_norm
Bobot awal 0.7 / 0.3 hanyalah titik awal; nilai terbaik dicari di validation set.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def validate_weight(cf_weight: float) -> float:
    cf_weight = float(cf_weight)
    if not 0.0 <= cf_weight <= 1.0:
        raise ValueError("Bobot Collaborative Filtering harus berada di rentang 0..1.")
    return cf_weight


def minmax(values) -> np.ndarray:
    """Normalisasi min-max ke 0..1 pada kumpulan kandidat. Konstan -> semua 0."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-12:
        return np.zeros_like(values)
    return (values - low) / (high - low)


@dataclass
class ScoreBundle:
    cf: np.ndarray               # 0..1
    cb: np.ndarray               # 0..1
    hybrid: np.ndarray           # 0..1
    effective_cf_weight: float   # 1.0 bila content-based tidak tersedia


def combine_scores(cf_raw, cb_raw, cf_weight: float) -> ScoreBundle:
    """Normalisasi kedua skor pada kandidat yang sama lalu gabungkan.

    cb_raw=None berarti profil content-based tidak bisa dibentuk; hybrid = CF saja.
    """
    w = validate_weight(cf_weight)
    cf = minmax(cf_raw)
    if cb_raw is None:
        return ScoreBundle(cf, np.zeros_like(cf), cf.copy(), 1.0)
    cb = minmax(cb_raw)
    return ScoreBundle(cf, cb, w * cf + (1.0 - w) * cb, w)


def blend_ratings(cf_pred, cb_pred, cf_weight: float) -> np.ndarray:
    """Gabungan estimasi rating (skala 1-5) untuk evaluasi RMSE/MAE."""
    w = validate_weight(cf_weight)
    return w * np.asarray(cf_pred, dtype=np.float64) + (1.0 - w) * np.asarray(cb_pred, dtype=np.float64)


def top_n_indices(scores, n: int, exclude=None) -> np.ndarray:
    """Indeks n skor tertinggi (urut menurun), mengabaikan indeks di `exclude`."""
    scores = np.asarray(scores, dtype=np.float64).copy()
    if exclude is not None and len(exclude):
        scores[np.asarray(list(exclude), dtype=np.int64)] = -np.inf
    n = min(n, int(np.isfinite(scores).sum()))
    if n <= 0:
        return np.array([], dtype=np.int64)
    part = np.argpartition(-scores, n - 1)[:n]
    return part[np.argsort(-scores[part], kind="stable")]
