"""Evaluasi model rekomendasi (PHASE 4).

Metrik rating : RMSE, MAE (pada rating yang di-hold-out).
Metrik ranking: Precision@K, Recall@K, NDCG@K dengan protokol
                "held-out positive + sampled negative candidates".

Pembagian data dilakukan PER PENGGUNA (train / validation / test) sehingga data test
tidak pernah masuk ke proses training. Seed tetap agar hasil bisa direproduksi.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from .collaborative import fit_cf, fold_in_user, predict_baseline, predict_ratings
from .config import CollaborativeConfig, ContentConfig, EvaluationConfig
from .content_based import build_user_profile, content_scores, predict_ratings_knn
from .hybrid import blend_ratings, combine_scores

logger = logging.getLogger(__name__)

LIMITATIONS = [
    "Buku yang tidak mendapat rating belum tentu tidak disukai; kandidat negatif hasil sampling "
    "bisa saja sebenarnya akan disukai pengguna, sehingga Precision/Recall cenderung terlalu rendah.",
    "Kandidat negatif diambil acak seragam dari buku yang belum dinilai, sehingga evaluasi lebih "
    "mudah daripada memilih dari seluruh katalog; bandingkan antar model, bukan sebagai angka mutlak.",
    "Evaluasi memakai pengguna dataset yang rata-rata punya banyak rating, sedangkan pengguna aplikasi "
    "biasanya hanya memberi sedikit rating (cold-start ringan), jadi performa nyata bisa berbeda.",
    "Metrik dihitung pada sampel pengguna (n_eval_users), bukan seluruh pengguna.",
]


# --------------------------------------------------------------------------- metrics
def rmse(y_true, y_pred) -> float:
    d = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(d ** 2)))


def mae(y_true, y_pred) -> float:
    d = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(d)))


def precision_at_k(relevance, k: int) -> float:
    """relevance: array 0/1 yang sudah diurutkan dari skor tertinggi."""
    return float(np.asarray(relevance, dtype=bool)[:k].sum() / k)


def recall_at_k(relevance, k: int, n_relevant: int) -> float:
    if n_relevant <= 0:
        return 0.0
    return float(np.asarray(relevance, dtype=bool)[:k].sum() / n_relevant)


def ndcg_at_k(relevance, k: int, n_relevant: int) -> float:
    rel = np.asarray(relevance, dtype=np.float64)[:k]
    dcg = float((rel / np.log2(np.arange(2, len(rel) + 2))).sum())
    ideal = min(int(n_relevant), k)
    idcg = float((1.0 / np.log2(np.arange(2, ideal + 2))).sum())
    return dcg / idcg if idcg > 0 else 0.0


# --------------------------------------------------------------------------- splitting
def split_ratings_per_user(user_idx, item_idx, ratings, test_fraction: float, val_fraction: float,
                           min_user_ratings: int, seed: int) -> np.ndarray:
    """Mengembalikan array part per rating: 0=train, 1=validation, 2=test.

    Tiap pengguna dengan >= min_user_ratings rating dipecah sendiri-sendiri secara acak;
    pengguna dengan rating lebih sedikit seluruhnya masuk train.
    """
    user_idx = np.asarray(user_idx)
    n = len(user_idx)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(n), user_idx))      # urut per user, acak di dalam user
    su = user_idx[order]
    starts = np.r_[0, np.flatnonzero(np.diff(su)) + 1]
    counts = np.diff(np.r_[starts, n])
    pos = np.arange(n) - np.repeat(starts, counts)
    per_user = np.repeat(counts, counts)

    n_test = np.maximum(1, np.floor(per_user * test_fraction)).astype(np.int64)
    n_val = np.maximum(1, np.floor(per_user * val_fraction)).astype(np.int64)
    eligible = per_user >= min_user_ratings

    part_sorted = np.zeros(n, dtype=np.int8)
    part_sorted[eligible & (pos < n_test)] = 2
    part_sorted[eligible & (pos >= n_test) & (pos < n_test + n_val)] = 1
    part = np.empty(n, dtype=np.int8)
    part[order] = part_sorted
    return part


def sample_negatives(rng, n_items: int, exclude: set, n: int) -> np.ndarray:
    """Sampel n item acak yang belum pernah dinilai pengguna (tidak ada di `exclude`)."""
    available = n_items - len(exclude)
    if n >= available:
        return np.array([i for i in range(n_items) if i not in exclude], dtype=np.int64)
    chosen: list[int] = []
    seen: set[int] = set()
    while len(chosen) < n:
        for c in rng.integers(0, n_items, size=n * 2):
            c = int(c)
            if c not in exclude and c not in seen:
                seen.add(c)
                chosen.append(c)
                if len(chosen) == n:
                    break
    return np.array(chosen, dtype=np.int64)


@dataclass
class UserSplit:
    user: int
    train_items: np.ndarray
    train_ratings: np.ndarray
    val_items: np.ndarray
    val_ratings: np.ndarray
    test_items: np.ndarray
    test_ratings: np.ndarray
    rated: set


def select_eval_users(user_idx, ratings, part, cfg: EvaluationConfig, rng) -> np.ndarray:
    """Pengguna yang punya minimal satu rating positif di validation DAN di test."""
    positive = np.asarray(ratings) >= cfg.positive_threshold
    val_users = np.unique(np.asarray(user_idx)[(part == 1) & positive])
    test_users = np.unique(np.asarray(user_idx)[(part == 2) & positive])
    eligible = np.intersect1d(val_users, test_users)
    if cfg.n_eval_users and len(eligible) > cfg.n_eval_users:
        eligible = np.sort(rng.choice(eligible, size=cfg.n_eval_users, replace=False))
    return eligible


def build_user_splits(user_idx, item_idx, ratings, part, eval_users) -> list[UserSplit]:
    user_idx, item_idx, ratings = np.asarray(user_idx), np.asarray(item_idx), np.asarray(ratings)
    sel = np.isin(user_idx, eval_users)
    u, it, r, p = user_idx[sel], item_idx[sel], ratings[sel], part[sel]
    if len(u) == 0:
        return []
    order = np.argsort(u, kind="stable")
    u, it, r, p = u[order], it[order], r[order], p[order]
    splits = []
    for g in np.split(np.arange(len(u)), np.flatnonzero(np.diff(u)) + 1):
        pg = p[g]
        splits.append(UserSplit(
            user=int(u[g[0]]),
            train_items=it[g][pg == 0], train_ratings=r[g][pg == 0],
            val_items=it[g][pg == 1], val_ratings=r[g][pg == 1],
            test_items=it[g][pg == 2], test_ratings=r[g][pg == 2],
            rated=set(int(x) for x in it[g]),
        ))
    return splits


# --------------------------------------------------------------------------- scoring caches
def _collect(splits, which, cf_model, tfidf, cb_cfg: ContentConfig, ridge_lambda: float,
             popularity, n_items: int, cfg: EvaluationConfig, seed: int) -> list[dict]:
    """Menghitung skor semua model sekali per pengguna, lalu dipakai ulang untuk tiap bobot."""
    rng = np.random.default_rng(seed)
    cache = []
    for s in splits:
        items, true = ((s.val_items, s.val_ratings) if which == "val"
                       else (s.test_items, s.test_ratings))
        b_user, p = fold_in_user(cf_model, s.train_items, s.train_ratings, ridge_lambda)
        profile = build_user_profile(tfidf, s.train_items, s.train_ratings, cb_cfg.rating_center)

        positives = items[true >= cfg.positive_threshold]
        negatives = sample_negatives(rng, n_items, s.rated, cfg.n_negatives)
        cand = np.concatenate([positives, negatives])
        labels = np.concatenate([np.ones(len(positives), bool), np.zeros(len(negatives), bool)])
        perm = rng.permutation(len(cand))        # acak urutan agar seri (tie) tidak bias
        cand, labels = cand[perm], labels[perm]

        cache.append({
            "labels": labels,
            "cf_rank": predict_ratings(cf_model, b_user, p, cand, clip=False),
            "cb_rank": content_scores(tfidf, profile, cand) if profile is not None else None,
            "pop_rank": popularity[cand].astype(np.float64),
            "y_true": true.astype(np.float64),
            "cf_rate": predict_ratings(cf_model, b_user, p, items),
            "cb_rate": predict_ratings_knn(tfidf, s.train_items, s.train_ratings, items,
                                           cb_cfg.knn_k, cb_cfg.knn_shrinkage),
            "base_rate": predict_baseline(cf_model, b_user, items),
        })
    return cache


def _summarize(cache: list[dict], mode: str, ks, cf_weight: float | None = None) -> dict:
    keys = [f"{m}@{k}" for m in ("precision", "recall", "ndcg") for k in ks]
    acc = {key: [] for key in keys}
    y_true, y_pred = [], []
    for c in cache:
        zeros = np.zeros(len(c["labels"]))
        if mode == "baseline":
            scores, pred = c["pop_rank"], c["base_rate"]
        elif mode == "collaborative":
            scores, pred = c["cf_rank"], c["cf_rate"]
        elif mode == "content_based":
            scores = c["cb_rank"] if c["cb_rank"] is not None else zeros
            pred = c["cb_rate"]
        elif mode == "hybrid":
            scores = combine_scores(c["cf_rank"], c["cb_rank"], cf_weight).hybrid
            pred = blend_ratings(c["cf_rate"], c["cb_rate"], cf_weight)
        else:
            raise ValueError(f"mode tidak dikenal: {mode}")

        rel = c["labels"][np.argsort(-scores, kind="stable")]
        n_rel = int(c["labels"].sum())
        for k in ks:
            acc[f"precision@{k}"].append(precision_at_k(rel, k))
            acc[f"recall@{k}"].append(recall_at_k(rel, k, n_rel))
            acc[f"ndcg@{k}"].append(ndcg_at_k(rel, k, n_rel))
        y_true.append(c["y_true"])
        y_pred.append(pred)

    out = {key: float(np.mean(v)) for key, v in acc.items()}
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    out["rmse"] = rmse(y_true, y_pred)
    out["mae"] = mae(y_true, y_pred)
    out["n_users"] = len(cache)
    out["n_rating_pairs"] = int(len(y_true))
    return out


# --------------------------------------------------------------------------- orchestrator
def run_evaluation(user_idx, item_idx, ratings, n_users: int, n_items: int, tfidf,
                   cf_cfg: CollaborativeConfig, cb_cfg: ContentConfig, eval_cfg: EvaluationConfig,
                   ridge_grid, weight_grid) -> dict:
    """Split -> latih CF pada train -> tuning di validation -> evaluasi di test."""
    started = time.time()
    user_idx, item_idx = np.asarray(user_idx), np.asarray(item_idx)
    ratings = np.asarray(ratings, dtype=np.float64)
    ks = tuple(eval_cfg.top_k)
    primary = f"ndcg@{eval_cfg.primary_k}"
    if eval_cfg.primary_k not in ks:
        raise ValueError("primary_k harus termasuk dalam top_k.")

    part = split_ratings_per_user(user_idx, item_idx, ratings, eval_cfg.test_fraction,
                                  eval_cfg.val_fraction, eval_cfg.min_user_ratings, eval_cfg.seed)
    train = part == 0
    logger.info("Split: train=%d val=%d test=%d", train.sum(), (part == 1).sum(), (part == 2).sum())

    cf_model = fit_cf(user_idx[train], item_idx[train], ratings[train], n_users, n_items, cf_cfg)
    popularity = np.bincount(item_idx[train], minlength=n_items)

    rng = np.random.default_rng(eval_cfg.seed)
    eval_users = select_eval_users(user_idx, ratings, part, eval_cfg, rng)
    if len(eval_users) == 0:
        raise ValueError("Tidak ada pengguna yang memenuhi syarat evaluasi (butuh rating positif "
                         "di validation dan test). Turunkan min_user_ratings atau gunakan data lebih besar.")
    splits = build_user_splits(user_idx, item_idx, ratings, part, eval_users)
    logger.info("Pengguna evaluasi: %d", len(splits))

    # 1) tuning ridge_lambda (CF saja) di validation
    ridge_results, val_caches = [], {}
    for lam in ridge_grid:
        cache = _collect(splits, "val", cf_model, tfidf, cb_cfg, lam, popularity, n_items,
                         eval_cfg, eval_cfg.seed + 1)
        val_caches[lam] = cache
        ridge_results.append({"ridge_lambda": float(lam), **_summarize(cache, "collaborative", ks)})
    best_lambda = max(ridge_results, key=lambda r: r[primary])["ridge_lambda"]

    # 2) tuning bobot hybrid di validation
    weight_results = []
    for w in weight_grid:
        weight_results.append({"cf_weight": float(w),
                               **_summarize(val_caches[best_lambda], "hybrid", ks, w)})
    best_weight = max(weight_results, key=lambda r: r[primary])["cf_weight"]

    # 3) evaluasi akhir di test (data yang tidak dipakai untuk tuning)
    test_cache = _collect(splits, "test", cf_model, tfidf, cb_cfg, best_lambda, popularity,
                          n_items, eval_cfg, eval_cfg.seed + 2)
    test = {
        "baseline": _summarize(test_cache, "baseline", ks),
        "collaborative": _summarize(test_cache, "collaborative", ks),
        "content_based": _summarize(test_cache, "content_based", ks),
        "hybrid": _summarize(test_cache, "hybrid", ks, best_weight),
        "hybrid_initial_weights": _summarize(test_cache, "hybrid", ks, 0.7),
    }

    return {
        "protocol": {
            "split": "per pengguna: train / validation / test",
            "test_fraction": eval_cfg.test_fraction,
            "val_fraction": eval_cfg.val_fraction,
            "min_user_ratings": eval_cfg.min_user_ratings,
            "seed": eval_cfg.seed,
            "n_train_ratings": int(train.sum()),
            "n_val_ratings": int((part == 1).sum()),
            "n_test_ratings": int((part == 2).sum()),
            "n_eval_users": int(len(splits)),
            "n_negatives_per_user": eval_cfg.n_negatives,
            "positive_threshold": eval_cfg.positive_threshold,
            "ranking_protocol": "held-out positive ratings + sampled negative candidates",
            "model_trained_on": "hanya data train (bukan model final yang dipakai aplikasi)",
            "limitations": LIMITATIONS,
        },
        "k_values": list(ks),
        "primary_metric": f"validation {primary}",
        "ridge_search": ridge_results,
        "weight_search": weight_results,
        "best": {"cf_weight": best_weight, "content_weight": round(1.0 - best_weight, 6),
                 "ridge_lambda": best_lambda},
        "test": test,
        "elapsed_seconds": round(time.time() - started, 1),
    }
