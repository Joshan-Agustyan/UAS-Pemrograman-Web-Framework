"""Menyiapkan data evaluasi/metadata model dan statistik dataset untuk template."""
from __future__ import annotations

import json
from pathlib import Path

MODEL_LABELS = {
    "baseline": "Baseline (popularity + bias)",
    "collaborative": "Collaborative Filtering (SVD)",
    "content_based": "Content-Based (TF-IDF)",
    "hybrid": "Hybrid (tuned weight)",
    "hybrid_initial_weights": "Hybrid (initial 0.7 / 0.3)",
}


def load_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def evaluation_rows(evaluation: dict | None) -> list[dict]:
    """Baris tabel perbandingan, memakai angka asli dari evaluation.json."""
    if not evaluation:
        return []
    k = evaluation_k(evaluation)
    rows = []
    for key, label in MODEL_LABELS.items():
        m = evaluation["test"].get(key)
        if m:
            rows.append({
                "key": key, "label": label, "rmse": m["rmse"], "mae": m["mae"],
                "precision": m[f"precision@{k}"], "recall": m[f"recall@{k}"], "ndcg": m[f"ndcg@{k}"],
            })
    return rows


def evaluation_k(evaluation: dict | None) -> int:
    ks = (evaluation or {}).get("k_values", [10])
    return 10 if 10 in ks else ks[-1]
