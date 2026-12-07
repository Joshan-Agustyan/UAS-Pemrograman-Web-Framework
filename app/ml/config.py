"""Konfigurasi semua parameter Machine Learning dalam satu tempat.

Semua nilai di sini adalah *titik awal*, bukan nilai yang sudah terbukti optimal.
Parameter yang penting (bobot hybrid dan ridge_lambda) di-tuning di validation set
oleh `train.py`; hasilnya disimpan di artefak dan dipakai aplikasi web.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class PreprocessConfig:
    top_tags_per_book: int = 10   # jumlah tag (setelah filter tag generik) per buku
    author_weight: int = 2        # token penulis diulang N kali di teks TF-IDF


@dataclass
class CollaborativeConfig:
    n_components: int = 50        # jumlah latent factors TruncatedSVD
    n_iter: int = 7               # iterasi randomized SVD
    random_state: int = 42
    reg_user_bias: float = 10.0   # peredam (damping) bias pengguna
    reg_item_bias: float = 25.0   # peredam (damping) bias buku
    ridge_lambda: float = 1.0     # regularisasi saat estimasi profil pengguna baru


@dataclass
class ContentConfig:
    min_df: int = 2
    max_df: float = 0.5
    sublinear_tf: bool = True
    rating_center: float = 3.0    # rating di atas ini = preferensi positif, di bawah = negatif
    liked_threshold: int = 4      # rating >= ini dianggap "disukai" (untuk alasan rekomendasi)
    knn_k: int = 20               # tetangga terdekat untuk estimasi rating content-based
    knn_shrinkage: float = 0.1


@dataclass
class EvaluationConfig:
    test_fraction: float = 0.2    # per pengguna
    val_fraction: float = 0.1     # per pengguna (untuk tuning bobot)
    min_user_ratings: int = 10    # pengguna dengan rating lebih sedikit tidak di-split
    n_eval_users: int = 2000      # jumlah pengguna sampel untuk evaluasi (None = semua)
    n_negatives: int = 100        # kandidat negatif per pengguna untuk evaluasi ranking
    positive_threshold: int = 4   # rating >= ini dianggap relevan (positif)
    top_k: tuple = (5, 10, 20)
    primary_k: int = 10           # K yang dipakai untuk memilih bobot terbaik
    seed: int = 42


@dataclass
class TrainConfig:
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    cf: CollaborativeConfig = field(default_factory=CollaborativeConfig)
    cb: ContentConfig = field(default_factory=ContentConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    default_cf_weight: float = 0.7  # bobot awal; dipakai bila evaluasi di-skip
    ridge_lambda_grid: tuple = (0.3, 1.0, 3.0)
    weight_grid: tuple = tuple(round(i / 10, 1) for i in range(11))  # bobot CF 0.0 .. 1.0

    def to_dict(self) -> dict:
        return asdict(self)
