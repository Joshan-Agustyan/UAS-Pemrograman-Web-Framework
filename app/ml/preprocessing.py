"""Preprocessing dataset Goodbooks-10k (PHASE 2).

Tahapan: cek file -> bersihkan books -> bersihkan ratings -> olah tag ->
bentuk teks fitur TF-IDF -> mapping ID -> user-item matrix.

Modul ini hanya memakai pandas/numpy/scipy supaya bisa dijalankan tanpa FastAPI.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .config import PreprocessConfig

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "books.csv": [
        "book_id", "goodreads_book_id", "authors", "original_publication_year",
        "title", "average_rating", "ratings_count", "image_url",
    ],
    "ratings.csv": ["user_id", "book_id", "rating"],
    "book_tags.csv": ["goodreads_book_id", "tag_id", "count"],
    "tags.csv": ["tag_id", "tag_name"],
}

DOWNLOAD_HELP = (
    "Dataset Goodbooks-10k belum lengkap. Unduh dari "
    "https://github.com/zygmuntz/goodbooks-10k (menu Releases atau tombol Code > Download ZIP), "
    "lalu letakkan books.csv, ratings.csv, book_tags.csv, dan tags.csv di folder data/raw/."
)


class DatasetNotFoundError(FileNotFoundError):
    """File dataset belum tersedia di DATASET_DIR."""


class DatasetFormatError(ValueError):
    """File dataset ada, tetapi kolom yang dibutuhkan tidak lengkap."""


# --------------------------------------------------------------------------- loading
def check_dataset_files(dataset_dir: str | Path) -> None:
    dataset_dir = Path(dataset_dir)
    missing = [name for name in REQUIRED_COLUMNS if not (dataset_dir / name).is_file()]
    if missing:
        raise DatasetNotFoundError(
            f"File tidak ditemukan di '{dataset_dir}': {', '.join(missing)}. {DOWNLOAD_HELP}"
        )


def load_raw_dataset(dataset_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Membaca keempat file CSV mentah dan memastikan kolom wajib tersedia."""
    check_dataset_files(dataset_dir)
    frames: dict[str, pd.DataFrame] = {}
    for name, required in REQUIRED_COLUMNS.items():
        df = pd.read_csv(Path(dataset_dir) / name)
        absent = [c for c in required if c not in df.columns]
        if absent:
            raise DatasetFormatError(f"{name} tidak memiliki kolom: {', '.join(absent)}")
        frames[name] = df
        logger.info("Membaca %s: %d baris", name, len(df))
    return frames


# --------------------------------------------------------------------------- books
def clean_books(books: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Membersihkan metadata buku (missing value, duplikasi, validitas ID dan nilai)."""
    report = report if report is not None else {}
    keep = [c for c in (
        "book_id", "goodreads_book_id", "authors", "original_publication_year",
        "original_title", "title", "average_rating", "ratings_count", "image_url",
    ) if c in books.columns]
    df = books[keep].copy()
    report["books_raw_rows"] = int(len(df))
    report["books_missing_before"] = {c: int(v) for c, v in df.isna().sum().items() if v > 0}

    df = df.dropna(subset=["book_id", "goodreads_book_id"])
    df["book_id"] = df["book_id"].astype("int64")
    df["goodreads_book_id"] = df["goodreads_book_id"].astype("int64")

    n = len(df)
    df = df.drop_duplicates(subset="book_id", keep="first")
    report["books_duplicate_ids_removed"] = int(n - len(df))

    # Judul: pakai original_title bila title kosong.
    title = df["title"].fillna("").astype(str).str.strip()
    if "original_title" in df.columns:
        original = df["original_title"].fillna("").astype(str).str.strip()
        title = title.where(title != "", original)
    df["title"] = title
    n = len(df)
    df = df[df["title"] != ""]
    report["books_without_title_removed"] = int(n - len(df))

    authors = df["authors"].fillna("").astype(str).str.strip()
    df["authors"] = authors.where(authors != "", "Unknown")

    year = pd.to_numeric(df["original_publication_year"], errors="coerce")
    year = year.where((year >= -3000) & (year <= 2100))
    df["publication_year"] = year.round().astype("Int64")

    avg = pd.to_numeric(df["average_rating"], errors="coerce")
    df["average_rating"] = avg.where((avg >= 0) & (avg <= 5))
    df["ratings_count"] = pd.to_numeric(df["ratings_count"], errors="coerce").fillna(0).astype("int64")
    df["image_url"] = df["image_url"].fillna("").astype(str).str.strip()

    cols = ["book_id", "goodreads_book_id", "title", "authors", "publication_year",
            "average_rating", "ratings_count", "image_url"]
    out = df[cols].sort_values("book_id").reset_index(drop=True)
    report["books_clean_rows"] = int(len(out))
    return out


# --------------------------------------------------------------------------- ratings
def clean_ratings(ratings: pd.DataFrame, valid_book_ids, report: dict | None = None) -> pd.DataFrame:
    """Membersihkan rating: missing, nilai tidak valid (harus 1-5), ID tidak dikenal, duplikasi."""
    report = report if report is not None else {}
    df = ratings[["user_id", "book_id", "rating"]].copy()
    report["ratings_raw_rows"] = int(len(df))
    report["ratings_rows_with_missing"] = int(df.isna().any(axis=1).sum())

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()

    valid_value = df["rating"].between(1, 5) & (df["rating"] == df["rating"].round())
    report["ratings_invalid_value_removed"] = int((~valid_value).sum())
    df = df[valid_value]

    valid_user = df["user_id"] > 0
    report["ratings_invalid_user_removed"] = int((~valid_user).sum())
    df = df[valid_user]

    known = df["book_id"].isin(set(int(b) for b in valid_book_ids))
    report["ratings_unknown_book_removed"] = int((~known).sum())
    df = df[known]

    df = df.astype({"user_id": "int64", "book_id": "int64", "rating": "int8"})
    dup = df.duplicated(subset=["user_id", "book_id"], keep="last")
    report["ratings_duplicates_removed"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)

    report["ratings_clean_rows"] = int(len(df))
    report["users_clean"] = int(df["user_id"].nunique())
    return df


# --------------------------------------------------------------------------- tags
# Tag generik: rak pribadi pembaca, bukan karakteristik isi buku.
GENERIC_TAG_EXACT = {
    "to-read", "favorites", "favourites", "currently-reading", "owned", "owned-books",
    "books-i-own", "my-books", "my-library", "library", "default", "kindle", "ebook",
    "ebooks", "e-book", "audiobook", "audiobooks", "audio", "wish-list", "wishlist",
    "to-buy", "book-club", "bookclub", "all-time-favorites", "favorite-books",
    "favorite", "favourite", "re-read", "reread", "dnf", "abandoned", "unfinished",
    "did-not-finish", "not-finished", "tbr", "books", "book", "novels", "novel",
    "read", "reading", "have", "own", "i-own", "owned-by-me", "bookshelf", "shelfari",
    "nook", "ibooks", "audible", "paperback", "hardcover", "purchased", "bought",
}
GENERIC_TAG_PARTS = {
    "read", "reading", "owned", "own", "library", "favorite", "favorites", "favourite",
    "favourites", "kindle", "ebook", "ebooks", "audiobook", "audiobooks", "audio",
    "wishlist", "wish", "shelf", "shelves", "buy", "default", "finished", "dnf",
    "abandoned", "unread", "borrowed", "tbr", "gift", "gifts",
}
_YEAR_PART = re.compile(r"^(19|20)\d{2}$")


def is_generic_tag(name: str) -> bool:
    """True bila tag tidak membantu mengenali karakteristik buku."""
    name = (name or "").strip().lower()
    if not name or name in GENERIC_TAG_EXACT:
        return True
    parts = re.split(r"[-_\s]+", name)
    if any(p in GENERIC_TAG_PARTS or _YEAR_PART.match(p) for p in parts):
        return True
    return not re.search(r"[a-z]", name)  # tag tanpa huruf (angka/simbol saja)


def build_book_tags(book_tags: pd.DataFrame, tags: pd.DataFrame, books: pd.DataFrame,
                    top_n: int = 10, report: dict | None = None) -> dict[int, list[str]]:
    """Menghasilkan {book_id: [tag, ...]} (tag non-generik terbanyak dulu).

    Catatan penting: book_tags.csv memakai `goodreads_book_id`, bukan `book_id`.
    """
    report = report if report is not None else {}
    bt = book_tags[["goodreads_book_id", "tag_id", "count"]].dropna().astype("int64")
    report["book_tags_raw_rows"] = int(len(bt))

    n = len(bt)
    bt = bt.groupby(["goodreads_book_id", "tag_id"], as_index=False)["count"].sum()
    report["book_tags_duplicate_pairs_merged"] = int(n - len(bt))

    tag_names = tags[["tag_id", "tag_name"]].dropna().copy()
    tag_names["tag_id"] = tag_names["tag_id"].astype("int64")
    tag_names["tag_name"] = tag_names["tag_name"].astype(str).str.strip().str.lower()
    tag_names = tag_names.drop_duplicates("tag_id")
    tag_names["generic"] = tag_names["tag_name"].map(is_generic_tag)

    bt = bt.merge(tag_names, on="tag_id", how="inner")
    removed = bt[bt["generic"]].groupby("tag_name")["count"].sum().sort_values(ascending=False)
    report["generic_tags_distinct_removed"] = int(len(removed))
    report["generic_tags_top_removed"] = [str(t) for t in removed.head(25).index]
    bt = bt[~bt["generic"]]

    gid = books[["book_id", "goodreads_book_id"]]
    bt = bt.merge(gid, on="goodreads_book_id", how="inner")
    bt = bt.sort_values(["book_id", "count"], ascending=[True, False])
    top = bt.groupby("book_id").head(top_n)

    result = {int(b): list(g["tag_name"]) for b, g in top.groupby("book_id")}
    report["books_without_tags"] = int(len(books) - len(result))
    return result


def split_tags(tag_string) -> list[str]:
    """'fantasy, young-adult' -> ['fantasy', 'young-adult']"""
    if not isinstance(tag_string, str):
        return []
    return [t.strip() for t in tag_string.split(",") if t.strip()]


# --------------------------------------------------------------------------- text features
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_text(text: str) -> str:
    """Lowercase, buang tanda baca, rapikan spasi."""
    return " ".join(_WORD.findall(str(text).lower()))


def author_tokens(authors: str) -> list[str]:
    """'J.K. Rowling, Mary GrandPre' -> ['author_j_k_rowling', 'author_mary_grandpre']"""
    tokens = []
    for name in str(authors).split(","):
        words = _WORD.findall(name.lower())
        if words and words != ["unknown"]:
            tokens.append("author_" + "_".join(words))
    return tokens


def tag_token(tag: str) -> str:
    return "_".join(_WORD.findall(tag.lower()))


def build_book_text(title: str, authors: str, tags: list[str], author_weight: int = 2) -> str:
    """Judul + penulis + tag digabung menjadi satu teks per buku untuk TF-IDF."""
    parts = [normalize_text(title)]
    parts.extend(author_tokens(authors) * max(1, author_weight))
    parts.extend(t for t in (tag_token(x) for x in tags) if t)
    return " ".join(p for p in parts if p)


def build_text_features(books: pd.DataFrame, author_weight: int = 2) -> list[str]:
    """Daftar teks (urutan sama dengan baris `books`). Membutuhkan kolom tags (string)."""
    tags_col = books["tags"] if "tags" in books.columns else [""] * len(books)
    return [
        build_book_text(t, a, split_tags(g), author_weight)
        for t, a, g in zip(books["title"], books["authors"], tags_col)
    ]


# --------------------------------------------------------------------------- mapping & matrix
@dataclass
class ProcessedData:
    books: pd.DataFrame          # urut book_id; posisi baris = indeks item
    book_ids: np.ndarray         # book_id asli per indeks item
    user_ids: np.ndarray         # user_id asli per indeks user
    user_idx: np.ndarray
    item_idx: np.ndarray
    ratings: np.ndarray          # float64

    @property
    def n_users(self) -> int:
        return int(len(self.user_ids))

    @property
    def n_items(self) -> int:
        return int(len(self.book_ids))


def build_index_mappings(books: pd.DataFrame, ratings: pd.DataFrame) -> ProcessedData:
    """Mengubah ID asli menjadi indeks 0..n-1 untuk matriks. Buku diurutkan menurut book_id."""
    books = books.sort_values("book_id").reset_index(drop=True)
    book_ids = books["book_id"].to_numpy(dtype=np.int64)
    user_ids, user_idx = np.unique(ratings["user_id"].to_numpy(dtype=np.int64), return_inverse=True)
    item_idx = np.searchsorted(book_ids, ratings["book_id"].to_numpy(dtype=np.int64))
    if len(item_idx) and not np.array_equal(book_ids[item_idx], ratings["book_id"].to_numpy()):
        raise DatasetFormatError("Ada rating yang merujuk ke book_id yang tidak ada di katalog.")
    return ProcessedData(
        books=books, book_ids=book_ids, user_ids=user_ids,
        user_idx=user_idx.astype(np.int64), item_idx=item_idx.astype(np.int64),
        ratings=ratings["rating"].to_numpy(dtype=np.float64),
    )


def build_interaction_matrix(user_idx, item_idx, values, n_users: int, n_items: int) -> sparse.csr_matrix:
    """User-item interaction matrix (sparse CSR). `values` boleh rating asli atau residual."""
    return sparse.csr_matrix(
        (np.asarray(values, dtype=np.float64), (np.asarray(user_idx), np.asarray(item_idx))),
        shape=(n_users, n_items),
    )


# --------------------------------------------------------------------------- pipeline
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def save_json(path: str | Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(data), fh, indent=2, ensure_ascii=False)


def run_preprocessing(dataset_dir: str | Path, processed_dir: str | Path,
                      config: PreprocessConfig | None = None) -> dict:
    """Menjalankan seluruh preprocessing dan menyimpan hasil ke data/processed/."""
    from .eda import compute_dataset_stats  # import lokal agar tidak melingkar

    config = config or PreprocessConfig()
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_dataset(dataset_dir)
    report: dict = {}
    books = clean_books(raw["books.csv"], report)
    ratings = clean_ratings(raw["ratings.csv"], books["book_id"].to_numpy(), report)
    tags_by_book = build_book_tags(raw["book_tags.csv"], raw["tags.csv"], books,
                                   config.top_tags_per_book, report)
    books["tags"] = [", ".join(tags_by_book.get(int(b), [])) for b in books["book_id"]]

    out_books = books.drop(columns=["goodreads_book_id"])
    out_books.to_csv(processed_dir / "books_clean.csv", index=False)
    np.savez_compressed(
        processed_dir / "ratings_clean.npz",
        user_id=ratings["user_id"].to_numpy(np.int64),
        book_id=ratings["book_id"].to_numpy(np.int64),
        rating=ratings["rating"].to_numpy(np.int8),
    )
    save_json(processed_dir / "preprocessing_report.json", report)
    save_json(processed_dir / "dataset_stats.json", compute_dataset_stats(out_books, ratings))
    logger.info("Preprocessing selesai: %s", report)
    return report


def load_books_clean(processed_dir: str | Path) -> pd.DataFrame:
    """Membaca data/processed/books_clean.csv (katalog bersih, termasuk kolom tags)."""
    path = Path(processed_dir) / "books_clean.csv"
    if not path.is_file():
        raise DatasetNotFoundError(
            f"'{path}' belum ada. Jalankan preprocessing dulu: python -m scripts.prepare_data")
    books = pd.read_csv(
        path, keep_default_na=False,
        na_values={"publication_year": [""], "average_rating": [""]},
        dtype={"tags": str, "image_url": str, "authors": str, "title": str},
    )
    books["tags"] = books["tags"].fillna("")
    books["publication_year"] = pd.to_numeric(books["publication_year"], errors="coerce").astype("Int64")
    return books


def load_processed(processed_dir: str | Path) -> ProcessedData:
    """Membaca hasil run_preprocessing()."""
    processed_dir = Path(processed_dir)
    ratings_path = processed_dir / "ratings_clean.npz"
    books = load_books_clean(processed_dir)
    if not ratings_path.is_file():
        raise DatasetNotFoundError(
            f"'{ratings_path}' belum ada. Jalankan preprocessing dulu: python -m scripts.prepare_data")
    with np.load(ratings_path) as npz:
        ratings = pd.DataFrame({k: npz[k] for k in ("user_id", "book_id", "rating")})
    return build_index_mappings(books, ratings)
