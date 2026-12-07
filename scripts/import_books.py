"""Impor katalog buku bersih (data/processed/books_clean.csv) ke tabel `books` di PostgreSQL.

    alembic upgrade head              # buat tabel (sekali)
    python -m scripts.prepare_data    # hasilkan books_clean.csv
    python -m scripts.import_books    # isi tabel books (aman dijalankan ulang: upsert)
"""
from __future__ import annotations

import argparse

import pandas as pd
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import OperationalError, ProgrammingError

from app import database
from app.config import get_settings
from app.ml.preprocessing import DatasetNotFoundError, load_books_clean
from app.models import Book

UPDATE_COLUMNS = ("title", "authors", "publication_year", "average_rating",
                  "ratings_count", "image_url", "tags")


def _none_if_na(value, cast):
    return None if pd.isna(value) else cast(value)


def book_rows(books: pd.DataFrame) -> list[dict]:
    """DataFrame -> list dict bertipe Python biasa (psycopg tidak menerima numpy / pd.NA)."""
    rows = []
    for r in books.itertuples(index=False):
        rows.append({
            "id": int(r.book_id), "title": str(r.title), "authors": str(r.authors),
            "publication_year": _none_if_na(r.publication_year, int),
            "average_rating": _none_if_na(r.average_rating, float),
            "ratings_count": int(r.ratings_count),
            "image_url": str(r.image_url) or None, "tags": str(r.tags),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Impor katalog buku ke PostgreSQL")
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--chunk-size", type=int, default=1000)
    args = parser.parse_args()
    settings = get_settings()

    try:
        books = load_books_clean(args.processed_dir or settings.processed_path)
    except DatasetNotFoundError as exc:
        raise SystemExit(f"\nERROR: {exc}\n")

    try:
        database.init_engine(settings.database_url)
        database.check_connection()
    except Exception as exc:
        raise SystemExit(f"\nERROR: tidak dapat terhubung ke PostgreSQL: {exc}\n"
                         "Periksa DATABASE_URL di file .env dan pastikan PostgreSQL berjalan.\n")

    rows = book_rows(books)
    session = database._session_factory()
    try:
        for start in range(0, len(rows), args.chunk_size):
            stmt = insert(Book).values(rows[start:start + args.chunk_size])
            stmt = stmt.on_conflict_do_update(
                index_elements=[Book.id], set_={c: stmt.excluded[c] for c in UPDATE_COLUMNS})
            session.execute(stmt)
        session.commit()
    except (ProgrammingError, OperationalError) as exc:
        session.rollback()
        raise SystemExit(f"\nERROR: gagal menulis ke tabel books: {exc.orig}\n"
                         "Pastikan migration sudah dijalankan: alembic upgrade head\n")
    finally:
        session.close()
    print(f"Selesai: {len(rows)} buku diimpor/diperbarui di tabel books.")


if __name__ == "__main__":
    main()
