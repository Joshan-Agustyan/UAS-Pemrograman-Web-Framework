"""Logika katalog buku: pencarian, filter tag, sorting, dan statistik dari PostgreSQL."""
from __future__ import annotations

import time
from collections import Counter

from sqlalchemy import func, literal, or_, select
from sqlalchemy.orm import Session

from ..models import Book
from ..template_filters import has_cover

PER_PAGE = 24
SORT_OPTIONS = {
    "rating": "Highest rated",
    "popular": "Most rated",
    "newest": "Newest",
    "title": "Title A-Z",
}
MIN_RATINGS_FOR_TOP_RATED = 50_000   # buku dengan sedikit rating tidak layak masuk daftar "top rated"

_tag_cache: dict = {"at": 0.0, "counter": None}


def _escape_like(text: str) -> str:
    """Escape karakter khusus LIKE agar input pengguna diperlakukan sebagai teks biasa."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _filtered(stmt, q: str | None, tag: str | None):
    if q and q.strip():
        pattern = f"%{_escape_like(q.strip())}%"
        stmt = stmt.where(or_(Book.title.ilike(pattern, escape="\\"),
                              Book.authors.ilike(pattern, escape="\\")))
    if tag and tag.strip():
        wrapped = literal(", ") + Book.tags + literal(", ")      # ", a, b, c, "
        stmt = stmt.where(wrapped.ilike(f"%, {_escape_like(tag.strip().lower())}, %", escape="\\"))
    return stmt


def _ordered(stmt, sort: str):
    if sort == "popular":
        return stmt.order_by(Book.ratings_count.desc(), Book.id)
    if sort == "newest":
        return stmt.order_by(Book.publication_year.desc().nulls_last(), Book.ratings_count.desc())
    if sort == "title":
        return stmt.order_by(Book.title.asc(), Book.id)
    return stmt.order_by(Book.average_rating.desc().nulls_last(), Book.ratings_count.desc())


def search_books(db: Session, q: str | None = None, tag: str | None = None, sort: str = "rating",
                 page: int = 1, per_page: int = PER_PAGE) -> tuple[list[Book], int]:
    base = _filtered(select(Book), q, tag)
    total = db.scalar(select(func.count()).select_from(base.subquery())) or 0
    page = max(1, page)
    stmt = _ordered(base, sort).limit(per_page).offset((page - 1) * per_page)
    return list(db.scalars(stmt).all()), int(total)


def quick_search(db: Session, q: str, limit: int = 8) -> list[Book]:
    """Pencarian cepat untuk kotak pencarian di halaman rekomendasi (urut paling banyak dinilai)."""
    stmt = _filtered(select(Book), q, None).order_by(Book.ratings_count.desc()).limit(limit)
    return list(db.scalars(stmt).all())


def get_books(db: Session, ids: list[int]) -> dict[int, Book]:
    if not ids:
        return {}
    return {b.id: b for b in db.scalars(select(Book).where(Book.id.in_(ids))).all()}


def count_books(db: Session) -> int:
    return int(db.scalar(select(func.count(Book.id))) or 0)


def featured_books(db: Session, n: int = 6) -> list[Book]:
    """Buku populer untuk visual hero. Diutamakan yang punya sampul asli."""
    popular = list(db.scalars(select(Book).order_by(Book.ratings_count.desc()).limit(80)).all())
    with_cover = [b for b in popular if has_cover(b.image_url)]
    return (with_cover or popular)[:n]


def tag_counts(db: Session, ttl: int = 600) -> Counter:
    """Jumlah buku per tag (dihitung dari kolom books.tags, di-cache beberapa menit)."""
    now = time.time()
    if _tag_cache["counter"] is None or now - _tag_cache["at"] > ttl:
        counter: Counter = Counter()
        for (tags,) in db.execute(select(Book.tags)):
            counter.update(t.strip() for t in (tags or "").split(",") if t.strip())
        _tag_cache.update(at=now, counter=counter)
    return _tag_cache["counter"]


def tag_options(db: Session, limit: int = 60) -> list[str]:
    return [t for t, _ in tag_counts(db).most_common(limit)]


def catalog_stats(db: Session) -> dict:
    """Statistik tingkat buku untuk dashboard, semuanya dihitung dari tabel books."""
    top_rated = db.scalars(
        select(Book).where(Book.ratings_count >= MIN_RATINGS_FOR_TOP_RATED)
        .order_by(Book.average_rating.desc().nulls_last(), Book.ratings_count.desc()).limit(8)).all()
    popular = db.scalars(select(Book).order_by(Book.ratings_count.desc()).limit(8)).all()

    decades: Counter = Counter()
    older = 0
    for (year,) in db.execute(select(Book.publication_year).where(Book.publication_year.is_not(None))):
        if year < 1900:
            older += 1
        else:
            decades[year // 10 * 10] += 1
    trend = [{"label": "<1900", "count": older}] if older else []
    trend += [{"label": f"{d}s", "count": c} for d, c in sorted(decades.items())]

    return {
        "total_books": count_books(db),
        "top_rated": list(top_rated),
        "popular": list(popular),
        "tags": [{"tag": t, "books": c} for t, c in tag_counts(db).most_common(15)],
        "year_trend": trend,
        "min_ratings_for_top_rated": MIN_RATINGS_FOR_TOP_RATED,
    }
