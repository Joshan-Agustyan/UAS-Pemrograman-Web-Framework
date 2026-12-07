"""Business logic rekomendasi: jalankan model, simpan ke PostgreSQL, kelola riwayat."""
from __future__ import annotations

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from ..config import get_settings
from ..ml.inference import NotEnoughRatingsError, Recommender
from ..models import RecommendationHistory, RecommendationItem
from . import book_service, rating_service

ALGORITHM_NAME = "hybrid_svd_tfidf"


class CatalogEmptyError(RuntimeError):
    """Tabel books kosong: katalog belum diimpor."""


def create_recommendation(db: Session, recommender: Recommender, session_id: str,
                          top_n: int) -> RecommendationHistory:
    """CREATE: ambil rating pengguna dari DB, jalankan model, simpan input + hasil."""
    settings = get_settings()
    ratings = rating_service.ratings_map(db, session_id)
    if len(ratings) < settings.min_ratings_required:
        raise NotEnoughRatingsError(
            f"Rate at least {settings.min_ratings_required} books first (you have {len(ratings)}).")
    if book_service.count_books(db) == 0:
        raise CatalogEmptyError("The book catalogue is empty. Run: python -m scripts.import_books")

    result = recommender.recommend(
        ratings, top_n=top_n, cf_weight=settings.hybrid_cf_weight,
        min_ratings=settings.min_ratings_required)

    books = book_service.get_books(db, list(ratings) + [i.book_id for i in result.items])
    preferences = [
        {"book_id": bid, "title": books[bid].title, "authors": books[bid].authors, "rating": r}
        for bid, r in ratings.items() if bid in books
    ]
    history = RecommendationHistory(
        session_id=session_id, input_preferences=preferences, algorithm=ALGORITHM_NAME,
        hybrid_weight=result.effective_cf_weight, top_n=top_n)
    for item in result.items:
        if item.book_id not in books:      # buku ada di model tetapi belum ada di katalog DB
            continue
        history.items.append(RecommendationItem(
            book_id=item.book_id, rank=len(history.items) + 1,
            collaborative_score=item.collaborative_score, content_score=item.content_score,
            hybrid_score=item.hybrid_score, reasons=item.reasons))
    db.add(history)
    db.commit()
    db.refresh(history)
    return history


def list_history(db: Session, session_id: str) -> list[RecommendationHistory]:
    """READ: semua riwayat milik sesi ini (terbaru dulu)."""
    stmt = (select(RecommendationHistory).where(RecommendationHistory.session_id == session_id)
            .options(selectinload(RecommendationHistory.items))
            .order_by(RecommendationHistory.created_at.desc(), RecommendationHistory.id.desc()))
    return list(db.scalars(stmt).unique().all())


def get_history(db: Session, session_id: str, history_id: int) -> RecommendationHistory | None:
    stmt = (select(RecommendationHistory)
            .where(RecommendationHistory.id == history_id,
                   RecommendationHistory.session_id == session_id)
            .options(selectinload(RecommendationHistory.items)))
    return db.scalars(stmt).unique().first()


def delete_history(db: Session, session_id: str, history_id: int) -> bool:
    """DELETE: hapus satu riwayat. recommendation_items ikut terhapus lewat ON DELETE CASCADE."""
    row = get_history(db, session_id, history_id)
    if row is None:
        return False
    db.delete(row)
    db.commit()
    return True


def delete_all_history(db: Session, session_id: str) -> int:
    ids = [h.id for h in list_history(db, session_id)]
    for hid in ids:
        delete_history(db, session_id, hid)
    return len(ids)
