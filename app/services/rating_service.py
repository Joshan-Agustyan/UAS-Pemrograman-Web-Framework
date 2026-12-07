"""CRUD rating pengguna aplikasi (tabel user_ratings, diikat ke session_id)."""
from __future__ import annotations

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models import Book, UserRating


class BookNotFoundError(LookupError):
    pass


def _find(db: Session, session_id: str, book_id: int) -> UserRating | None:
    return db.scalar(select(UserRating).where(
        UserRating.session_id == session_id, UserRating.book_id == book_id))


def set_rating(db: Session, session_id: str, book_id: int, rating: int) -> UserRating:
    """Create atau update (satu rating per buku per sesi, dijaga unique constraint)."""
    book = db.get(Book, book_id)
    if book is None:
        raise BookNotFoundError(f"Book {book_id} does not exist in the catalogue.")
    row = _find(db, session_id, book_id)
    if row is None:
        row = UserRating(session_id=session_id, book=book, rating=rating)
        db.add(row)
    else:
        row.rating = rating
    try:
        db.commit()
    except IntegrityError:            # dua request bersamaan membuat baris yang sama
        db.rollback()
        row = _find(db, session_id, book_id)
        if row is None:
            raise
        row.rating = rating
        db.commit()
    db.refresh(row)
    return row


def list_ratings(db: Session, session_id: str) -> list[UserRating]:
    stmt = (select(UserRating).where(UserRating.session_id == session_id)
            .order_by(UserRating.updated_at.desc(), UserRating.id.desc()))
    return list(db.scalars(stmt).unique().all())


def ratings_map(db: Session, session_id: str) -> dict[int, int]:
    rows = db.execute(select(UserRating.book_id, UserRating.rating)
                      .where(UserRating.session_id == session_id)).all()
    return {int(b): int(r) for b, r in rows}


def delete_rating(db: Session, session_id: str, book_id: int) -> bool:
    result = db.execute(delete(UserRating).where(
        UserRating.session_id == session_id, UserRating.book_id == book_id))
    db.commit()
    return result.rowcount > 0
