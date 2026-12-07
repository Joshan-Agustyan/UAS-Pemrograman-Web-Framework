"""Model ORM (SQLAlchemy 2.x) untuk 4 tabel utama BookWise."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (JSON, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer,
                        SmallInteger, String, Text, UniqueConstraint, func)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base

# JSONB di PostgreSQL; JSON biasa di dialek lain (hanya relevan untuk test terisolasi).
JSONType = JSON().with_variant(JSONB(), "postgresql")


class Book(Base):
    """Katalog buku (diimpor dari books_clean.csv). id = book_id Goodbooks-10k."""
    __tablename__ = "books"
    __table_args__ = (
        Index("ix_books_average_rating", "average_rating"),
        Index("ix_books_ratings_count", "ratings_count"),
        Index("ix_books_publication_year", "publication_year"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    title: Mapped[str] = mapped_column(String(500), index=True)
    authors: Mapped[str] = mapped_column(Text, default="")
    publication_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    average_rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    ratings_count: Mapped[int] = mapped_column(Integer, default=0)
    image_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags: Mapped[str] = mapped_column(Text, default="")   # "fantasy, young-adult, ..."


class UserRating(Base):
    """Rating yang diberikan pengguna aplikasi (diidentifikasi oleh session_id)."""
    __tablename__ = "user_ratings"
    __table_args__ = (
        UniqueConstraint("session_id", "book_id", name="uq_user_ratings_session_book"),
        CheckConstraint("rating BETWEEN 1 AND 5", name="ck_user_ratings_rating_range"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    book_id: Mapped[int] = mapped_column(ForeignKey("books.id", ondelete="CASCADE"), index=True)
    rating: Mapped[int] = mapped_column(SmallInteger)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    book: Mapped["Book"] = relationship(lazy="joined")


class RecommendationHistory(Base):
    """Satu permintaan rekomendasi: input preferensi + parameter model."""
    __tablename__ = "recommendation_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    input_preferences: Mapped[list] = mapped_column(JSONType)   # [{book_id, title, authors, rating}]
    algorithm: Mapped[str] = mapped_column(String(60))
    hybrid_weight: Mapped[float] = mapped_column(Float)         # bobot Collaborative Filtering
    top_n: Mapped[int] = mapped_column(Integer, default=10)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    items: Mapped[list["RecommendationItem"]] = relationship(
        back_populates="history", cascade="all, delete-orphan", passive_deletes=True,
        order_by="RecommendationItem.rank")


class RecommendationItem(Base):
    """Detail hasil rekomendasi per buku. Ikut terhapus saat history dihapus (ON DELETE CASCADE)."""
    __tablename__ = "recommendation_items"
    __table_args__ = (
        UniqueConstraint("history_id", "rank", name="uq_recommendation_items_history_rank"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    history_id: Mapped[int] = mapped_column(
        ForeignKey("recommendation_history.id", ondelete="CASCADE"), index=True)
    book_id: Mapped[int] = mapped_column(ForeignKey("books.id", ondelete="CASCADE"), index=True)
    rank: Mapped[int] = mapped_column(Integer)
    collaborative_score: Mapped[float] = mapped_column(Float)
    content_score: Mapped[float] = mapped_column(Float)
    hybrid_score: Mapped[float] = mapped_column(Float)
    reasons: Mapped[list] = mapped_column(JSONType, default=list)

    history: Mapped["RecommendationHistory"] = relationship(back_populates="items")
    book: Mapped["Book"] = relationship(lazy="joined")
