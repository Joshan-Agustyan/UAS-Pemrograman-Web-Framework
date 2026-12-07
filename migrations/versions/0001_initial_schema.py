"""initial schema: books, user_ratings, recommendation_history, recommendation_items

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-06
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "books",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("title", sa.String(length=500), nullable=False),
        sa.Column("authors", sa.Text(), nullable=False),
        sa.Column("publication_year", sa.Integer(), nullable=True),
        sa.Column("average_rating", sa.Float(), nullable=True),
        sa.Column("ratings_count", sa.Integer(), nullable=False),
        sa.Column("image_url", sa.Text(), nullable=True),
        sa.Column("tags", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_books_title", "books", ["title"])
    op.create_index("ix_books_average_rating", "books", ["average_rating"])
    op.create_index("ix_books_ratings_count", "books", ["ratings_count"])
    op.create_index("ix_books_publication_year", "books", ["publication_year"])

    op.create_table(
        "user_ratings",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("book_id", sa.Integer(), nullable=False),
        sa.Column("rating", sa.SmallInteger(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("rating BETWEEN 1 AND 5", name="ck_user_ratings_rating_range"),
        sa.ForeignKeyConstraint(["book_id"], ["books.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("session_id", "book_id", name="uq_user_ratings_session_book"),
    )
    op.create_index("ix_user_ratings_session_id", "user_ratings", ["session_id"])
    op.create_index("ix_user_ratings_book_id", "user_ratings", ["book_id"])

    op.create_table(
        "recommendation_history",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("input_preferences", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("algorithm", sa.String(length=60), nullable=False),
        sa.Column("hybrid_weight", sa.Float(), nullable=False),
        sa.Column("top_n", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_recommendation_history_session_id", "recommendation_history", ["session_id"])

    op.create_table(
        "recommendation_items",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("history_id", sa.Integer(), nullable=False),
        sa.Column("book_id", sa.Integer(), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("collaborative_score", sa.Float(), nullable=False),
        sa.Column("content_score", sa.Float(), nullable=False),
        sa.Column("hybrid_score", sa.Float(), nullable=False),
        sa.Column("reasons", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.ForeignKeyConstraint(["book_id"], ["books.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["history_id"], ["recommendation_history.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("history_id", "rank", name="uq_recommendation_items_history_rank"),
    )
    op.create_index("ix_recommendation_items_history_id", "recommendation_items", ["history_id"])
    op.create_index("ix_recommendation_items_book_id", "recommendation_items", ["book_id"])


def downgrade() -> None:
    op.drop_table("recommendation_items")
    op.drop_table("recommendation_history")
    op.drop_table("user_ratings")
    op.drop_table("books")
