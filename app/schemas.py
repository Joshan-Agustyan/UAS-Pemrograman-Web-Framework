"""Skema Pydantic untuk validasi input dan bentuk respons API."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RatingIn(BaseModel):
    rating: int = Field(ge=1, le=5, description="Rating 1 sampai 5")


class RecommendRequest(BaseModel):
    top_n: int = Field(default=10, ge=1, le=30)


class BookOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    authors: str
    publication_year: int | None = None
    average_rating: float | None = None
    ratings_count: int = 0
    image_url: str | None = None
    tags: str = ""


class RatingOut(BaseModel):
    book: BookOut
    rating: int
