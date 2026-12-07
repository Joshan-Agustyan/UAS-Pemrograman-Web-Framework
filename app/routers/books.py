"""Discover Books: katalog, pencarian, filter tag, sorting + API pencarian cepat."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_session_id
from ..schemas import BookOut
from ..services import book_service, rating_service
from ..templating import render

router = APIRouter()


@router.get("/discover", response_class=HTMLResponse)
def discover(request: Request, q: str = Query("", max_length=100), tag: str = Query("", max_length=60),
             sort: str = Query("rating"), page: int = Query(1, ge=1, le=10_000),
             db: Session = Depends(get_db), sid: str = Depends(get_session_id)):
    if sort not in book_service.SORT_OPTIONS:
        sort = "rating"
    books, total = book_service.search_books(db, q, tag, sort, page)
    pages = max(1, -(-total // book_service.PER_PAGE))
    return render(request, "discover.html", {
        "books": books, "total": total, "q": q, "tag": tag, "sort": sort,
        "page": page, "pages": pages, "sort_options": book_service.SORT_OPTIONS,
        "tags": book_service.tag_options(db), "my_ratings": rating_service.ratings_map(db, sid),
    })


@router.get("/api/books/search")
def search_api(q: str = Query("", max_length=100), limit: int = Query(8, ge=1, le=20),
               db: Session = Depends(get_db)):
    if len(q.strip()) < 2:
        return {"books": []}
    books = book_service.quick_search(db, q, limit)
    return {"books": [BookOut.model_validate(b).model_dump() for b in books]}
