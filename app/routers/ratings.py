"""My Ratings: halaman + API CRUD rating (disimpan di PostgreSQL per sesi)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_session_id
from ..schemas import BookOut, RatingIn, RatingOut
from ..services import rating_service
from ..templating import render

router = APIRouter()


@router.get("/ratings", response_class=HTMLResponse)
def ratings_page(request: Request):
    return render(request, "ratings.html")


@router.get("/api/ratings")
def list_ratings(db: Session = Depends(get_db), sid: str = Depends(get_session_id)):
    rows = rating_service.list_ratings(db, sid)
    return {"ratings": [RatingOut(book=BookOut.model_validate(r.book), rating=r.rating).model_dump()
                        for r in rows]}


@router.put("/api/ratings/{book_id}")
def put_rating(book_id: int, payload: RatingIn, db: Session = Depends(get_db),
               sid: str = Depends(get_session_id)):
    try:
        row = rating_service.set_rating(db, sid, book_id, payload.rating)
    except rating_service.BookNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return RatingOut(book=BookOut.model_validate(row.book), rating=row.rating).model_dump()


@router.delete("/api/ratings/{book_id}")
def remove_rating(book_id: int, db: Session = Depends(get_db), sid: str = Depends(get_session_id)):
    if not rating_service.delete_rating(db, sid, book_id):
        raise HTTPException(status_code=404, detail="You have not rated this book.")
    return {"deleted": book_id}
