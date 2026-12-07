"""Personalized Recommendations: halaman pemilihan buku + API untuk menjalankan model."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from ..config import get_settings
from ..database import get_db
from ..deps import get_recommender, get_session_id
from ..ml.inference import NotEnoughRatingsError, Recommender
from ..schemas import RecommendRequest
from ..services import recommendation_service
from ..templating import render

router = APIRouter()


@router.get("/recommend", response_class=HTMLResponse)
def recommend_page(request: Request):
    settings = get_settings()
    return render(request, "recommend.html", {
        "min_ratings": settings.min_ratings_required, "default_top_n": settings.default_top_n})


@router.post("/api/recommendations")
def create_recommendation(payload: RecommendRequest, db: Session = Depends(get_db),
                          sid: str = Depends(get_session_id),
                          recommender: Recommender = Depends(get_recommender)):
    """Menjalankan Hybrid Recommendation dari rating milik sesi ini dan menyimpannya."""
    try:
        history = recommendation_service.create_recommendation(db, recommender, sid, payload.top_n)
    except NotEnoughRatingsError as exc:
        # cold start: tidak ada rekomendasi personal tanpa data preferensi
        raise HTTPException(status_code=422, detail={"code": "not_enough_ratings", "message": str(exc)})
    except recommendation_service.CatalogEmptyError as exc:
        raise HTTPException(status_code=503, detail={"code": "catalog_empty", "message": str(exc)})
    return {"history_id": history.id, "redirect_url": f"/history/{history.id}"}
