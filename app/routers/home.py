"""Halaman Home, Model Information, dan health check."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..config import get_settings
from ..database import get_db_optional
from ..services import book_service, model_service
from ..templating import render

router = APIRouter()


def _model_context(request: Request) -> dict:
    recommender = request.app.state.recommender
    evaluation = recommender.evaluation if recommender else None
    metadata = recommender.metadata if recommender else None
    settings = get_settings()
    return {
        "evaluation": evaluation,
        "eval_rows": model_service.evaluation_rows(evaluation),
        "eval_k": model_service.evaluation_k(evaluation),
        "metadata": metadata,
        "dataset_stats": request.app.state.dataset_stats,
        "preprocessing": model_service.load_json(settings.processed_path / "preprocessing_report.json"),
    }


@router.get("/", response_class=HTMLResponse)
def home(request: Request, db: Session | None = Depends(get_db_optional)):
    featured = []
    if db is not None:
        try:
            featured = book_service.featured_books(db, 6)
        except SQLAlchemyError:      # Home tetap tampil walau tabel/katalog belum siap
            db.rollback()
    return render(request, "home.html", {"featured": featured, **_model_context(request)})


@router.get("/model", response_class=HTMLResponse)
def model_info(request: Request):
    return render(request, "model_info.html", _model_context(request))


@router.get("/health")
def health(request: Request):
    return JSONResponse({
        "status": "ok",
        "database_connected": request.app.state.db_error is None,
        "model_loaded": request.app.state.recommender is not None,
    })
