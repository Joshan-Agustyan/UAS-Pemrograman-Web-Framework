"""Dashboard Analytics: seluruh angka berasal dari dataset/PostgreSQL, tidak ada yang hardcoded."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..database import get_db_optional
from ..deps import get_session_id
from ..services import book_service, recommendation_service
from ..templating import render

router = APIRouter()


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request, db: Session | None = Depends(get_db_optional),
              sid: str = Depends(get_session_id)):
    stats = request.app.state.dataset_stats          # dari artifacts/dataset_stats.json
    catalog, latest = None, []
    if db is not None:
        try:
            catalog = book_service.catalog_stats(db)
            latest = recommendation_service.list_history(db, sid)[:1]
        except SQLAlchemyError:      # tabel belum dibuat / katalog belum diimpor
            db.rollback()

    chart_data = {
        "ratings": (stats or {}).get("rating_distribution", {}),
        "tags": (catalog or {}).get("tags", []),
        "years": (catalog or {}).get("year_trend", []),
    }
    return render(request, "dashboard.html", {
        "stats": stats, "catalog": catalog, "chart_data": chart_data,
        "latest": latest[0] if latest else None,
    })
