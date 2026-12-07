"""Recommendation History: Read + Delete (Create terjadi saat rekomendasi dibuat)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_session_id
from ..services import recommendation_service
from ..templating import render

router = APIRouter()


@router.get("/history", response_class=HTMLResponse)
def history_list(request: Request, db: Session = Depends(get_db), sid: str = Depends(get_session_id)):
    return render(request, "history.html", {"histories": recommendation_service.list_history(db, sid)})


@router.get("/history/{history_id}", response_class=HTMLResponse)
def history_detail(history_id: int, request: Request, db: Session = Depends(get_db),
                   sid: str = Depends(get_session_id)):
    history = recommendation_service.get_history(db, sid, history_id)
    if history is None:
        raise HTTPException(status_code=404, detail="That recommendation does not exist or was deleted.")
    return render(request, "history_detail.html", {"history": history})


@router.post("/history/delete-all")
def history_delete_all(db: Session = Depends(get_db), sid: str = Depends(get_session_id)):
    recommendation_service.delete_all_history(db, sid)
    return RedirectResponse("/history", status_code=303)


@router.post("/history/{history_id}/delete")
def history_delete(history_id: int, db: Session = Depends(get_db), sid: str = Depends(get_session_id)):
    if not recommendation_service.delete_history(db, sid, history_id):
        raise HTTPException(status_code=404, detail="That recommendation does not exist or was deleted.")
    return RedirectResponse("/history", status_code=303)
