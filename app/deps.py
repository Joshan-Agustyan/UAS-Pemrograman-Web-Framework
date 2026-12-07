"""Dependency FastAPI: session pengguna dan akses ke model."""
from __future__ import annotations

import secrets

from fastapi import HTTPException, Request

from .ml.inference import Recommender


def get_session_id(request: Request) -> str:
    """ID sesi acak (256-bit) yang disimpan di cookie bertanda tangan (HttpOnly, SameSite=Lax).

    Rating dan riwayat rekomendasi diikat ke ID ini sehingga tidak tercampur antar-pengguna.
    Tidak ada login; ID baru dibuat otomatis pada kunjungan pertama.
    """
    sid = request.session.get("sid")
    if not isinstance(sid, str) or len(sid) < 20:
        sid = secrets.token_urlsafe(32)
        request.session["sid"] = sid
    return sid


def get_recommender(request: Request) -> Recommender:
    recommender = request.app.state.recommender
    if recommender is None:
        raise HTTPException(status_code=503, detail={
            "code": "model_unavailable",
            "message": request.app.state.model_error or "The recommendation model is not loaded.",
        })
    return recommender
