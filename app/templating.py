"""Jinja2 environment bersama + helper render() yang menambahkan konteks umum."""
from __future__ import annotations

from pathlib import Path

from fastapi import Request
from fastapi.templating import Jinja2Templates

from .template_filters import FILTERS

APP_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"

NAV_ITEMS = [
    ("/discover", "Discover", "compass"),
    ("/recommend", "Recommendations", "sparkles"),
    ("/ratings", "My Ratings", "star"),
    ("/history", "History", "history"),
    ("/dashboard", "Dashboard", "chart"),
    ("/model", "Model", "info"),
    ("/contact", "Contact", "mail"),
]


templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.filters.update(FILTERS)


def render(request: Request, name: str, context: dict | None = None, status_code: int = 200):
    state = request.app.state
    ctx = {
        "app_name": "BookWise",
        "nav_items": NAV_ITEMS,
        "path": request.url.path,
        "db_error": getattr(state, "db_error", None),
        "model_error": getattr(state, "model_error", None),
    }
    ctx.update(context or {})
    return templates.TemplateResponse(request, name, ctx, status_code=status_code)
