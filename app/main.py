"""Entry point FastAPI. Menjalankan: uvicorn app.main:app --reload

Saat start: koneksi database dicek dan artefak model dimuat SATU KALI.
Training TIDAK pernah dijalankan di sini.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import OperationalError, ProgrammingError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.sessions import SessionMiddleware

from . import database
from .config import get_settings
from .ml.inference import ModelNotAvailableError, Recommender
from .routers import books, contact, dashboard, history, home, ratings, recommendations
from .services.model_service import load_json
from .templating import STATIC_DIR, render

logger = logging.getLogger("bookwise")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.secret_key == "change-this-secret" and not settings.debug:
        logger.warning("SECRET_KEY masih nilai bawaan. Ganti di file .env sebelum dipakai serius.")

    # 1) Database
    app.state.db_error = None
    try:
        database.init_engine(settings.database_url)
        database.check_connection()
    except Exception as exc:          # aplikasi tetap hidup supaya pesan error bisa ditampilkan
        app.state.db_error = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
        logger.warning("Database belum terhubung: %s", app.state.db_error)

    # 2) Model ML (dimuat sekali, dipakai ulang oleh semua request)
    app.state.recommender = None
    app.state.model_error = None
    try:
        app.state.recommender = Recommender.load(settings.model_path)
        logger.info("Model dimuat: %d buku", app.state.recommender.n_books)
    except ModelNotAvailableError as exc:
        app.state.model_error = str(exc)
        logger.warning("Model belum tersedia: %s", exc)

    # 3) Statistik dataset hasil preprocessing (untuk dashboard)
    app.state.dataset_stats = load_json(settings.model_path / "dataset_stats.json") \
        or load_json(settings.processed_path / "dataset_stats.json")

    yield
    database.dispose_engine()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="BookWise", description="Hybrid Book Recommendation System",
                  debug=settings.debug, lifespan=lifespan)

    app.add_middleware(
        SessionMiddleware, secret_key=settings.secret_key, session_cookie="bookwise_session",
        max_age=settings.session_max_age_days * 86400, same_site="lax", https_only=False)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    for module in (home, books, recommendations, ratings, history, dashboard, contact):
        app.include_router(module.router)

    register_error_handlers(app)
    return app


def register_error_handlers(app: FastAPI) -> None:
    def wants_json(request: Request) -> bool:
        return request.url.path.startswith("/api/")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        if wants_json(request):
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
        message = exc.detail if isinstance(exc.detail, str) else (exc.detail or {}).get("message", "")
        title = "Page not found" if exc.status_code == 404 else "Something went wrong"
        return render(request, "error.html", {"title": title, "message": message,
                                              "status": exc.status_code}, exc.status_code)

    @app.exception_handler(database.DatabaseNotConfiguredError)
    @app.exception_handler(OperationalError)
    @app.exception_handler(ProgrammingError)
    async def database_error(request: Request, exc: Exception):
        message = ("The database is not reachable. Check DATABASE_URL in .env, make sure PostgreSQL "
                   "is running, then create the tables and import the catalogue: alembic upgrade head, "
                   "python -m scripts.import_books")
        if wants_json(request):
            return JSONResponse({"detail": {"code": "database_unavailable", "message": message}},
                                status_code=503)
        return render(request, "error.html", {"title": "Database unavailable", "message": message,
                                              "status": 503}, 503)


app = create_app()
