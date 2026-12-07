"""Smoke test lapisan web: halaman, CRUD rating, alur rekomendasi, riwayat, isolasi sesi.

Memakai database SQLite in-memory HANYA di dalam test ini supaya bisa berjalan tanpa server
PostgreSQL. Aplikasi sendiri tetap menggunakan PostgreSQL (lihat app/database.py).
Test ini otomatis di-skip bila FastAPI/SQLAlchemy/httpx belum terpasang.
"""
import contextlib
import os

os.environ["DATABASE_URL"] = ""            # jangan menyentuh database asli milik developer
os.environ.setdefault("SECRET_KEY", "test-secret-key")

import pytest

for _module in ("fastapi", "sqlalchemy", "httpx", "pydantic_settings", "itsdangerous"):
    pytest.importorskip(_module)

import json

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db, get_db_optional
from app.main import app
from app.ml.inference import Recommender
from app.ml.preprocessing import load_books_clean
from app.models import Book, RecommendationItem
from tests import helpers


@contextlib.contextmanager
def _clients():
    engine = create_engine("sqlite+pysqlite:///:memory:", connect_args={"check_same_thread": False},
                           poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_connection, _record):          # SQLite tidak menegakkan FK secara default
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    model_dir = helpers.trained_model_dir()
    books = load_books_clean(model_dir.parent / "processed")
    with factory() as db:
        for r in books.itertuples(index=False):
            db.add(Book(id=int(r.book_id), title=r.title, authors=r.authors,
                        publication_year=None if pd.isna(r.publication_year) else int(r.publication_year),
                        average_rating=float(r.average_rating), ratings_count=int(r.ratings_count),
                        image_url=r.image_url or None, tags=r.tags))
        db.commit()

    def override():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override
    app.dependency_overrides[get_db_optional] = override
    try:
        with TestClient(app) as client_a:           # menjalankan lifespan
            app.state.recommender = Recommender.load(model_dir)
            app.state.model_error = None
            app.state.dataset_stats = json.loads((model_dir / "dataset_stats.json").read_text(encoding="utf-8"))
            client_b = TestClient(app)              # pengguna lain (cookie berbeda)
            yield client_a, client_b, factory
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_all_pages_are_reachable():
    with _clients() as (client, _other, _factory):
        for path in ["/", "/discover", "/discover?q=Dragons&tag=fantasy&sort=popular", "/recommend",
                     "/ratings", "/history", "/dashboard", "/model", "/contact", "/health"]:
            response = client.get(path)
            assert response.status_code == 200, path
        assert "Find your next great read." in client.get("/").text
        assert client.get("/no-such-page").status_code == 404


def test_search_and_filters():
    with _clients() as (client, _other, _factory):
        assert "Book 1 of Dragons" in client.get("/discover?q=Dragons").text
        found = client.get("/api/books/search?q=Stars").json()["books"]
        assert found and all("Stars" in b["title"] for b in found)
        assert client.get("/api/books/search?q=a").json() == {"books": []}
        assert client.get("/discover?q=%25_").status_code == 200       # karakter LIKE tidak merusak query


def test_rating_crud_validation_and_unique():
    with _clients() as (client, _other, factory):
        assert client.put("/api/ratings/1", json={"rating": 5}).status_code == 200
        assert client.put("/api/ratings/1", json={"rating": 3}).json()["rating"] == 3     # update, bukan duplikat
        assert client.put("/api/ratings/1", json={"rating": 6}).status_code == 422
        assert client.put("/api/ratings/9999", json={"rating": 4}).status_code == 404
        ratings = client.get("/api/ratings").json()["ratings"]
        assert len(ratings) == 1 and ratings[0]["rating"] == 3
        assert client.delete("/api/ratings/1").status_code == 200
        assert client.delete("/api/ratings/1").status_code == 404


def test_cold_start_then_recommendation_history_and_delete():
    with _clients() as (client, other, factory):
        for book_id, rating in [(1, 5), (2, 5)]:
            client.put(f"/api/ratings/{book_id}", json={"rating": rating})
        blocked = client.post("/api/recommendations", json={"top_n": 5})
        assert blocked.status_code == 422 and blocked.json()["detail"]["code"] == "not_enough_ratings"

        for book_id, rating in [(3, 4), (40, 1)]:
            client.put(f"/api/ratings/{book_id}", json={"rating": rating})
        created = client.post("/api/recommendations", json={"top_n": 5})
        assert created.status_code == 200, created.text
        url = created.json()["redirect_url"]
        detail = client.get(url)
        assert detail.status_code == 200 and "Similarities the model found" in detail.text
        assert "View results" in client.get("/history").text

        # sesi lain tidak melihat rating maupun riwayat milik pengguna pertama
        assert other.get("/api/ratings").json()["ratings"] == []
        assert other.get(url).status_code == 404

        # DELETE: riwayat hilang dan detail itemnya ikut terhapus (cascade)
        assert client.post(f"{url}/delete", follow_redirects=False).status_code == 303
        assert client.get(url).status_code == 404
        with factory() as db:
            assert db.scalar(select(func.count(RecommendationItem.id))) == 0
