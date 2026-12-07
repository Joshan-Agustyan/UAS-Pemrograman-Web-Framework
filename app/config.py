"""Konfigurasi aplikasi. Semua nilai sensitif dibaca dari environment variable / file .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore",
        protected_namespaces=(),   # supaya field `model_dir` tidak memicu peringatan pydantic
    )

    app_name: str = "BookWise"
    database_url: str = ""
    secret_key: str = "change-this-secret"
    debug: bool = False
    model_dir: Path = Path("artifacts")
    dataset_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")

    # Kosongkan agar memakai bobot hasil tuning di artefak model; isi 0..1 untuk menimpa.
    hybrid_cf_weight: float | None = None
    min_ratings_required: int = 3
    default_top_n: int = 10
    session_max_age_days: int = 365

    @staticmethod
    def _absolute(path: Path) -> Path:
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def model_path(self) -> Path:
        return self._absolute(self.model_dir)

    @property
    def dataset_path(self) -> Path:
        return self._absolute(self.dataset_dir)

    @property
    def processed_path(self) -> Path:
        return self._absolute(self.processed_dir)


@lru_cache
def get_settings() -> Settings:
    return Settings()
