"""Filter Jinja2 murni-Python (tanpa dependensi web/DB) agar mudah diuji."""
from __future__ import annotations

from datetime import datetime


def has_cover(url: str | None) -> bool:
    """True bila URL sampul asli ada (Goodbooks memakai gambar 'nophoto' sebagai pengganti)."""
    return bool(url) and "nophoto" not in url


def fmt_int(value) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "-"


def fmt_dt(value) -> str:
    return value.strftime("%d %b %Y, %H:%M") if isinstance(value, datetime) else "-"


def fmt_float(value, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def first_author(authors: str | None) -> str:
    return (authors or "").split(",")[0].strip()


def tag_list(tags: str | None, limit: int = 3) -> list[str]:
    return [t.strip() for t in (tags or "").split(",") if t.strip()][:limit]


FILTERS = {
    "has_cover": has_cover, "fmt_int": fmt_int, "fmt_dt": fmt_dt, "fmt_float": fmt_float,
    "first_author": first_author, "tag_list": tag_list,
}
