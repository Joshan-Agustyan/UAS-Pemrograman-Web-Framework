"""Contact Us: isi dibaca dari app/members.json agar mudah diedit."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from ..templating import render

router = APIRouter()
MEMBERS_FILE = Path(__file__).resolve().parent.parent / "members.json"


def load_members() -> dict:
    try:
        return json.loads(MEMBERS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"project": {}, "members": []}


@router.get("/contact", response_class=HTMLResponse)
def contact(request: Request):
    data = load_members()
    members = data.get("members", [])
    filled = any(m.get("name") for m in members)
    return render(request, "contact.html", {"project": data.get("project", {}),
                                            "members": members, "members_filled": filled})
