"""Membuat laporan UAS (HTML siap-cetak -> PDF) dari hasil training yang SEBENARNYA.

    python -m scripts.build_report [--video-url LINK]

Skrip ini menolak berjalan bila artefak hasil training belum ada, supaya laporan tidak
pernah berisi angka karangan. Bagian yang harus Anda isi sendiri (screenshot, video,
analisis) ditandai kotak "ISI SENDIRI".
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", ".pytest_cache", "node_modules", ".idea", ".vscode"}
PREP_ROWS = [
    ("Baris rating mentah", "ratings_raw_rows"), ("Rating duplikat dihapus", "ratings_duplicates_removed"),
    ("Nilai rating tidak valid dihapus", "ratings_invalid_value_removed"),
    ("Rating untuk buku tak dikenal dihapus", "ratings_unknown_book_removed"),
    ("Rating bersih", "ratings_clean_rows"), ("Buku bersih", "books_clean_rows"),
    ("Tag generik berbeda yang dibuang", "generic_tags_distinct_removed"),
    ("Buku tanpa tag setelah filter", "books_without_tags"),
]


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def project_tree(root: Path, max_depth: int = 3) -> str:
    """Pohon direktori teks; file dataset besar tidak dirinci."""
    lines = [root.name + "/"]

    def walk(folder: Path, prefix: str, depth: int) -> None:
        entries = sorted((e for e in folder.iterdir() if e.name not in SKIP_DIRS and not e.name.endswith(".pyc")),
                         key=lambda e: (e.is_file(), e.name.lower()))
        for i, entry in enumerate(entries):
            last = i == len(entries) - 1
            lines.append(f"{prefix}{'└── ' if last else '├── '}{entry.name}{'/' if entry.is_dir() else ''}")
            if entry.is_dir() and depth < max_depth and entry.name not in {"raw", "processed"}:
                walk(entry, prefix + ("    " if last else "│   "), depth + 1)

    walk(root, "", 1)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bangun laporan UAS dari hasil training")
    parser.add_argument("--model-dir", default=os.getenv("MODEL_DIR", "artifacts"))
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--out", default="docs/laporan_uas.html")
    parser.add_argument("--video-url", default="")
    args = parser.parse_args()

    model_dir = Path(args.model_dir) if Path(args.model_dir).is_absolute() else ROOT / args.model_dir
    processed = Path(args.processed_dir) if Path(args.processed_dir).is_absolute() else ROOT / args.processed_dir
    evaluation = _load(model_dir / "evaluation.json")
    meta = _load(model_dir / "training_metadata.json")
    if not evaluation or not meta:
        raise SystemExit("\nERROR: hasil training belum ada (artifacts/evaluation.json dan training_metadata.json).\n"
                         "Jalankan dulu: python -m scripts.prepare_data lalu python -m app.ml.train\n"
                         "Laporan tidak dibuat agar tidak berisi angka karangan.\n")

    from app.services.model_service import evaluation_k, evaluation_rows  # tanpa dependensi DB
    members_file = _load(ROOT / "app" / "members.json") or {}
    members = [m for m in members_file.get("members", []) if m.get("name")]

    env = Environment(loader=FileSystemLoader(ROOT / "docs"), autoescape=select_autoescape(["html", "j2"]))
    html = env.get_template("report_template.html.j2").render(
        project=members_file.get("project", {}), members=members,
        roles=[m for m in members if m.get("role")] if members and all(m.get("role") for m in members) else [],
        generated_at=datetime.now().strftime("%d %B %Y, %H:%M"),
        stats=_load(model_dir / "dataset_stats.json") or _load(processed / "dataset_stats.json"),
        prep=_load(processed / "preprocessing_report.json"), prep_rows=PREP_ROWS,
        meta=meta, ev=evaluation, rows=evaluation_rows(evaluation), k=evaluation_k(evaluation),
        tree=project_tree(ROOT), video_url=args.video_url, min_ratings=3,
    )
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.write_text(html, encoding="utf-8")
    print(f"Laporan dibuat: {out}\nBuka di Chrome/Edge, isi kotak 'ISI SENDIRI', lalu Ctrl+P > Save as PDF.")


if __name__ == "__main__":
    main()
