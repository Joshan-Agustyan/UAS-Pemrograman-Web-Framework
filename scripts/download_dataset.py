"""(Opsional) Mengunduh Goodbooks-10k dari GitHub resmi ke data/raw/.

    python -m scripts.download_dataset

Jika gagal (jaringan / URL berubah), unduh manual dari
https://github.com/zygmuntz/goodbooks-10k lalu taruh books.csv, ratings.csv,
book_tags.csv, dan tags.csv di data/raw/.
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/zygmuntz/goodbooks-10k/releases/download/v1.0/goodbooks-10k.zip"
WANTED = {"books.csv", "ratings.csv", "book_tags.csv", "tags.csv"}


def main() -> None:
    target = Path("data/raw")
    target.mkdir(parents=True, exist_ok=True)
    print(f"Mengunduh {URL} ...")
    try:
        with urllib.request.urlopen(URL, timeout=120) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            found = 0
            for name in archive.namelist():
                base = Path(name).name
                if base in WANTED:
                    (target / base).write_bytes(archive.read(name))
                    found += 1
                    print(f"  disimpan: {target / base}")
        if found < len(WANTED):
            raise RuntimeError(f"hanya {found} dari {len(WANTED)} file ditemukan di arsip")
    except Exception as exc:
        sys.exit(f"\nUnduhan otomatis gagal ({exc}).\nUnduh manual dari "
                 "https://github.com/zygmuntz/goodbooks-10k dan taruh 4 file CSV di data/raw/.\n")
    print("Selesai.")


if __name__ == "__main__":
    main()
