**NAMA ANGGOTA 1: Joshan Agustyan Hiu/32240173
NAMA ANGGOTA 2: Samuel Karyoko/32240200**

# BookWise - Hybrid Book Recommendation System

Website rekomendasi buku personal untuk UAS **TIH07 - Pemrograman Web Framework (Python)**.
Pengguna memilih dan memberi rating pada buku yang ia kenal, lalu model **Hybrid**
(Collaborative Filtering SVD + Content-Based TF-IDF) menghasilkan Top-N rekomendasi beserta skor dan alasannya.

## 1. Tujuan aplikasi

- Memberi rekomendasi buku berdasarkan preferensi (rating) pengguna, bukan sekadar popularitas.
- Membandingkan performa Collaborative Filtering, Content-Based, dan Hybrid dengan metrik yang tepat
  (RMSE, MAE, Precision@K, Recall@K, NDCG@K).
- Semua halaman terhubung ke model AI dan database PostgreSQL (Create, Read, Delete riwayat rekomendasi).

## 2. Teknologi

Python 3.11, FastAPI, Uvicorn, Jinja2, SQLAlchemy 2.x, Alembic, Pydantic, PostgreSQL (psycopg),
Pandas, NumPy, SciPy, scikit-learn, Joblib, Chart.js, HTML/CSS/JavaScript (custom, tanpa Bootstrap).

## 3. Sumber dataset

**Goodbooks-10k** (publik): https://github.com/zygmuntz/goodbooks-10k
File yang dipakai: `books.csv`, `ratings.csv`, `book_tags.csv`, `tags.csv`. Tidak ada scraping dan tidak ada API berbayar.
Dataset **tidak** disertakan di repo; Anda harus mengunduhnya (langkah 9). Tidak ada data tiruan.

## 4. Struktur project

```
bookwise/
├── app/
│   ├── main.py            # FastAPI + lifespan (cek DB, muat model sekali)
│   ├── config.py          # konfigurasi dari .env
│   ├── database.py        # engine/session PostgreSQL
│   ├── models.py          # tabel ORM
│   ├── schemas.py         # validasi Pydantic
│   ├── deps.py            # session ID aman, akses model
│   ├── templating.py, template_filters.py, members.json
│   ├── routers/           # home, books, recommendations, ratings, history, dashboard, contact
│   ├── services/          # book_service, rating_service, recommendation_service, model_service
│   ├── ml/                # preprocessing, eda, collaborative, content_based, hybrid,
│   │                      # evaluation, train, inference, config
│   ├── templates/         # Jinja2
│   └── static/            # css, js
├── artifacts/             # hasil training (bookwise_model.joblib, evaluation.json, ...)
├── data/raw/              # CSV Goodbooks-10k (unduh sendiri)
├── data/processed/        # hasil preprocessing
├── scripts/               # prepare_data, import_books, download_dataset, build_report
├── migrations/            # Alembic
├── tests/                 # pytest
├── docs/                  # template laporan UAS
└── .env.example, requirements.txt, alembic.ini
```

## 5. Persiapan environment (Windows PowerShell)

Pastikan Python 3.11 dan PostgreSQL sudah terpasang.

```powershell
cd bookwise
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# Jika muncul error "running scripts is disabled":
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 6. Instalasi dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 7. Konfigurasi PostgreSQL

1. Buat database (lewat pgAdmin, atau psql):
   ```powershell
   psql -U postgres -c "CREATE DATABASE bookwise;"
   ```
   (Jika `psql` tidak dikenali, gunakan path lengkap, mis. `& "C:\Program Files\PostgreSQL\16\bin\psql.exe" -U postgres -c "CREATE DATABASE bookwise;"`)
2. Salin file konfigurasi lalu isi password PostgreSQL Anda:
   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```
   Ubah baris `DATABASE_URL=postgresql+psycopg://postgres:PASSWORD_ANDA@localhost:5432/bookwise` dan ganti `SECRET_KEY`.
   File `.env` tidak boleh di-commit.
3. Buat tabel dengan Alembic:
   ```powershell
   alembic upgrade head
   ```

## 8. Alur singkat (urutan perintah)

```powershell
python -m scripts.download_dataset     # atau unduh manual ke data/raw/ (lihat bagian 9)
python -m scripts.prepare_data         # preprocessing + EDA
python -m scripts.import_books         # isi tabel books di PostgreSQL
python -m app.ml.train                 # training + evaluasi + simpan model
uvicorn app.main:app --reload          # jalankan website di http://127.0.0.1:8000
```

## 9. Dataset dan import katalog buku

Jika `scripts.download_dataset` gagal, unduh manual dari https://github.com/zygmuntz/goodbooks-10k
dan letakkan 4 file CSV di `data/raw/`. Setelah `prepare_data`, katalog bersih ada di
`data/processed/books_clean.csv`; `scripts.import_books` memasukkannya ke tabel `books` (aman diulang).
Hanya katalog buku yang masuk PostgreSQL; `ratings.csv` dibaca langsung dari file saat training.

## 10. Proses preprocessing

`python -m scripts.prepare_data` menjalankan: cek file dan kolom, cek missing value, hapus duplikasi,
validasi ID dan rating (1-5), bersihkan metadata, olah tag (digabung lewat `goodreads_book_id`, tag generik seperti
`to-read`/`favorites` dibuang), buat mapping ID dan matriks interaksi, siapkan teks TF-IDF.
Hasil: `data/processed/books_clean.csv`, `ratings_clean.npz`, `preprocessing_report.json` (jumlah baris yang dibuang),
`dataset_stats.json` (dipakai Dashboard).

## 11. Proses training

```powershell
python -m app.ml.train                 # lengkap: evaluasi + tuning (disarankan)
python -m app.ml.train --skip-eval     # cepat, tanpa evaluasi (hanya untuk mencoba website)
python -m app.ml.train --eval-users 1000 --n-components 50 --seed 42
```

Training **tidak** pernah jalan otomatis saat website dinyalakan; website hanya memuat `artifacts/bookwise_model.joblib` sekali
saat start. Alur: TF-IDF dibangun dari metadata buku, rating dibagi per pengguna menjadi train/validation/test,
SVD dilatih pada data train, `ridge_lambda` dan bobot hybrid dicari di validation set, skor akhir dihitung di test,
lalu model final dilatih ulang pada seluruh rating dan disimpan.

Parameter dapat diubah di `app/ml/config.py` atau lewat opsi CLI. Bobot hybrid yang dipakai website adalah hasil tuning;
timpa dengan `HYBRID_CF_WEIGHT` di `.env` bila perlu.

## 12. Evaluasi model

Hasil tersimpan di `artifacts/evaluation.json` dan tampil di halaman **Home** dan **Model**. Semua angka berasal dari
proses training Anda; tidak ada angka bawaan. Metrik: RMSE, MAE, Precision@K, Recall@K, NDCG@K untuk Collaborative,
Content-Based, Hybrid, plus baseline popularitas sebagai pembanding. Ranking dievaluasi dengan *held-out positive ratings*
dan *sampled negative candidates*; keterbatasannya (buku tanpa rating belum tentu tidak disukai) dicantumkan di hasil.

## 13. Menjalankan FastAPI

```powershell
uvicorn app.main:app --reload
```
Buka http://127.0.0.1:8000. Jika database atau model belum siap, halaman menampilkan pesan yang menjelaskan langkah perbaikannya.
Cek status cepat di http://127.0.0.1:8000/health.

## 14. Cara menggunakan website

| Halaman | Fungsi |
|---|---|
| Home | tujuan, cara kerja, dataset, algoritma, metrik evaluasi asli |
| Discover | cari judul/penulis, filter tag, urutkan, beri rating langsung dari kartu buku |
| Recommendations | cari buku, beri bintang 1-5 (minimal 3 buku), tekan **Get recommendations** |
| History | daftar semua rekomendasi (Read), buka detail, hapus (Delete) |
| My Ratings | lihat, ubah, tambah, hapus rating |
| Dashboard | statistik dataset dan grafik (Chart.js) dari data asli |
| Model | penjelasan lengkap model + hasil evaluasi |
| Contact | isi `app/members.json` dengan nama/NIM anggota (jangan dibiarkan kosong) |

Pengguna dikenali lewat cookie sesi acak (tanpa login), jadi rating dan riwayat tidak tercampur antar pengguna.

## Pengujian

```powershell
pytest
```
Mencakup preprocessing, collaborative/content-based, hybrid scoring, evaluasi, inference, dan smoke test web.
Test memakai **data sintetis kecil khusus test** (di folder sementara) hanya untuk memverifikasi kode; bukan pengganti dataset.
Smoke test web memakai SQLite in-memory di dalam test itu saja; aplikasi sendiri hanya memakai PostgreSQL.

## Laporan UAS dan file yang dikumpulkan

```powershell
python -m scripts.build_report --video-url "LINK_VIDEO_ANDA"
```
Membuat `docs/laporan_uas.html` dari hasil training asli. Isi kotak bertanda **ISI SENDIRI** (screenshot struktur project,
isi database, halaman website, analisis, pembagian tugas), buka di Chrome/Edge, lalu `Ctrl+P` > **Save as PDF**.
Skrip menolak berjalan jika training belum dilakukan, supaya laporan tidak berisi angka karangan.

Ekspor database (.sql) untuk dikumpulkan:
```powershell
& "C:\Program Files\PostgreSQL\16\bin\pg_dump.exe" -U postgres -d bookwise -f bookwise.sql
```
Kumpulkan: folder project lengkap (termasuk `artifacts/`), `bookwise.sql`, dan laporan `.pdf`.

## Catatan dan keterbatasan

- Sampul buku dimuat dari URL di `books.csv`. Beberapa URL Goodbooks-10k berupa gambar "nophoto" atau sudah tidak aktif;
  dalam kasus itu website otomatis menampilkan sampul tipografis (judul + penulis) sebagai cadangan.
- Skor model (0-1) adalah estimasi untuk pengurutan, bukan rating Goodreads.
- Dengan sedikit rating, estimasi selera pengguna masih kasar; sistem menolak rekomendasi bila rating kurang dari 3.
- Cookie sesi dibuat tanpa flag `Secure` agar bisa dipakai di `http://localhost`; aktifkan `https_only` bila di-deploy dengan HTTPS.
