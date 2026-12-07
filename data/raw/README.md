# Dataset Goodbooks-10k

Letakkan **4 file** berikut di folder ini:

| File | Isi |
|------|-----|
| `books.csv` | metadata buku (judul, penulis, tahun, rating rata-rata, URL sampul) |
| `ratings.csv` | rating pengguna (`user_id`, `book_id`, `rating`) |
| `book_tags.csv` | relasi buku dan tag (`goodreads_book_id`, `tag_id`, `count`) |
| `tags.csv` | nama tag (`tag_id`, `tag_name`) |

Sumber resmi: https://github.com/zygmuntz/goodbooks-10k

Cara mudah: `python -m scripts.download_dataset` (bila gagal, unduh manual dari link di atas).
Dataset tidak disertakan di repo ini dan tidak boleh diganti data tiruan.
