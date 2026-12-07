# Folder docs

- `report_template.html.j2`: template laporan UAS (bahasa Indonesia).
- `laporan_uas.html`: dibuat oleh `python -m scripts.build_report` setelah training selesai
  (angka evaluasi dibaca dari `artifacts/evaluation.json`, tidak diketik manual).

Ubah ke PDF dengan membuka `laporan_uas.html` di Chrome/Edge lalu Ctrl+P > Save as PDF.
