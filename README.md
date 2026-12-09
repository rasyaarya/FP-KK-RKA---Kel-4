# Final Project Kecerdasan Komputasional — Kelompok 4

Perbandingan 5 metode seleksi fitur (**GWO biner, SA, BPSO, GA, dan Hibrida BPSO + SA**) pada 2 model klasifikasi (**KNN `k=5`** dan **Random Forest**) untuk prediksi *churn* pelanggan telekomunikasi (`cell2cell.csv`, 51.047 baris, 56 fitur prediktor).

## Aturan Wajib Eksperimen
Sebelum menulis atau menjalankan kode, **wajib baca dan patuhi [EXPERIMENT_RULES.md](EXPERIMENT_RULES.md)** agar seluruh hasil anggota kelompok 100% setara dan dapat langsung digabung ke Tabel 3 di `main.typ`.

## Struktur File
- `experiment_core.py` — Kerangka pipeline bersama (loading data, nested stratified CV 3×3 × 3 seed, prapemrosesan anti-leakage, evaluator dengan anggaran ketat 100 evaluasi, auto-checkpoint, dan agregasi per-seed). **Jangan ubah tanpa kesepakatan grup.**
- `EXPERIMENT_RULES.md` — Kontrak protokol eksperimen bersama.
- `cell2cell.csv` — Dataset resmi Cell2Cell (51.047 baris, 56 fitur prediktor, target `Churn`).
- `run_bpso.py` + `results_bpso_folds.csv` + `results_bpso_summary.json` — Implementasi dan hasil eksperimen **BPSO** (selesai).
- `bpso_experiment.ipynb` — Notebook BPSO dengan implementasi optimizer dan opsi menjalankan ulang pipeline.
- `results_gwo_folds.csv` + `results_gwo_summary.json` — Hasil GWO.
- `results_gwo_bpso_comparison.csv` — Komparasi terpisah GWO–BPSO berdasarkan ringkasan mean/SD, waktu, fitur, dan cache.
- `main.typ`, `references.bib`, `main.pdf` — Naskah laporan IEEE 2-kolom (Typst).
- `flowchart_eksperimen_ieee.png`, `flowchart_bpso_sa_ieee.png` — Flowchart standar IEEE (16:9).

## Cara Setup & Menambahkan Metode Masing-Masing
```bash
git clone git@github.com:rasyaarya/FP-KK-RKA---Kel-4.git
cd FP-KK-RKA---Kel-4
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Untuk melihat ringkasan BPSO, buka `bpso_experiment.ipynb` dari repository ini. Secara default notebook memakai hasil yang sudah tersimpan; ubah `RUN_BPSO = True` untuk menjalankan atau melanjutkan eksperimen BPSO ke folder `notebook_results_bpso/`. Komparasi GWO–BPSO tersedia terpisah di `results_gwo_bpso_comparison.csv`.

Buat skrip baru mengikuti pola `run_bpso.py` dengan memanggil `run_nested_cv_experiment` dari `experiment_core.py`:
- **GWO biner:** `run_gwo.py` → menghasilkan `results_gwo_folds.csv` & `results_gwo_summary.json`
- **SA:** `run_sa.py` → menghasilkan `results_sa_folds.csv` & `results_sa_summary.json`
- **GA:** `run_ga.py` → menghasilkan `results_ga_folds.csv` & `results_ga_summary.json`
- **Hibrida BPSO + SA:** `run_bpso_sa.py` → menghasilkan `results_bpso_sa_folds.csv` & `results_bpso_sa_summary.json`

Untuk menjalankan SA pada kedua classifier dan ketiga seed resmi:

```bash
python run_sa.py
```

SA memakai suhu awal `0.005` dan pendinginan geometrik `T *= 0.97`, dengan 1 evaluasi awal + 99 tetangga per fold. Hasil per fold tersimpan otomatis; jalankan perintah yang sama untuk melanjutkan. Jika mengubah setelan SA, gunakan `--out-dir` baru agar hasilnya tidak tercampur dengan checkpoint lama.

Sebelum `git push`, selalu jalankan `git pull --rebase` terlebih dahulu.
