# Final Project Kecerdasan Komputasional — Kelompok 4

Perbandingan 5 metode seleksi fitur (**GWO biner, SA, BPSO, GA, dan Hibrida BPSO + SA**) pada 2 model klasifikasi (**KNN `k=5`** dan **Random Forest**) untuk prediksi *churn* pelanggan telekomunikasi (`cell2cell.csv`, 51.047 baris, 56 fitur prediktor).

## Aturan Wajib Eksperimen
Sebelum menulis atau menjalankan kode, **wajib baca dan patuhi [EXPERIMENT_RULES.md](EXPERIMENT_RULES.md)** agar seluruh hasil anggota kelompok 100% setara dan dapat langsung digabung ke Tabel 3 di `main.typ`.

## Struktur File
- `experiment_core.py` — Kerangka pipeline bersama (loading data, nested stratified CV 3×3 × 3 seed, prapemrosesan anti-leakage, evaluator dengan anggaran ketat 100 evaluasi, auto-checkpoint, dan agregasi per-seed). **Jangan ubah tanpa kesepakatan grup.**
- `EXPERIMENT_RULES.md` — Kontrak protokol eksperimen bersama.
- `cell2cell.csv` — Dataset resmi Cell2Cell (51.047 baris, 56 fitur prediktor, target `Churn`).
- `run_bpso.py` + `results_bpso_folds.csv` + `results_bpso_summary.json` — Implementasi dan hasil eksperimen **BPSO** (selesai).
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

Buat skrip baru mengikuti pola `run_bpso.py` dengan memanggil `run_nested_cv_experiment` dari `experiment_core.py`:
- **GWO biner:** `run_gwo.py` → menghasilkan `results_gwo_folds.csv` & `results_gwo_summary.json`
- **SA:** `run_sa.py` → menghasilkan `results_sa_folds.csv` & `results_sa_summary.json`
- **GA:** `run_ga.py` → menghasilkan `results_ga_folds.csv` & `results_ga_summary.json`
- **Hibrida BPSO + SA:** `run_bpso_sa.py` → menghasilkan `results_bpso_sa_folds.csv` & `results_bpso_sa_summary.json`

Sebelum `git push`, selalu jalankan `git pull --rebase` terlebih dahulu.
