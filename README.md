# Final Project Kecerdasan Komputasional — Kelompok 4

Perbandingan 5 metode seleksi fitur (**GWO biner, SA, BPSO, GA, dan Hibrida BPSO + SA**) pada 2 model klasifikasi (**KNN `k=5`** dan **Random Forest**) untuk prediksi *churn* pelanggan telekomunikasi (`cell2cell.csv`, 51.047 baris, 56 fitur prediktor).

## Aturan Wajib Eksperimen
Sebelum menulis atau menjalankan kode, **wajib baca dan patuhi [EXPERIMENT_RULES.md](EXPERIMENT_RULES.md)** agar seluruh hasil anggota kelompok 100% setara dan dapat langsung digabung ke Tabel 3 di `report/typst/main.typ`.

## Struktur Repositori

```text
.
├── README.md, EXPERIMENT_RULES.md, requirements.txt, .gitignore
├── data/raw/cell2cell.csv              # Dataset resmi (target `Churn` + 56 fitur)
├── src/
│   ├── utils/
│   │   ├── experiment_core.py          # Pipeline bersama: nested CV 3×3 × 3 seed, OHE/Scaler anti-leakage,
│   │   │                               # evaluator anggaran 100 evaluasi, checkpoint, agregasi per-seed
│   │   └── paths.py                    # Lokasi standar data/hasil (dipakai script & notebook)
│   ├── runners/                        # Eksperimen per algoritma
│   │   ├── run_bpso.py, bpso_experiment.ipynb
│   │   ├── run_sa.py, sa_experiment.ipynb
│   │   ├── gwo_experiment.ipynb        # GWO biner (dapat dijalankan lokal/Kaggle/Colab)
│   │   ├── ga_experiment.ipynb         # GA + analisis SHAP untuk GA-RF
│   │   ├── gwo_sa_experiment.ipynb     # Hibrida GWO + SA
│   │   ├── ga_hyperparameter_tuning.ipynb
│   │   └── gwo_sa_hyperparameter_tuning.ipynb
│   └── analysis/
│       └── perbandingan_cell2cell.ipynb  # Tabel & grafik perbandingan antar-metode untuk slide
├── tests/test_run_sa.py                # Unit test optimizer SA
├── results/
│   ├── main/                           # Hasil resmi: results_<metode>_folds.csv & _summary.json
│   │                                   # (+ konvergensi GA/GWO-SA, per-seed GA, fitur terpilih BPSO)
│   ├── tuning/                         # results_gwo_tuning_comparison.csv, ga_pm_v1_official/,
│   │                                   # gwo_sa_t0_v1_official/ (manifest + checkpoint + ringkasan)
│   ├── analysis/                       # Komparasi GWO–BPSO, feature importance & SHAP GA-RF (shap_ga_rf/)
│   └── figures/                        # Grafik konvergensi, perbandingan F1, SHAP
└── report/
    ├── typst/                          # main.typ, references.bib, main.pdf
    │   └── assets/                     # Flowchart IEEE (16:9)
    └── slides/                         # slides.html, Final Project KK.pdf
```

Semua script dan notebook menentukan lokasi file lewat `src/utils/paths.py` (relatif terhadap root repositori), sehingga dapat dijalankan dari folder mana pun di dalam repositori.

## Setup

```bash
git clone git@github.com:rasyaarya/FP-KK-RKA---Kel-4.git
cd FP-KK-RKA---Kel-4
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Menjalankan Eksperimen

Script CLI (default: dataset `data/raw/cell2cell.csv`, keluaran `results/main/`):

```bash
python src/runners/run_sa.py
python src/runners/run_bpso.py
```

SA memakai suhu awal `0.005` dan pendinginan geometrik `T *= 0.97`, dengan 1 evaluasi awal + 99 tetangga per fold. Hasil per fold tersimpan otomatis; jalankan perintah yang sama untuk melanjutkan. Jika mengubah setelan, gunakan `--out-dir` baru agar hasil tidak tercampur dengan checkpoint lama.

Notebook di `src/runners/` dibuka langsung dari folder tersebut (Jupyter/VS Code):
- `bpso_experiment.ipynb` — secara default membaca hasil tersimpan; ubah `RUN_BPSO = True` untuk menjalankan ulang ke `results/reruns/bpso/`.
- `gwo_experiment.ipynb` — mode lokal menulis ke `results/reruns/gwo/`; hasil resmi ada di `results/main/`.
- `ga_experiment.ipynb`, `gwo_sa_experiment.ipynb` — melanjutkan dari checkpoint di `results/main/`.
- Notebook tuning menulis ke `results/tuning/<RUN_ID>_<mode>/`; `manifest.json` memverifikasi hash dataset dan `experiment_core.py`, jadi **jangan ubah kedua file tersebut** bila ingin melanjutkan run yang ada. Mode smoke (`GA_TUNING_SMOKE=1` / `GWO_SA_TUNING_SMOKE=1`) hanya untuk uji alur dan diabaikan git.

Metode baru mengikuti pola `src/runners/run_bpso.py`: panggil `run_nested_cv_experiment` dari `experiment_core.py` dengan `csv_path=DATA_CSV` dan `out_dir=RESULTS_MAIN` sehingga menghasilkan `results/main/results_<metode>_folds.csv` & `results/main/results_<metode>_summary.json`.

## Pengujian

```bash
python -m unittest discover -s tests
```

## Kompilasi Laporan & Slide

```bash
cd report/typst
typst compile main.typ           # menghasilkan report/typst/main.pdf
```

Slide presentasi: buka `report/slides/slides.html` di browser.

Sebelum `git push`, selalu jalankan `git pull --rebase` terlebih dahulu.
