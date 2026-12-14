# EXPERIMENT_RULES.md — Kontrak Eksperimen Bersama (Kelompok 4 · Final Project KK)

> **Instruksi untuk AI Coding Agent & Anggota Kelompok:**  
> Wajib patuhi **seluruh aturan di bawah ini tanpa pengecualian** agar hasil eksperimen dari 5 metode (**GWO biner, SA, BPSO, GA, dan Hibrida BPSO + SA**) dapat dibandingkan secara adil dan digabungkan langsung ke Tabel 3 laporan IEEE (`report/typst/main.typ`). Jangan mengubah library, seed, preprocessing, hyperparameter classifier, atau rumus agregasi di luar kontrak ini.

---

## 1. Dataset & Representasi Mask (56-bit)
- **File dataset:** `data/raw/cell2cell.csv` (51.047 baris, 57 kolom: target `Churn` + 56 fitur prediktor, 0 missing value).
- **Urutan 56 bit mask:** Mengikuti **urutan kolom asli di `cell2cell.csv`** setelah kolom `Churn` dibuang (`FEATURE_COLS = [c for c in df.columns if c != 'Churn']`).
- **Aturan bit:** `1` = fitur asal dipakai, `0` = fitur asal diabaikan.
- **Perbaikan mask nol penuh:** Jika seluruh 56 bit kandidat bernilai `0`, wajib aktifkan 1 bit secara acak (`rng.integers(0, 56)`) sebelum evaluasi *fitness*.

---

## 2. Pembagian Fold & Seed (Nested Stratified Cross-Validation)
- **3 Seed wajib:** `SEEDS = [42, 123, 456]`
- **Outer CV (3 fold):**
  ```python
  outer_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
  ```
- **Inner CV (3 fold, di dalam data latih outer fold `fold_idx` = 0, 1, 2):**
  ```python
  inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed * 10 + fold_idx)
  ```
- Data uji (*outer test fold*) **dilarang keras** disentuh selama prapemrosesan maupun pencarian subset fitur.

---

## 3. Prapemrosesan (Anti Data Leakage & Tanpa Resampling)
- **6 kolom kategoris (nominal/berkode integer):**
  ```python
  CAT_COLS = ['ServiceArea', 'HandsetPrice', 'CreditRating', 'PrizmCode', 'Occupation', 'MaritalStatus']
  NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]  # 50 kolom
  ```
- **Encoding kategori:** Gunakan `OneHotEncoder(handle_unknown='ignore', sparse_output=True)` yang di-`fit` **hanya pada data latih fold** (inner train saat pencarian, outer train saat retrain).
  - **Aturan 1 bit = 1 fitur asal:** Jika bit untuk sebuah kolom di `CAT_COLS` bernilai `1`, maka **seluruh kolom hasil One-Hot** milik fitur asal tersebut ikut diaktifkan.
- **Scaling numerik (50 kolom `NUM_COLS`):**
  - Untuk **KNN:** wajib `StandardScaler()` yang di-`fit` **hanya pada data latih fold**.
  - Untuk **Random Forest (RF):** **tanpa standardisasi** (pakai nilai numerik asli).
- **Resampling:** **DILARANG** memakai *oversampling* (SMOTE/ROS), *undersampling* (RUS), atau `class_weight='balanced'`. Pertahankan proporsi kelas asli (71,18% non-churn / 28,82% churn).

---

## 4. Classifier & Lingkungan Eksekusi (WAJIB `scikit-learn` CPU)
- **DILARANG memakai `cuML` / GPU** (agar tidak terjadi perbedaan implementasi seperti `max_depth=16` dan agar kompatibel dengan matriks *sparse* OneHotEncoder).
- Gunakan **`scikit-learn` CPU** dengan pengaturan persis berikut:
  - **KNN:**
    ```python
    KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='uniform', n_jobs=-1)
    ```
  - **Random Forest:**
    ```python
    RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    ```
  *(Dilarang mengubah `max_depth`, `min_samples_split`, `max_features`, atau `class_weight`.)*

---

## 5. Fungsi Fitness & Anggaran Evaluasi (Tepat 100 Evaluasi)
- **Fungsi fitness (diminimalkan):**
  ```python
  fitness = 0.99 * (1.0 - mean_inner_f1_churn) + 0.01 * (int(mask.sum()) / 56.0)
  ```
  di mana `mean_inner_f1_churn` adalah rata-rata `f1_score(y_val, y_pred, pos_label=1, zero_division=0)` dari 3 *inner fold*.
- **Anggaran pencarian:** Tepat **100 pemanggilan fitness** per `(seed, outer_fold, classifier)`.
  - Populasi awal dan *mask* yang berulang **tetap dihitung sebagai 1 evaluasi** terhadap jatah 100.
  - Boleh memakai *memoization/cache* agar *mask* yang sama tidak melatih ulang model, **tetapi `eval_count` tetap wajib bertambah 1** setiap kali *mask* dievaluasi (dilarang mengambil evaluasi ekstra gratis).
- **Aturan khusus 5 metode:**
  1. **GWO biner:** Posisi kontinu di `[0, 1]`, ambang `0.5` saat konversi ke bit; posisi kontinu dipertahankan antar iterasi; total 100 evaluasi (misal 10 agen × 10 iterasi).
  2. **SA:** Mulai dari 1 mask acak, bangkitkan tetangga dengan *flip* 1 bit, aturan penerimaan `exp(-delta / T)` + jadwal pendinginan, simpan `best_mask` terpisah; total 100 evaluasi (1 awal + 99 tetangga).
  3. **BPSO:** 10 partikel × 10 iterasi = 100 evaluasi; update kecepatan dari `pbest` dan `gbest`, fungsi sigmoid untuk peluang bit `1`.
  4. **GA:** Populasi mask acak, seleksi turnamen, *crossover* satu titik, mutasi balik bit, simpan `best_mask` lintas generasi; total 100 evaluasi (misal 10 individu × 10 generasi).
  5. **Hibrida BPSO + SA:** Tepat **75 evaluasi BPSO** + **25 evaluasi tetangga SA** = 100 evaluasi. Fitness mask awal SA diambil dari hasil terbaik BPSO (tidak dihitung ulang). Jika SA tidak menemukan perbaikan fitness, kembalikan mask awal dari BPSO.

---

## 6. Metrik, Agregasi `F1 ± SD`, Waktu (`Detik`), dan Output Wajib
- **Pelatihan ulang (*retrain*):** Setelah 100 evaluasi selesai pada suatu *outer fold*, ambil `best_mask` dengan fitness terendah, latih ulang classifier pada **seluruh data latih outer fold** dengan fitur terpilih, lalu prediksi pada **outer test fold**.
- **Metrik per outer fold (kelas target `pos_label=1`):**
  - `f1`: `f1_score(y_test, y_pred, pos_label=1, zero_division=0)`
  - `precision`: `precision_score(y_test, y_pred, pos_label=1, zero_division=0)`
  - `recall`: `recall_score(y_test, y_pred, pos_label=1, zero_division=0)`
  - `roc_auc`: `roc_auc_score(y_test, y_proba[:, 1])`
  - `n_features`: jumlah bit `1` pada `best_mask` (skala `1..56`, **bukan** jumlah kolom setelah One-Hot!)
  - `seconds`: `time.perf_counter()` dari **awal pencarian optimizer hingga selesai retrain** pada outer fold tersebut.
- **Cara agregasi wajib (sesuai `main.typ`):**
  1. Untuk setiap `seed` di `[42, 123, 456]`, hitung rata-rata tiap metrik dari 3 *outer fold* → menghasilkan **3 nilai per metrik** (1 per seed).
  2. Hitung `mean` dan `std(ddof=1)` dari **3 nilai antar-seed tersebut** untuk pelaporan `F1 ± SD` dan metrik lainnya di Tabel 3.
  *(Jangan menghitung `std` langsung dari 9 baris gabungan tanpa rata-rata per seed terlebih dahulu.)*
- **File output yang wajib disimpan setiap anggota (di folder `results/main/`):**
  1. `results_<metode>_folds.csv` (berisi 9 baris per classifier: `classifier, seed, outer_fold, f1, precision, recall, roc_auc, n_features, seconds, best_fitness, selected_mask`).
  2. `results_<metode>_summary.json` (berisi ringkasan mean & SD antar-seed siap salin ke Tabel 3 + info spesifikasi CPU).

---

## 7. Larangan Keras (Checklist Audit Sebelum Serahkan Hasil)
- [ ] Tidak memakai `cuML` / GPU.
- [ ] Tidak ada *resampling* (SMOTE / undersampling / `class_weight`).
- [ ] Tidak ada kebocoran data (`OneHotEncoder` dan `StandardScaler` hanya di-`fit` pada data latih fold).
- [ ] Total evaluasi fitness per outer fold = tepat `100` (termasuk populasi awal & mask berulang).
- [ ] `n_features` menghitung jumlah **fitur asal** (`mask.sum()`, maks 56), bukan jumlah kolom OHE.
- [ ] Agregasi `F1 ± SD` dirata-ratakan per *seed* dulu (3 fold → 1 angka per seed), baru mean & SD antar 3 *seed*.
