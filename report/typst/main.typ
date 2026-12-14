// ============================================================================
// FINAL PROJECT KECERDASAN KOMPUTASIONAL — KELOMPOK 4
// Format makalah konferensi IEEE (A4, dua kolom, Times 10 pt)
//
// Semua angka hasil eksperimen dibaca dari assets/paper_stats.json, yang dibangun
// dari results/main/*.csv oleh: python src/analysis/build_paper_assets.py
// Jangan menyalin angka secara manual; jalankan ulang script tersebut bila hasil berubah.
// ============================================================================

#let S = json("assets/paper_stats.json")
#let METHODS = ("GWO", "SA", "BPSO", "GA", "GWO+SA")
#let CLFS = ("KNN", "RF")

// Akses angka terformat (koma desimal) dari JSON.
#let mv(c, m, k) = S.main.at(c).at(m).at(k).m
#let mt(c, m, k) = S.main.at(c).at(m).at(k).txt
#let fr(c, k) = S.stats.friedman.at(c).at(k)
#let wx(c, pair) = S.stats.wilcoxon.at(c).at(pair)
#let gen(c, m) = S.generalisation.at(c).at(m)
#let rg(c, k) = S.ranges.at(c).at(k)
#let bs(c, k) = S.baseline.at(c).at(k)
#let vb(c, m, k) = S.baseline.at(c).vs.at(m).at(k)

#let paper-title = "Perbandingan Seleksi Fitur Metaheuristik dan Hibrida GWO–SA untuk Prediksi Churn Pelanggan Telekomunikasi pada Dataset Cell2Cell"

#let authors = (
  (name: "Pranaja Adyatma Budiman", nrp: "5054251009"),
  (name: "Muhammad Fasya Atthaya Rosyada", nrp: "5054251006"),
  (name: "Jonathan Joyo Wibowo", nrp: "5054251026"),
  (name: "Rasya Arya Ramadhan", nrp: "5054251019"),
  (name: "Muhammad Dzaky Haidar", nrp: "5054251039"),
)
#let affiliation = "Kelompok 4, Mata Kuliah Kecerdasan Komputasional"

// ---------------------------------------------------------------- tata letak IEEE
#set document(title: paper-title, author: authors.map(a => a.name))
#set page(
  paper: "a4",
  // Margin templat konferensi IEEE A4: atas 19 mm, bawah 43 mm, kiri/kanan 14,32 mm.
  margin: (top: 19mm, bottom: 43mm, x: 14.32mm),
  columns: 2,
)
#set columns(gutter: 4.22mm)
#set text(font: ("Times New Roman", "Libertinus Serif"), size: 10pt, lang: "id", hyphenate: true)
#set par(justify: true, leading: 0.5em, spacing: 0.5em, first-line-indent: (amount: 1em, all: true))
#set math.equation(numbering: "(1)", supplement: none)
#show math.equation: set text(font: ("New Computer Modern Math",))
#set list(indent: 0.6em)
#set enum(indent: 0.6em)
#show raw: set text(size: 8.5pt)
// Rujukan persamaan gaya IEEE: "(1)".
#show ref: it => {
  let el = it.element
  if el != none and el.func() == math.equation {
    link(el.location(), numbering(el.numbering, ..counter(math.equation).at(el.location())))
  } else { it }
}

// Small caps sintetis (Times New Roman tidak memiliki fitur smcp).
#let sc(s, size: 10pt) = s.split(" ").map(w => {
  let cl = w.clusters()
  if cl.len() == 0 { return [] }
  let rest = cl.slice(1).join()
  [#text(size: size, upper(cl.first()))#if rest != none { text(size: size * 0.8, upper(rest)) }]
}).join(" ")

#set heading(numbering: (..n) => {
  let a = n.pos()
  if a.len() == 1 { numbering("I.", a.at(0)) } else { numbering("A.", a.at(1)) }
})
#show heading.where(level: 1): it => {
  set align(center)
  set text(size: 10pt, weight: "regular")
  v(9pt, weak: true)
  block(sticky: true)[
    #if it.numbering != none [#context counter(heading).display(it.numbering)~]#sc(it.body.text)
  ]
  v(5pt, weak: true)
}
#show heading.where(level: 2): it => {
  set text(size: 10pt, weight: "regular", style: "italic")
  v(7pt, weak: true)
  block(sticky: true)[#context counter(heading).display(it.numbering)~#it.body]
  v(4pt, weak: true)
}

// Tabel: "TABEL I" di atas, rata tengah; gambar: "Gbr. 1." di bawah.
#show figure.where(kind: table): set figure(numbering: "I", supplement: [Tabel])
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: image): set figure(supplement: [Gbr.])
#show figure.where(kind: "algoritma"): set figure.caption(position: top)
#show figure: set block(breakable: false)
#show figure: set place(clearance: 10pt)
#show figure.caption.where(kind: table): it => {
  set text(size: 8pt)
  set par(justify: false, first-line-indent: 0pt)
  align(center)[#upper(it.supplement)~#context it.counter.display(it.numbering) \ #it.body]
}
#show figure.caption.where(kind: image): it => {
  set text(size: 8pt)
  set par(justify: true, first-line-indent: 0pt)
  align(left)[#it.supplement~#context it.counter.display(it.numbering). #it.body]
}
#show figure.caption.where(kind: "algoritma"): it => {
  set text(size: 8.5pt)
  set par(first-line-indent: 0pt)
  align(left)[*#it.supplement #context it.counter.display(it.numbering):* #it.body]
}
#show table: set text(size: 8pt)
#show table: set par(justify: false, first-line-indent: 0pt)

#let ieee-table(columns: auto, align: center, header: (), ..rows) = table(
  columns: columns,
  align: align,
  stroke: none,
  inset: (x: 3.2pt, y: 2.4pt),
  table.hline(stroke: 0.8pt),
  table.header(..header),
  table.hline(stroke: 0.5pt),
  ..rows.pos(),
  table.hline(stroke: 0.8pt),
)
#let group-row(n, body) = (table.cell(colspan: n, align: left, inset: (top: 4pt, bottom: 2pt, x: 3.2pt))[_#body _],)

// ---------------------------------------------------------------- judul & penulis
#place(top + center, scope: "parent", float: true, clearance: 16pt)[
  #set par(first-line-indent: 0pt, justify: false)
  #text(size: 22pt, hyphenate: false)[#paper-title]
  #v(14pt)
  #grid(
    columns: (1fr, 1fr, 1fr),
    row-gutter: 10pt,
    ..authors.slice(0, 3).map(a => [#text(size: 11pt)[#a.name] \ #text(size: 9pt, style: "italic")[NRP #a.nrp]]),
  )
  #v(6pt)
  #grid(
    columns: (1fr, 1fr, 1fr, 1fr),
    [], ..authors.slice(3).map(a => grid.cell(colspan: 1)[#text(size: 11pt)[#a.name] \ #text(size: 9pt, style: "italic")[NRP #a.nrp]]), [],
  )
  #v(6pt)
  #text(size: 9pt, style: "italic")[#affiliation]
]

// ---------------------------------------------------------------- abstrak
#[
  #set text(size: 9pt, weight: "bold")
  #set par(first-line-indent: 0pt, leading: 0.45em)
  _Abstrak_—Prediksi pelanggan yang berhenti berlangganan (_churn_) menuntut subset fitur yang ringkas tanpa mengorbankan deteksi kelas minoritas. Makalah ini membandingkan lima metode seleksi fitur _wrapper_ berbasis metaheuristik, yaitu Grey Wolf Optimizer (GWO) biner, Simulated Annealing (SA), Binary Particle Swarm Optimization (BPSO), Genetic Algorithm (GA), dan hibrida GWO–SA, pada dataset Cell2Cell (51.047 pelanggan, 56 fitur, 28,82% _churn_) dengan _classifier_ K-Nearest Neighbors (KNN, $k = 5$) dan Random Forest (RF). Setiap metode diberi anggaran tepat 100 evaluasi _fitness_ per _fold_ dan dievaluasi dengan validasi silang bersarang terstratifikasi 3 × 3 pada tiga _seed_. GWO biner menghasilkan F1 kelas _churn_ tertinggi pada kedua _classifier_ (KNN #mt("KNN", "GWO", "f1")#";" RF #mt("RF", "GWO", "f1")) dengan subset paling ringkas (#mv("KNN", "GWO", "n_features") dan #mv("RF", "GWO", "n_features") dari 56 fitur). Uji Friedman pada 9 _fold_ mengindikasikan perbedaan F1 antarmetode (KNN $p = #fr("KNN", "f1").p$; RF $p = #fr("RF", "f1").p$). Hibrida GWO–SA mencapai _fitness_ validasi terendah, tetapi F1 ujinya tidak terbukti berbeda dari GWO tunggal (Wilcoxon KNN $p = #wx("KNN", "GWO+SA vs GWO").p$; RF $p = #wx("RF", "GWO+SA vs GWO").p$), sehingga perbaikan pada _fold_ dalam tidak berpindah ke data uji. RF memberi ROC-AUC lebih tinggi daripada KNN (#rg("RF", "roc_auc").min–#rg("RF", "roc_auc").max berbanding #rg("KNN", "roc_auc").min–#rg("KNN", "roc_auc").max), tetapi F1-nya lebih rendah karena _recall_ kelas _churn_ yang kecil. Tuning peluang mutasi GA dan suhu awal SA pada hibrida tidak memperbaiki F1. Dibanding seluruh 56 fitur, kelima metode menaikkan F1 pada kedua _classifier_ (GWO: KNN dari #bs("KNN", "f1").m, RF dari #bs("RF", "f1").m), tetapi ROC-AUC RF turun. Seluruh F1 masih di bawah F1 tebakan semua _churn_ (#S.trivial.all_churn), sehingga model belum layak dipakai langsung.

  #v(4pt)
  _Kata Kunci_—seleksi fitur, prediksi _churn_, Grey Wolf Optimizer, Simulated Annealing, metaheuristik hibrida, validasi silang bersarang.
]

= Pendahuluan

_Churn_ adalah kondisi ketika pelanggan berhenti menggunakan layanan. Bagi operator telekomunikasi, prediksi _churn_ yang dini memungkinkan program retensi diarahkan kepada pelanggan berisiko tinggi. Data pelanggan umumnya memuat puluhan atribut tentang lama berlangganan, pola pemakaian, interaksi layanan, dan perangkat. Sebagian atribut saling tumpang tindih atau hanya berkontribusi kecil, sehingga seleksi fitur diperlukan untuk memperoleh model yang lebih ringkas dan lebih mudah ditafsirkan.

Pendekatan _wrapper_ menilai setiap subset fitur langsung dari kinerja _classifier_ @kohavi1997wrappers. Ruang pencariannya berukuran $2^56$ pada dataset Cell2Cell, sehingga metaheuristik seperti GWO @mirjalili2014gwo, SA @kirkpatrick1983sa, BPSO @kennedy1997bpso, dan GA @yang1998ga lazim dipakai. Studi Hendro dkk. @hendro2026gras menunjukkan bahwa pola dua tahap, yaitu eksplorasi global yang diikuti penyempurnaan lokal oleh SA, dapat memangkas jumlah fitur pada prediksi _churn_. Namun, perbandingan antarmetode sering tidak adil apabila anggaran evaluasi, pembagian data, dan prapemrosesan berbeda.

Kelas _churn_ pada Cell2Cell hanya mencakup 28,82% data. Model yang selalu menebak non-_churn_ sudah mencapai akurasi 71,18% dengan _recall_ _churn_ 0%. Oleh karena itu, makalah ini memakai F1 kelas _churn_ sebagai ukuran utama. Penelitian ini menjawab tiga pertanyaan: (RQ1) bagaimana perbandingan F1, jumlah fitur, dan ROC-AUC kelima metode pada anggaran evaluasi yang sama; (RQ2) apakah pola tersebut berbeda antara KNN dan RF; dan (RQ3) apakah hibrida GWO–SA memperbaiki GWO dan SA tunggal.

Kontribusi makalah ini adalah sebagai berikut.
- Perbandingan lima metode seleksi fitur, beserta pembanding tanpa seleksi (56 fitur), dengan protokol yang identik: pembagian _fold_ yang sama, prapemrosesan bebas kebocoran, dan anggaran tepat 100 evaluasi _fitness_ per _fold_ luar.
- Analisis statistik berbasis peringkat (Friedman, Nemenyi, Wilcoxon) atas 9 _fold_ uji per _classifier_.
- Analisis selisih antara _fitness_ validasi dalam dan F1 uji yang membantu menjelaskan mengapa hibrida GWO–SA tidak mengungguli GWO.
- Analisis sensitivitas hyperparameter GA, GWO–SA, dan ukuran populasi GWO.

Bagian II membahas studi acuan. Bagian III menjelaskan dataset, Bagian IV metodologi, Bagian V hasil dan pembahasan, dan Bagian VI kesimpulan.

= Tinjauan Pustaka

Hendro dkk. @hendro2026gras mengusulkan GRAS, hibrida yang menjalankan Gravitational Search Algorithm (GSA) untuk eksplorasi lalu meneruskan _mask_ terbaiknya ke SA untuk penyempurnaan lokal. Subset fitur dievaluasi dengan KNN ($k = 5$) dan RF, serta dibandingkan dengan XGBoost dan LightGBM. @tab_acuan merangkum hasil studi tersebut pada Dataset 3 (Cell2Cell).

#figure(
  ieee-table(
    columns: (auto, 1fr, 1fr, 1fr),
    align: (left, right, right, right),
    header: ([Konfigurasi], [F1 _churn_], [ROC-AUC], [Rerata fitur]),
    [GRAS + KNN], [0,2382], [0,5411], [32,20],
    [GRAS + RF], [0,1354], [0,6138], [27,45],
    [GSA + RF], [0,1480], [0,6559], [47,60],
    [XGBoost], [0,2392], [0,6799], [—],
    [LightGBM], [0,2419], [0,6753], [—],
  ),
  caption: [Hasil Dataset 3 pada studi acuan @hendro2026gras (Tabel 7–9)],
) <tab_acuan>

Pada RF, GRAS memangkas sekitar 20 fitur dibanding GSA dengan F1 yang sedikit lebih rendah. GRAS + KNN menghasilkan F1 lebih tinggi daripada GRAS + RF, sebaliknya GRAS + RF unggul pada ROC-AUC. Pola berlawanan antara F1 dan ROC-AUC tersebut menjadi alasan KNN dan RF diuji berdampingan. Makalah ini mengadaptasi pola dua tahap GRAS dengan mengganti GSA menjadi GWO, sedangkan GWO, SA, BPSO, dan GA tunggal disertakan sebagai pembanding pada anggaran yang sama.

= Dataset dan Prapemrosesan

== Profil Dataset

Berkas `cell2cell.csv` memuat 51.047 baris dan 57 kolom, yaitu target `Churn` dan 56 prediktor. Seluruh sel terisi dan bertipe numerik. Distribusi kelas ditunjukkan pada @tab_kelas dengan rasio non-_churn_ terhadap _churn_ sekitar 2,47 : 1. Sebanyak 51 kolom (termasuk `Churn`) sudah berada pada rentang $[0, 1]$. Enam kolom lainnya adalah kode kategori nominal: `ServiceArea` (747 kode), `HandsetPrice` (16), `CreditRating` (7), `Occupation` (8), `PrizmCode` (4), dan `MaritalStatus` (3). Studi acuan mencatat 58 fitur untuk Dataset 3 @hendro2026gras, sedangkan berkas yang dipakai di sini memuat 56 prediktor; penyebab selisih tersebut tidak dijelaskan.

#figure(
  ieee-table(
    columns: (auto, 1fr, 1fr),
    align: (left, right, right),
    header: ([Kelas target], [Jumlah baris], [Proporsi]),
    [Non-_churn_ (0)], [36.336], [71,18%],
    [_Churn_ (1)], [14.711], [28,82%],
    [Total], [51.047], [100,00%],
  ),
  caption: [Distribusi kelas target Cell2Cell],
) <tab_kelas>

== Prapemrosesan Tanpa Kebocoran Data

Enam kolom kategori dikodekan dengan _one-hot encoding_ agar kode tidak ditafsirkan sebagai urutan. Satu bit _mask_ pada fitur kategori mengaktifkan seluruh kolom indikatornya. Untuk KNN, 50 fitur numerik distandardisasi agar skala tidak mendominasi jarak Euclidean, sedangkan RF memakai nilai asli. _Encoder_ dan _scaler_ hanya di-_fit_ pada data latih setiap _fold_ lalu diterapkan pada data validasi atau uji. Proporsi kelas dipertahankan tanpa _resampling_ maupun pembobotan kelas, sehingga perbedaan kinerja hanya berasal dari metode seleksi fitur dan _classifier_.

= Metodologi

== Representasi Solusi dan Fungsi Fitness

Setiap kandidat subset $S$ direpresentasikan sebagai _mask_ biner 56 bit; bit 1 berarti fitur dipakai. Jika seluruh bit bernilai nol, satu bit acak diaktifkan sebelum evaluasi. Kualitas $S$ diukur dengan fungsi _fitness_ yang diminimalkan:

$ "fitness"(S) = "0,99" (1 - overline(F)_1) + "0,01" abs(S) / 56, $ <eq_fitness>

dengan $overline(F)_1$ adalah rerata F1 kelas _churn_ pada tiga _fold_ dalam dan $abs(S)$ jumlah fitur asal yang aktif. Bobot 0,99 dan 0,01 mengikuti Persamaan (25) pada @hendro2026gras, dengan suku galat diganti menjadi $1 - overline(F)_1$. Suku kedua memberi penalti ringan pada subset besar: dua _mask_ dengan F1 validasi 0,40 bernilai 0,5976 untuk 20 fitur dan 0,6003 untuk 35 fitur. Setiap pemanggilan @eq_fitness, termasuk _mask_ yang berulang, dihitung sebagai satu evaluasi dari anggaran 100.

== Metode Seleksi Fitur

@tab_param merangkum pengaturan kelima metode. Seluruh nilai sama untuk KNN maupun RF.

_GWO biner._ Posisi serigala bersifat kontinu pada $[0, 1]^56$ dan dikonversi ke _mask_ dengan ambang 0,5. Setiap serigala ditarik oleh tiga pemimpin ($alpha$, $beta$, $delta$) @mirjalili2014gwo:
$ bold(X)'_L &= bold(X)_L - bold(A) dot.o abs(bold(C) dot.o bold(X)_L - bold(X)_i), quad L in {alpha, beta, delta}, \
  bold(X)_i &<- "clip"_([0, 1]) (1/3 sum_L bold(X)'_L), $ <eq_gwo>
dengan $bold(A) = 2a bold(r)_1 - a$, $bold(C) = 2 bold(r)_2$, dan $a$ turun linear dari 2 ke 0. Pemimpin diperbarui segera setelah setiap evaluasi.

_SA._ Dimulai dari _mask_ acak, kandidat tetangga dibentuk dengan membalik satu bit. Kandidat yang lebih buruk sebesar $Delta$ diterima dengan peluang $exp(-Delta \/ T)$ @kirkpatrick1983sa; suhu turun geometrik $T <- "0,97" T$.

_BPSO._ Kecepatan partikel diperbarui dari _personal best_ dan _global best_, lalu fungsi sigmoid $sigma(v) = 1 \/ (1 + e^(-v))$ menentukan peluang bit bernilai 1 @kennedy1997bpso.

_GA._ Populasi berevolusi melalui seleksi turnamen, _crossover_ satu titik, dan mutasi balik bit; satu individu elit dibawa tanpa evaluasi ulang @yang1998ga.

_Hibrida GWO–SA._ GWO menjelajah selama 75 evaluasi, lalu _mask_ pemimpin $alpha$ beserta _fitness_-nya menjadi titik awal dan solusi terbaik awal SA yang menyempurnakan selama 25 evaluasi (Algoritma 1). Laju pendinginan $"0,97"^(99\/25) approx "0,8864"$ membuat SA menempuh rentang suhu yang sama dengan SA tunggal (99 langkah) dalam 25 langkah.

#figure(
  ieee-table(
    columns: (auto, 1fr),
    align: (left, left),
    header: ([Metode], [Pengaturan (total 100 evaluasi)]),
    [GWO], [10 serigala × 10 iterasi (10 awal + 9 × 10); ambang 0,5],
    [SA], [1 awal + 99 tetangga; $T_0 = "0,005"$; $T <- "0,97" T$],
    [BPSO], [10 partikel × 10 iterasi; $w = "0,72"$; $c_1 = c_2 = "1,49"$; $v_max = 4$],
    [GA], [Populasi 10; 1 elit; turnamen $k = 3$; _crossover_ satu titik $p_c = "0,9"$; mutasi $1\/56$ per bit; 10 + 10 × 9],
    [GWO–SA], [GWO 10 serigala, 75 evaluasi → SA 25 evaluasi; $T_0 = "0,005"$; laju 0,8864],
  ),
  caption: [Pengaturan hyperparameter kelima metode],
) <tab_param>

#figure(
  kind: "algoritma",
  supplement: [Algoritma],
  caption: [Hibrida GWO–SA (satu _fold_ luar, satu _classifier_)],
  placement: auto,
  block(width: 100%, stroke: (top: 0.6pt, bottom: 0.6pt), inset: (x: 2pt, y: 5pt))[
    #set align(left)
    #set text(size: 8.5pt)
    #set par(first-line-indent: 0pt, justify: false, leading: 0.42em, spacing: 0.42em)
    *Masukan:* evaluator @eq_fitness (anggaran 100), $N = 10$, $G = 75$, $K = 25$, $T_0 = "0,005"$, $rho = "0,8864"$ \
    *Keluaran:* _mask_ terbaik $bold(m)^*$
    #enum(
      numbering: "1:",
      [$bold(X)_i tilde cal(U)(0, 1)^56$ untuk $i = 1, dots, N$; evaluasi $bold(m)_i = [bold(X)_i >= "0,5"]$; tetapkan $alpha, beta, delta$],
      [*while* evaluasi $< G$ *do*],
      [#h(1em) perbarui $bold(X)_i$ dengan @eq_gwo; evaluasi $bold(m)_i$; perbarui $alpha, beta, delta$],
      [$bold(m)_c, f_c <- bold(m)_alpha, f_alpha$; $bold(m)^*, f^* <- bold(m)_c, f_c$; $T <- T_0$],
      [*for* $j = 1, dots, K$ *do*],
      [#h(1em) $bold(m)' <-$ balik satu bit acak dari $bold(m)_c$; $Delta <- f(bold(m)') - f_c$],
      [#h(1em) *if* $Delta <= 0$ *or* $u < exp(-Delta \/ T)$ *then* $bold(m)_c <- bold(m)'$],
      [#h(1em) perbarui $bold(m)^*$ bila $f(bold(m)') < f^*$; $T <- rho T$],
      [*return* $bold(m)^*$],
    )
  ],
) <alg_gwo_sa>

== Classifier dan Protokol Validasi

KNN memakai $k = 5$ tetangga, jarak Euclidean, dan bobot seragam. RF memakai 100 pohon dengan `random_state` sama dengan _seed_. Keduanya berasal dari scikit-learn @pedregosa2011sklearn. Pencarian subset dijalankan terpisah untuk setiap _classifier_.

Evaluasi memakai validasi silang bersarang terstratifikasi @cawley2010overfitting. Data dibagi menjadi tiga _fold_ luar (`StratifiedKFold`, `random_state` = _seed_). Pada setiap _fold_ luar, data latih dibagi lagi menjadi tiga _fold_ dalam (`random_state` = 10 × _seed_ + _fold_) untuk menghitung @eq_fitness. Setelah 100 evaluasi, _mask_ dengan _fitness_ terendah dipakai melatih ulang _classifier_ pada seluruh data latih _fold_ luar, lalu diuji pada _fold_ uji. Siklus diulang untuk tiga _fold_ luar dan tiga _seed_ (42, 123, 456), sehingga diperoleh 9 hasil uji per metode dan _classifier_. Karena pembagian _fold_ ditentukan oleh _seed_ yang sama, kelima metode diuji pada himpunan uji yang identik. Sebagai pembanding tanpa seleksi, KNN dan RF juga dilatih dengan seluruh 56 fitur pada _fold_ yang sama (satu evaluasi, tanpa pencarian).

Metrik yang dilaporkan adalah F1, _precision_, dan _recall_ kelas _churn_, ROC-AUC, jumlah fitur asal terpilih, serta waktu dari awal pencarian hingga pelatihan ulang selesai. Setiap metrik dirata-ratakan per _seed_ (3 _fold_), lalu dilaporkan sebagai rerata ± simpangan baku ($"ddof" = 1$) antar tiga _seed_.

== Analisis Statistik

Perbedaan antarmetode diuji dengan uji Friedman @friedman1937ranks pada 9 _fold_ uji berpasangan per _classifier_, diikuti uji Nemenyi dengan _critical difference_ (CD) #S.stats.nemenyi_cd untuk $k = 5$ metode dan $N = 9$ ($alpha = "0,05"$) @demsar2006statistical. Pasangan metode yang relevan, serta tiap metode terhadap pembanding 56 fitur, diuji dengan uji peringkat bertanda Wilcoxon @wilcoxon1945individual. Sembilan _fold_ dalam satu _seed_ berbagi sebagian data latih sehingga tidak sepenuhnya independen; nilai $p$ Wilcoxon tidak dikoreksi untuk perbandingan berganda dan dibaca sebagai indikasi.

== Lingkungan Komputasi

Kelima metode dijalankan pada perangkat yang berbeda (@tab_env); pembanding 56 fitur dijalankan pada perangkat yang sama dengan GA. Protokol, _seed_, dan pembagian data identik, sehingga metrik kualitas dapat dibandingkan langsung. Sebaliknya, waktu komputasi hanya bermakna di dalam satu metode dan tidak digunakan untuk membandingkan metode.

#figure(
  ieee-table(
    columns: (auto, 1fr, auto, auto),
    align: (left, left, center, center),
    header: ([Metode], [Prosesor (tercatat)], [Inti], [Python]),
    ..for m in METHODS {
      let e = S.environment.at(m)
      let cpu = if e.cpu == "x86_64" { [x86_64 (model tidak tercatat)] } else {
        e.cpu.replace(", GenuineIntel", "").replace("Intel64 Family 6", "Intel64 Fam. 6").replace("13th Gen Intel(R) Core(TM) ", "Intel Core ")
      }
      (m.replace("+", "–"), cpu, str(e.cores), e.python)
    },
  ),
  caption: [Perangkat yang digunakan setiap metode],
) <tab_env>

= Hasil dan Pembahasan

== Kinerja Utama

@tab_hasil menyajikan hasil utama dan @fig_f1 menunjukkan sebaran F1 per _seed_. GWO biner memperoleh F1 tertinggi pada KNN (#mt("KNN", "GWO", "f1")) sekaligus _precision_, _recall_, dan ROC-AUC tertinggi, dengan jumlah fitur paling sedikit (#mv("KNN", "GWO", "n_features")). Urutan F1 KNN berikutnya adalah GWO–SA (#mv("KNN", "GWO+SA", "f1")), BPSO (#mv("KNN", "BPSO", "f1")), SA (#mv("KNN", "SA", "f1")), dan GA (#mv("KNN", "GA", "f1")). Pada RF, GWO (#mv("RF", "GWO", "f1")) dan GWO–SA (#mv("RF", "GWO+SA", "f1")) hampir sama, diikuti SA (#mv("RF", "SA", "f1")), GA (#mv("RF", "GA", "f1")), dan BPSO (#mv("RF", "BPSO", "f1")). GWO kembali memilih fitur paling sedikit (#mv("RF", "GWO", "n_features") dari 56, reduksi sekitar 70%).

BPSO pada RF menunjukkan pola berbeda: F1 dan _recall_-nya terendah (#mv("RF", "BPSO", "recall")), tetapi _precision_ (#mv("RF", "BPSO", "precision")) dan ROC-AUC (#mv("RF", "BPSO", "roc_auc")) tertinggi di antara kelima metode, dengan simpangan baku antar-_seed_ yang sangat kecil. BPSO memilih subset terbesar (#mv("RF", "BPSO", "n_features") fitur). Pola ini sejalan dengan pembanding 56 fitur, yang ROC-AUC-nya lebih tinggi lagi (#bs("RF", "roc_auc").m) dan _recall_-nya lebih rendah lagi (#bs("RF", "recall").m). Karena @eq_fitness hanya menilai F1, subset yang unggul pada ROC-AUC belum tentu dipilih.

#figure(
  placement: top,
  scope: "parent",
  {
    let num = s => float(s.replace(",", "."))
    // Pembanding 56 fitur ikut dinilai: bila lebih tinggi dari semua metode, dialah yang ditebalkan.
    let base-wins = (c, k) => k != "n_features" and METHODS.all(m => S.baseline.at(c).at(k).mean > S.main.at(c).at(m).at(k).mean)
    let best = (c, k, m) => k in S.best.at(c) and S.best.at(c).at(k) == m and not base-wins(c, k)
    let cell = (c, m, k) => { let t = mt(c, m, k); if best(c, k, m) { strong(t) } else { t } }
    let base = (c, k) => { let t = S.baseline.at(c).at(k).txt; if k in S.best.at(c) and base-wins(c, k) { strong(t) } else { t } }
    let rows = ()
    for c in CLFS {
      rows += group-row(8, if c == "KNN" [KNN ($k = 5$)] else [Random Forest (100 pohon)])
      for m in METHODS {
        rows += (m.replace("+", "–"), cell(c, m, "f1"), cell(c, m, "precision"), cell(c, m, "recall"),
                 cell(c, m, "roc_auc"), cell(c, m, "n_features"), mt(c, m, "best_fitness"), mt(c, m, "seconds"))
      }
      rows.push(table.hline(stroke: 0.3pt))
      rows += ([56 fitur], base(c, "f1"), base(c, "precision"), base(c, "recall"), base(c, "roc_auc"), [56],
               bs(c, "best_fitness").txt, bs(c, "seconds").txt)
    }
    ieee-table(
      columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
      align: (left, center, center, center, center, center, center, center),
      header: ([Metode], [F1 _churn_], [_Precision_], [_Recall_], [ROC-AUC], [Jumlah fitur], [_Fitness_ dalam], [Waktu (s)#super[†]]),
      ..rows,
    )
  },
  caption: [Hasil pada _fold_ uji luar (rerata ± SD antar tiga _seed_). Baris "56 fitur" adalah pembanding tanpa seleksi. Huruf tebal menandai nilai terbaik per _classifier_ (termasuk pembanding) untuk F1, _precision_, _recall_, ROC-AUC, dan jumlah fitur. _Fitness_ dalam adalah _fitness_ terbaik pada @eq_fitness (lebih kecil lebih baik). #super[†]Diukur pada perangkat berbeda per metode (@tab_env); tidak untuk dibandingkan antarmetode.],
) <tab_hasil>

#figure(
  image("assets/fig_f1_methods.svg", width: 100%),
  caption: [F1 kelas _churn_ per metode. Penanda berisi adalah rerata tiga _seed_, garis abu-abu ±1 SD, dan lingkaran kosong rerata masing-masing _seed_. Metode diurutkan menurut F1 per _classifier_.],
) <fig_f1>

Terkait RQ2, KNN unggul pada F1 di semua metode (#rg("KNN", "f1").min–#rg("KNN", "f1").max berbanding #rg("RF", "f1").min–#rg("RF", "f1").max untuk RF), sedangkan RF unggul pada ROC-AUC (#rg("RF", "roc_auc").min–#rg("RF", "roc_auc").max berbanding #rg("KNN", "roc_auc").min–#rg("KNN", "roc_auc").max) dan _precision_ (#rg("RF", "precision").min–#rg("RF", "precision").max berbanding #rg("KNN", "precision").min–#rg("KNN", "precision").max). _Recall_ RF hanya #rg("RF", "recall").min–#rg("RF", "recall").max. Pola ini konsisten dengan RF yang memisahkan kelas lebih baik secara peringkat, tetapi jarang melampaui ambang keputusan bawaan 0,5 untuk kelas minoritas, sehingga F1 tertekan. Arah yang sama tampak pada studi acuan (@tab_acuan). Secara angka, F1 seluruh konfigurasi KNN di sini lebih tinggi daripada GRAS + KNN (0,2382) dan F1 RF lebih tinggi daripada GRAS + RF (0,1354). Namun, studi acuan memakai galat klasifikasi pada fungsi _fitness_, anggaran pencarian yang jauh lebih besar (GSA 30 partikel dan 75 iterasi, diikuti 50 iterasi SA), 58 fitur, dan sepuluh pengulangan @hendro2026gras, sehingga tidak dapat disimpulkan bahwa metode di sini lebih baik.

== Pembanding Tanpa Seleksi Fitur

@tab_base membandingkan tiap metode dengan model 56 fitur pada _fold_ yang sama. Pada F1, kelima metode mengungguli pembanding di kedua _classifier_ (minimal 8 dari 9 _fold_). Selisihnya kecil pada KNN dan besar pada RF, karena RF dengan 56 fitur hanya memiliki _recall_ #bs("RF", "recall").m (F1 #bs("RF", "f1").m). Pada KNN, ROC-AUC juga naik. Sebaliknya, pada RF ROC-AUC seluruh metode lebih rendah daripada pembanding (#bs("RF", "roc_auc").m). Seleksi pada RF dengan demikian menaikkan F1 pada ambang 0,5, tetapi menurunkan kemampuan memeringkat pelanggan berdasarkan probabilitas _churn_.

#figure(
  ieee-table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),
    header: ([Metode], [KNN $Delta"F1"$], [KNN $Delta"AUC"$], [RF $Delta"F1"$], [RF $Delta"AUC"$]),
    ..for m in METHODS {
      let c = (cl, k) => { let v = vb(cl, m, k); [#v.delta (#v.wins/9)] }
      (m.replace("+", "–"), c("KNN", "f1"), c("KNN", "roc_auc"), c("RF", "f1"), c("RF", "roc_auc"))
    },
  ),
  caption: [Selisih terhadap pembanding 56 fitur (metode − pembanding), rerata 9 _fold_. Angka dalam kurung adalah jumlah _fold_ dengan nilai metode lebih tinggi.],
) <tab_base>

Seluruh F1 pada @tab_hasil perlu dibaca bersama acuan tanpa model. Menebak semua pelanggan sebagai _churn_ menghasilkan F1 #S.trivial.all_churn, dan menebak acak sesuai proporsi kelas menghasilkan F1 sekitar #S.trivial.random; keduanya lebih tinggi daripada F1 semua konfigurasi. Tebakan semua _churn_ tidak berguna secara operasional karena menargetkan seluruh pelanggan, tetapi perbandingan ini menunjukkan bahwa _recall_ model pada ambang 0,5 masih sangat rendah dan sinyal pada data ini lemah (ROC-AUC KNN #rg("KNN", "roc_auc").min–#rg("KNN", "roc_auc").max, RF #rg("RF", "roc_auc").min–#rg("RF", "roc_auc").max).

== Uji Statistik

@tab_rank memuat peringkat rerata Friedman. Uji Friedman menghasilkan $p < "0,05"$ untuk F1 pada KNN ($chi^2 = #fr("KNN", "f1").chi2$, $p = #fr("KNN", "f1").p$) dan RF ($chi^2 = #fr("RF", "f1").chi2$, $p = #fr("RF", "f1").p$). Karena _fold_ tidak sepenuhnya independen dan hanya ada tiga _seed_, hasil ini dibaca sebagai indikasi. Dengan CD = #S.stats.nemenyi_cd, satu-satunya pasangan yang selisih peringkatnya melampaui CD pada KNN adalah GWO (#fr("KNN", "f1").ranks.GWO) dan GA (#fr("KNN", "f1").ranks.GA). Pada RF, GWO dan GWO–SA (#fr("RF", "f1").ranks.GWO) melampaui CD terhadap BPSO (#fr("RF", "f1").ranks.BPSO). Jumlah fitur menunjukkan perbedaan pada RF ($p = #fr("RF", "n_features").p$), tetapi tidak pada KNN ($p = #fr("KNN", "n_features").p$). ROC-AUC antar lima metode tidak menunjukkan perbedaan pada kedua _classifier_ (KNN $p = #fr("KNN", "roc_auc").p$; RF $p = #fr("RF", "roc_auc").p$).

#figure(
  ieee-table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center),
    header: ([Metode], [KNN F1], [KNN fitur], [RF F1], [RF fitur]),
    ..for m in METHODS {
      (m.replace("+", "–"), fr("KNN", "f1").ranks.at(m), fr("KNN", "n_features").ranks.at(m),
       fr("RF", "f1").ranks.at(m), fr("RF", "n_features").ranks.at(m))
    },
    table.hline(stroke: 0.4pt),
    [$chi^2_F$], fr("KNN", "f1").chi2, fr("KNN", "n_features").chi2, fr("RF", "f1").chi2, fr("RF", "n_features").chi2,
    [$p$], fr("KNN", "f1").p, fr("KNN", "n_features").p, fr("RF", "f1").p, fr("RF", "n_features").p,
  ),
  caption: [Peringkat rerata Friedman pada 9 _fold_ uji (1 = terbaik: F1 tertinggi atau fitur paling sedikit)],
) <tab_rank>

@tab_wilcoxon merinci perbandingan berpasangan. GWO mengungguli GA dan BPSO pada KNN di 8 dari 9 _fold_ ($p <= "0,012"$), serta mengungguli BPSO pada RF ($p = #wx("RF", "GWO vs BPSO").p$). GWO–SA mengungguli BPSO pada RF di seluruh 9 _fold_ ($p = #wx("RF", "GWO+SA vs BPSO").p$). Perbedaan GWO dengan SA tidak mencapai $p < "0,05"$ pada kedua _classifier_.

#figure(
  ieee-table(
    columns: (auto, 1fr, 1fr),
    align: (left, center, center),
    header: ([Pasangan (A vs B)], [KNN: $Delta"F1"$ (menang; $p$)], [RF: $Delta"F1"$ (menang; $p$)]),
    ..for pair in ("GWO vs SA", "GWO vs BPSO", "GWO vs GA", "GWO+SA vs GWO", "GWO+SA vs SA", "GWO+SA vs BPSO", "GWO+SA vs GA") {
      let k = wx("KNN", pair)
      let r = wx("RF", pair)
      (pair.replace("+", "–"), [#k.delta (#k.wins/9; #k.p)], [#r.delta (#r.wins/9; #r.p)])
    },
  ),
  caption: [Uji Wilcoxon berpasangan atas F1 pada 9 _fold_ uji. $Delta"F1"$ = rerata (A − B); "menang" = jumlah _fold_ dengan F1 A > B],
) <tab_wilcoxon>

== Efek Hibrida GWO–SA

Terkait RQ3, fase SA berhasil menurunkan _fitness_ terbaik setelah fase GWO pada #S.hybrid_phase.KNN.improved dari 9 _fold_ KNN (rerata penurunan #S.hybrid_phase.KNN.mean_gain) dan #S.hybrid_phase.RF.improved dari 9 _fold_ RF (rerata #S.hybrid_phase.RF.mean_gain), seperti terlihat pada @fig_conv. Akibatnya, GWO–SA mencapai _fitness_ dalam terendah di antara semua metode (KNN #mv("KNN", "GWO+SA", "best_fitness")#";" RF #mv("RF", "GWO+SA", "best_fitness")#";" @tab_hasil). Dibanding SA tunggal, hibrida memberi F1 lebih tinggi (KNN +#wx("KNN", "GWO+SA vs SA").delta#";" RF +#wx("RF", "GWO+SA vs SA").delta) dengan fitur lebih sedikit, walaupun selisih F1-nya tidak mencapai $p < "0,05"$.

#figure(
  image("assets/fig_gwo_sa_convergence.svg", width: 100%),
  caption: [Konvergensi GWO–SA: selisih _fitness_ terbaik terhadap nilai akhirnya per evaluasi. Garis tipis adalah 9 _fold_, garis tebal reratanya, dan garis putus-putus menandai peralihan ke fase SA setelah evaluasi ke-75.],
) <fig_conv>

Keunggulan pada _fold_ dalam tersebut tidak berpindah ke data uji. F1 uji GWO–SA justru sedikit di bawah GWO (KNN #wx("KNN", "GWO+SA vs GWO").delta, menang #wx("KNN", "GWO+SA vs GWO").wins/9, $p = #wx("KNN", "GWO+SA vs GWO").p$; RF #wx("RF", "GWO+SA vs GWO").delta, $p = #wx("RF", "GWO+SA vs GWO").p$). @tab_gap menunjukkan bahwa pada KNN, selisih antara F1 validasi dalam (diturunkan dari @eq_fitness) dan F1 uji untuk GWO–SA (#gen("KNN", "GWO+SA").gap) sekitar 1,7 kali GWO (#gen("KNN", "GWO").gap). Diduga penyempurnaan lokal dengan membalik satu bit ikut mengeksploitasi variasi kecil pada estimasi F1 tiga _fold_ dalam. Gejala ini konsisten dengan _overfitting_ terhadap kriteria seleksi @cawley2010overfitting. Pada RF selisihnya mendekati nol untuk semua metode, sehingga F1 dalam menjadi penduga yang lebih jujur. Akan tetapi, F1 RF sendiri sangat bervariasi antar-_seed_ (SD hingga #S.main.RF.GA.f1.txt.split(" ± ").at(1)).

#figure(
  ieee-table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center, center, center),
    header: ([], table.cell(colspan: 3)[KNN], table.cell(colspan: 3)[RF]),
    table.hline(stroke: 0.4pt),
    [Metode], [Dalam], [Uji], [Selisih], [Dalam], [Uji], [Selisih],
    table.hline(stroke: 0.4pt),
    ..for m in METHODS {
      let k = gen("KNN", m)
      let r = gen("RF", m)
      (m.replace("+", "–"), k.inner, k.test, k.gap, r.inner, r.test, r.gap)
    },
  ),
  caption: [F1 validasi dalam (dari _fitness_ terbaik) dan F1 uji, rerata 9 _fold_],
) <tab_gap>

== Fitur Terpilih

@fig_features menampilkan fitur yang paling sering dipilih dari 45 _mask_ per _classifier_ (5 metode × 9 _fold_). Fitur durasi pemakaian perangkat dan lama berlangganan (`CurrentEquipmentDays`, `MonthsInService`) serta riwayat interaksi retensi (`MadeCallToRetentionTeam`, `RetentionCalls`) konsisten terpilih pada kedua _classifier_. `PercChangeMinutes` dan `MonthlyMinutes` lebih dominan pada RF. Sebaliknya, `ServiceArea` (747 kode kategori) tidak pernah dipilih untuk RF dan hanya 8 kali untuk KNN. Penyebabnya tidak diuji terpisah dalam penelitian ini. Meskipun fitur inti stabil, keseluruhan subset bervariasi antar-_fold_: rerata indeks Jaccard antar-_mask_ hanya #S.stability.RF.GWO–#S.stability.RF.BPSO pada RF dan #S.stability.KNN.GWO–#S.stability.KNN.GA pada KNN. Hal ini menunjukkan banyaknya subset berbeda dengan kualitas yang setara.

#figure(
  image("assets/fig_feature_frequency.svg", width: 100%),
  caption: [Sepuluh fitur yang paling sering dipilih oleh seluruh metode (45 _mask_ per _classifier_). Garis putus-putus menandai batas 45.],
) <fig_features>

== Sensitivitas Hyperparameter

Tuning dilakukan terpisah dari eksperimen utama (@tab_tuning). Untuk setiap _fold_ luar, tiga konfigurasi disaring pada subset terstratifikasi 25% data latih. Konfigurasi dengan _fitness_ dalam terendah lalu dijalankan ulang pada seluruh data latih, dibandingkan berpasangan dengan konfigurasi bawaan C0. Data uji tidak digunakan untuk memilih konfigurasi.

Untuk GA, peluang mutasi C0 = $1\/56$, C1 = $"0,5"\/56$, dan C2 = $2\/56$ diuji. C2 paling sering terpilih (KNN 6/9, RF 8/9), tetapi selisih F1 berpasangan terhadap C0 dapat diabaikan (KNN #S.tuning.ga.delta.KNN#";" RF #S.tuning.ga.delta.RF). Notebook tuning memakai _pipeline_ bersama dengan RNG _optimizer_ yang berbeda dari eksperimen GA utama. Akibatnya, F1 baseline C0 pada KNN (#S.tuning.ga.KNN.baseline.f1) berbeda dari @tab_hasil (#mt("KNN", "GA", "f1")). Selisih sekitar 0,005 akibat RNG ini sebanding dengan jarak antarmetode, sehingga keunggulan kecil perlu dibaca hati-hati.

Untuk GWO–SA, suhu awal C0 = 0,005, C1 = 0,0025, dan C2 = 0,010 diuji. C0 paling sering terpilih (KNN 7/9, RF 8/9), dengan selisih F1 #S.tuning.gwo_sa.delta.KNN (KNN) dan #S.tuning.gwo_sa.delta.RF (RF), sehingga suhu bawaan sudah memadai.

#figure(
  ieee-table(
    columns: (auto, auto, 1fr, 1fr, auto),
    align: (left, left, center, center, center),
    header: ([Metode], [_Clf._], [F1 C0 (bawaan)], [F1 hasil tuning], [$Delta"F1"$]),
    ..for (key, label) in (("ga", "GA ($p_m$)"), ("gwo_sa", "GWO–SA ($T_0$)")) {
      let t = S.tuning.at(key)
      for c in CLFS { (eval(label, mode: "markup"), c, t.at(c).baseline.f1, t.at(c).tuned.f1, t.delta.at(c)) }
    },
  ),
  caption: [Tuning hyperparameter dengan seleksi di dalam _fold_ luar (rerata ± SD antar-_seed_)],
) <tab_tuning>

Ukuran populasi GWO juga dikaji dengan anggaran tetap 100 evaluasi: 10 × 10 (eksperimen utama), 20 × 5, dan 5 × 20 (@tab_pop). Konfigurasi 5 × 20 (lebih banyak iterasi, lebih sedikit serigala) mencapai _fitness_ dalam terendah dan F1 uji tertinggi pada kedua _classifier_. Pada RF, F1 naik menjadi #S.tuning.gwo_pop.at("RF|5x20").f1 dengan hanya #S.tuning.gwo_pop.at("RF|5x20").feat fitur, tetapi ROC-AUC turun ke #S.tuning.gwo_pop.at("RF|5x20").auc. Kenaikan F1 ini diiringi pergeseran ke arah _recall_ yang lebih tinggi, bukan peningkatan pemisahan kelas secara keseluruhan. @tab_hasil tetap memakai 10 × 10. Ketiga konfigurasi dibandingkan langsung pada _fold_ uji tanpa seleksi di dalam _fold_ luar, sehingga keunggulan 5 × 20 bersifat eksploratif dan perlu diuji ulang.

#figure(
  ieee-table(
    columns: (auto, auto, auto, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center, center),
    header: ([_Clf._], [$N times T$], [F1 _churn_], [ROC-AUC], [Fitur], [_Fitness_]),
    ..for c in CLFS {
      for cfg in ("10x10", "20x5", "5x20") {
        let g = S.tuning.gwo_pop.at(c + "|" + cfg)
        (c, cfg.replace("x", " × "), g.f1, g.auc, g.feat, g.fit)
      }
    },
  ),
  caption: [Sensitivitas ukuran populasi GWO ($N$ serigala × $T$ iterasi, anggaran 100)],
) <tab_pop>

= Kesimpulan

Makalah ini membandingkan lima metode seleksi fitur _wrapper_ pada prediksi _churn_ Cell2Cell dengan protokol yang identik. (RQ1) GWO biner memberikan F1 kelas _churn_ tertinggi pada KNN (#mv("KNN", "GWO", "f1")) dan RF (#mv("RF", "GWO", "f1")) dengan subset paling ringkas (#mv("KNN", "GWO", "n_features") dan #mv("RF", "GWO", "n_features") fitur). Uji statistik mengindikasikan keunggulan atas GA pada KNN dan atas BPSO pada RF, tetapi tidak atas SA. Terhadap 56 fitur, seluruh metode menaikkan F1, tetapi ROC-AUC RF turun. (RQ2) KNN unggul pada F1, sedangkan RF unggul pada ROC-AUC dan _precision_ dengan _recall_ yang rendah, sehingga pemilihan _classifier_ bergantung pada metrik yang diprioritaskan. (RQ3) Hibrida GWO–SA mencapai _fitness_ dalam terendah dan mengungguli SA tunggal, tetapi tidak mengungguli GWO pada data uji. Penyempurnaan lokal diduga _overfit_ terhadap estimasi F1 _fold_ dalam.

Penelitian ini memiliki beberapa keterbatasan. Pertama, waktu komputasi diukur pada perangkat yang berbeda sehingga efisiensi antarmetode belum dapat dibandingkan. Kedua, hanya tiga _seed_ yang dipakai, dan sebagian selisih antarmetode pada KNN (0,001–0,010 F1) berada pada orde yang sama dengan variasi akibat RNG _optimizer_ (sekitar 0,005; Subbagian V-E). Ketiga, ambang keputusan tetap 0,5 merugikan F1 RF. Keempat, F1 seluruh model masih di bawah F1 tebakan semua _churn_ (#S.trivial.all_churn). Penelitian lanjutan perlu menjalankan seluruh metode pada satu perangkat, menambah jumlah _seed_, dan mengoptimasi ambang keputusan di dalam _fold_ dalam.

#v(4pt)
#heading(numbering: none, level: 1)[Ketersediaan Kode]
Kode, data, dan hasil per _fold_ tersedia di repositori `github.com/rasyaarya/FP-KK-RKA---Kel-4`. Seluruh angka pada makalah ini dibangkitkan dari `results/main/` oleh `src/analysis/build_paper_assets.py`.

#[
  #set text(size: 8pt)
  #show heading: set block(above: 10pt)
  #bibliography("references.bib", style: "ieee", title: [Referensi])
]
