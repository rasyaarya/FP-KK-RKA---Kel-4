// ============================================================================
// FINAL PROJECT KECERDASAN KOMPUTASIONAL — FORMAT IEEE 2-KOLOM (TYPST)
// ============================================================================

#let paper_title = "Perbandingan Metode Seleksi Fitur Metaheuristik dan Hibrida BPSO + SA untuk Prediksi Churn Pelanggan Cell2Cell"
#let paper_subtitle = "Final Project · Kecerdasan Komputasional"

#let authors_row1 = (
  (name: "Pranaja Adyatma Budiman", nrp: "5054251009"),
  (name: "Muhammad Fasya Atthaya Rosyada", nrp: "5054251006"),
  (name: "Jonathan Joyo Wibowo", nrp: "5054251026"),
)

#let authors_row2 = (
  (name: "Rasya Arya Ramadhan", nrp: "5054251019"),
  (name: "Muhammad Dzaky Haidar", nrp: "5054251039"),
)

#let affiliation = "Kelompok 4 · Mata Kuliah Kecerdasan Komputasional"

#set document(
  title: paper_title,
  author: (..authors_row1, ..authors_row2).map(a => a.name),
)

#set page(
  paper: "a4",
  margin: (top: 19mm, bottom: 20mm, left: 16mm, right: 16mm),
  footer: context {
    align(center)[#text(size: 8.5pt, fill: black)[#counter(page).display()]]
  },
)

#set text(
  font: "Libertinus Serif",
  size: 9.5pt,
  fill: black,
  lang: "id",
  hyphenate: true,
)

#set par(
  justify: true,
  leading: 0.56em,
  spacing: 0.65em,
  first-line-indent: 1.2em,
)

#set math.equation(numbering: "(1)")

// Penomoran Heading Gaya IEEE
#set heading(numbering: (..nums) => {
  let arr = nums.pos()
  if arr.len() == 1 {
    numbering("I.", arr.at(0))
  } else if arr.len() == 2 {
    numbering("A.", arr.at(1))
  } else {
    numbering("1)", arr.at(2))
  }
})

#show heading.where(level: 1): it => {
  set align(center)
  set text(size: 10pt, weight: "bold", fill: black)
  v(0.85em, weak: true)
  smallcaps(it)
  v(0.4em, weak: true)
}

#show heading.where(level: 2): it => {
  set align(left)
  set text(size: 9.5pt, weight: "bold", style: "italic", fill: black)
  v(0.6em, weak: true)
  it
  v(0.3em, weak: true)
}

#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: it => {
  set text(size: 8.5pt, fill: black)
  align(center, it)
}

#show table: set text(size: 8.1pt, fill: black)
#show table: set par(justify: false, leading: 0.48em)
#set table(
  stroke: (x, y) => (
    top: if y == 0 { 0.9pt + black } else if y == 1 { 0.6pt + black } else { 0pt },
    bottom: 0.6pt + black,
  ),
  inset: (x: 4pt, y: 3.5pt),
)

// Header Judul 1 Kolom
#align(center)[
  #text(size: 8.5pt, weight: "bold", tracking: 0.06em)[#upper(paper_subtitle)]
  #v(0.35em)
  #text(size: 15pt, weight: "bold")[#paper_title]
  #v(0.75em)
  #grid(
    columns: 3,
    gutter: 14pt,
    ..authors_row1.map(a => [
      #text(size: 9.5pt, weight: "bold")[#a.name] \
      #text(size: 8.3pt)[NRP #a.nrp]
    ])
  )
  #v(0.45em)
  #grid(
    columns: 2,
    gutter: 28pt,
    ..authors_row2.map(a => [
      #text(size: 9.5pt, weight: "bold")[#a.name] \
      #text(size: 8.3pt)[NRP #a.nrp]
    ])
  )
  #v(0.5em)
  #text(size: 8.5pt, style: "italic")[#affiliation]
]

#v(0.55em)
#line(length: 100%, stroke: 0.7pt + black)
#v(0.45em)

// Layout Dua Kolom
#show: rest => columns(2, gutter: 14pt, rest)

// Abstrak & Kata Kunci
#block(width: 100%, inset: (y: 3pt))[
  #set par(first-line-indent: 0pt)
  #text(size: 9pt)[
    *Abstrak—*Laporan ini merancang perbandingan lima skenario seleksi fitur berbasis metaheuristik untuk memprediksi pelanggan telekomunikasi yang berhenti berlangganan (_churn_). Dataset Cell2Cell yang digunakan memuat 51.047 baris dan 56 fitur prediktor dengan proporsi kelas tidak seimbang (71,18% non-_churn_ dan 28,82% _churn_). Lima eksperimen seleksi fitur yang dibandingkan mencakup Grey Wolf Optimizer (GWO) biner, Simulated Annealing (SA), Binary Particle Swarm Optimization (BPSO), Genetic Algorithm (GA), serta hibrida BPSO + SA. Kelima skenario diuji pada dua model klasifikasi, yakni K-Nearest Neighbors (KNN) dan Random Forest (RF), sehingga membentuk 10 konfigurasi uji. Evaluasi memakai validasi silang bersarang terstratifikasi (3 _fold_ luar dan 3 _fold_ dalam pada 3 _seed_) dengan anggaran setara 100 evaluasi _fitness_ per _optimizer_. Penilaian mengutamakan F1 kelas _churn_, di samping jumlah fitur terpilih, ROC-AUC, _precision_, _recall_, dan waktu komputasi. Profil dataset telah diverifikasi, sedangkan eksperimen klasifikasi masih berupa rancangan.

    #v(0.35em)
    *Kata Kunci—*seleksi fitur, prediksi _churn_, BPSO, Simulated Annealing, GWO, Genetic Algorithm, Cell2Cell.
  ]
]

= Pendahuluan

_Churn_ adalah kondisi ketika pelanggan berhenti menggunakan layanan telekomunikasi. Kemampuan memprediksi _churn_ sejak dini membantu perusahaan memprioritaskan pelanggan berisiko tinggi dalam program retensi sehingga biaya penanganan menjadi lebih terarah. Dataset pelanggan umumnya menyimpan puluhan atribut mengenai lama berlangganan, pola pemakaian, dan informasi perangkat. Sebagian atribut dapat saling tumpang tindih atau memberi kontribusi kecil terhadap klasifikasi, sehingga seleksi fitur diperlukan untuk menguji apakah pola _churn_ dapat dipelajari dengan subset kolom yang lebih ringkas.

Pada dataset Cell2Cell, model yang selalu menebak non-_churn_ sudah mencapai akurasi 71,18%, tetapi _recall_ kelas _churn_ bernilai 0%. Kondisi tersebut membuat akurasi kurang representatif untuk menilai kualitas deteksi pelanggan yang berhenti berlangganan. Penelitian ini menetapkan F1 kelas _churn_ sebagai ukuran utama agar ketepatan prediksi dan cakupan deteksi kelas minoritas sama-sama diperhitungkan.

Berdasarkan latar belakang tersebut, rancangan eksperimen ini menjawab tiga pertanyaan berikut:
1. Bagaimana perbandingan F1 kelas _churn_, jumlah fitur terpilih, dan waktu komputasi di antara lima metode seleksi fitur (GWO biner, SA, BPSO, GA, dan hibrida BPSO + SA)?
2. Apakah pengaruh seleksi fitur menunjukkan pola hasil yang berbeda antara _classifier_ KNN ($k = 5$) dan Random Forest?
3. Apakah hibrida BPSO + SA mampu memperbaiki performa BPSO maupun SA tunggal ketika diberi anggaran evaluasi _fitness_ yang sama?

Tujuan rancangan ini adalah mengevaluasi kelima metode seleksi fitur berbasis _wrapper_ tersebut pada KNN dan Random Forest (total 10 konfigurasi) menggunakan protokol validasi yang seragam dan bebas kebocoran data.

= Tinjauan Pustaka

Penelitian ini mengacu pada studi Hendro dkk. @hendro2026gras yang mengusulkan metode hibrida GRAS untuk seleksi fitur pada prediksi _churn_ telekomunikasi. GRAS menjalankan Gravitational Search Algorithm (GSA) pada tahap pertama guna mengeksplorasi beberapa wilayah ruang solusi, lalu meneruskan _mask_ fitur terbaiknya ke Simulated Annealing (SA) untuk penyempurnaan lokal. Subset fitur pada studi tersebut dievaluasi dengan KNN ($k = 5$) dan Random Forest (RF), serta dibandingkan terhadap pembanding pohon _boosting_ (XGBoost dan LightGBM) sebagai konteks performa model tabular.

#figure(
  table(
    columns: (1.5fr, 0.85fr, 0.9fr, 0.95fr),
    align: (left, right, right, right),
    table.header([*Konfigurasi*], [*F1 _churn_*], [*ROC-AUC*], [*Rerata fitur*]),
    [GRAS + KNN], [0,2382], [0,5411], [32,20],
    [GRAS + RF], [0,1354], [0,6138], [27,45],
    [GSA + RF], [0,1480], [0,6559], [47,60],
    [XGBoost], [0,2392], [0,6799], [-],
    [LightGBM], [0,2419], [0,6753], [-],
  ),
  caption: [Ringkasan hasil Dataset 3 dari Tabel 7 hingga Tabel 9 pada studi acuan @hendro2026gras. Jumlah fitur tidak dicantumkan untuk model _boosting_.],
) <tab_acuan>

Seperti terlihat pada @tab_acuan, pada _classifier_ RF yang sama, GRAS memangkas sekitar 20 fitur dibanding GSA meski skor F1 pada Dataset 3 sedikit lebih rendah. Di sisi lain, GRAS + KNN menghasilkan F1 lebih tinggi daripada GRAS + RF, sedangkan GRAS + RF memperoleh ROC-AUC lebih tinggi. Perbedaan karakteristik tersebut menjadi dasar untuk menguji KNN dan RF secara berdampingan pada rancangan ini.

Untuk tahap pencarian global, rancangan ini mengadaptasi pola dua tahap GRAS dengan mengganti GSA menjadi Binary Particle Swarm Optimization (BPSO) @kennedy1997bpso yang dipasangkan dengan SA @kirkpatrick1983sa. BPSO dipilih karena memiliki formulasi biner langsung melalui fungsi sigmoid dan cepat menuju wilayah solusi menjanjikan pada anggaran evaluasi terbatas, sedangkan SA berperan melakukan penyempurnaan lokal di sekitar solusi terbaik BPSO. Keempat metaheuristik tunggal, yakni GWO biner @mirjalili2014gwo, SA @kirkpatrick1983sa, BPSO @kennedy1997bpso, dan GA @yang1998ga, disertakan sebagai pembanding pada anggaran evaluasi yang sama.

= Dataset dan Prapemrosesan

== Profil Dataset Cell2Cell

Dataset yang digunakan adalah `cell2cell.csv` dengan total 51.047 baris dan 57 kolom, terdiri atas satu kolom target `Churn` serta 56 kolom prediktor. Audit awal menunjukkan seluruh sel terisi tanpa nilai hilang dan seluruh entri dapat dibaca sebagai angka. Pada Tabel 5 studi acuan @hendro2026gras, Dataset 3 tercatat memiliki 58 fitur karena masih mencakup kolom identitas mentah dari repositori sumber, sedangkan file kerja yang digunakan pada rancangan ini memakai 56 kolom prediktor aktif.

#figure(
  table(
    columns: (1.4fr, 1fr, 0.9fr),
    align: (left, right, right),
    table.header([*Kelas target*], [*Jumlah baris*], [*Proporsi*]),
    [Non-_churn_ (`0`)], [36.336], [71,18%],
    [_Churn_ (`1`)], [14.711], [28,82%],
    [*Total*], [*51.047*], [*100,00%*],
  ),
  caption: [Distribusi kelas target pada `cell2cell.csv`.],
) <tab_kelas>

Distribusi kelas pada @tab_kelas memperlihatkan rasio non-_churn_ terhadap _churn_ sekitar 2,47 banding 1. Hasil pemeriksaan rentang nilai menunjukkan 51 dari 57 kolom (termasuk `MonthsInService`, `MonthlyMinutes`, dan `CurrentEquipmentDays`) telah berada pada interval $[0, 1]$. Enam kolom lainnya tersimpan sebagai kode bilangan bulat di luar rentang tersebut, yaitu `ServiceArea` (0 sampai 746), `HandsetPrice` (0 sampai 15), `CreditRating` (0 sampai 6), `PrizmCode` (0 sampai 3), `Occupation` (0 sampai 7), dan `MaritalStatus` (0 sampai 2).

== Strategi Prapemrosesan dan Pencegahan Kebocoran Data

Perlakuan prapemrosesan disesuaikan dengan sifat masing-masing _classifier_. Untuk KNN, fitur numerik distandardisasi agar variabel berskala besar tidak mendominasi perhitungan jarak, sementara RF memakai fitur numerik tanpa standardisasi. Kolom berkode nominal dikodekan menjadi fitur indikator agar nilai kode tidak ditafsirkan sebagai urutan numerik. Ketika satu fitur kategoris diaktifkan pada _mask_, seluruh kolom indikator turunannya ikut aktif mengikuti satu bit fitur asalnya.

Seluruh parameter standardisasi dan daftar kategori dipelajari hanya dari bagian data latih pada tiap _fold_ lalu diterapkan pada data validasi dan data uji. Proporsi kelas asli dipertahankan tanpa _resampling_ supaya perbedaan performa murni mencerminkan pengaruh metode seleksi fitur dan _classifier_.

= Metodologi Penelitian

== Representasi Solusi dan Fungsi Fitness

Setiap kandidat subset fitur $S$ direpresentasikan sebagai vektor biner (_mask_) sepanjang 56 bit. Nilai bit `1` berarti fitur asal dipakai, sedangkan nilai `0` berarti fitur diabaikan. Apabila seluruh bit kandidat bernilai nol, satu fitur acak diaktifkan terlebih dahulu sebelum evaluasi. Pendekatan ini termasuk kategori _wrapper_ karena kualitas tiap _mask_ dinilai langsung dari kinerja _classifier_ pada subset fitur terpilih.

Kualitas subset $S$ dihitung menggunakan fungsi _fitness_ yang harus diminimalkan:

$ "fitness"(S) = 0,99 (1 - overline("F1")_"churn") + 0,01 (abs(S) / 56) $ <eq_fitness>

Pada @eq_fitness, $overline("F1")_"churn"$ menyatakan rata-rata F1 kelas _churn_ pada tiga _fold_ dalam, sedangkan $|S|$ adalah jumlah fitur asal yang aktif. Pembobotan 0,99 dan 0,01 mengikuti Persamaan (25) studi acuan @hendro2026gras dengan penyesuaian suku galat ke F1 kelas _churn_. Suku pertama menempatkan kualitas deteksi _churn_ sebagai prioritas utama, sedangkan suku kedua memberi penalti ringan bagi subset berukuran besar. Sebagai contoh, jika dua _mask_ sama-sama mencapai F1 validasi 0,40, _mask_ dengan 20 fitur menghasilkan _fitness_ sekitar 0,5976, lebih rendah daripada _mask_ dengan 35 fitur yang bernilai 0,6003, sehingga subset lebih ringkas akan dipilih.

== Lima Eksperimen Seleksi Fitur

Lima metode seleksi fitur berikut dijalankan pada setiap _fold_ luar dan tiap _classifier_ dengan anggaran seragam sebesar 100 pemanggilan fungsi _fitness_.

Eksperimen pertama menggunakan Grey Wolf Optimizer (GWO) biner @mirjalili2014gwo. Populasi agen dibentuk dengan posisi kontinu yang pada setiap iterasi dipandu oleh tiga agen ber-_fitness_ terbaik (_alpha_, _beta_, dan _delta_). Untuk ruang biner, posisi dibatasi ke interval $[0, 1]$ lalu dikonversi menjadi bit dengan ambang 0,5 sebelum evaluasi _mask_, sementara posisi kontinu tetap disimpan untuk pembaruan iterasi berikutnya.

Eksperimen kedua menggunakan Simulated Annealing (SA) @kirkpatrick1983sa. Pencarian dimulai dari satu _mask_ acak dan membangkitkan kandidat tetangga dengan membalik satu bit. Tetangga ber-_fitness_ lebih rendah langsung diterima. Jika tetangga lebih buruk sebesar $Delta$, peluang penerimaannya adalah $exp(-Delta / T)$ dengan $T$ sebagai suhu yang diturunkan bertahap selama pendinginan, sedangkan solusi terbaik disimpan terpisah dari posisi saat ini.

Eksperimen ketiga menggunakan Binary Particle Swarm Optimization (BPSO) @kennedy1997bpso. Sekumpulan partikel diinisialisasi dengan _mask_ acak; tiap partikel mengingat _mask_ terbaiknya sendiri (_personal best_) dan kawanan mengingat _mask_ terbaik global (_global best_). Kedua acuan memperbarui kecepatan partikel, lalu fungsi sigmoid mengubah kecepatan menjadi peluang bit berikutnya bernilai `1`.

Eksperimen keempat menggunakan Genetic Algorithm (GA) @yang1998ga. Populasi awal _mask_ acak berevolusi melalui seleksi turnamen terhadap kandidat ber-_fitness_ rendah, _crossover_ satu titik antara dua induk, serta mutasi balik bit. _Mask_ terbaik lintas generasi dipertahankan hingga anggaran evaluasi habis.

Eksperimen kelima adalah hibrida BPSO + SA. Tahap pertama menjalankan BPSO untuk eksplorasi global sebanyak 75 evaluasi _fitness_, kemudian meneruskan _mask_ terbaik BPSO beserta skor _fitness_-nya sebagai posisi awal dan solusi terbaik awal SA. Tahap SA lalu mengevaluasi 25 kandidat tetangga untuk penyempurnaan lokal. Apabila tahap SA tidak menemukan _fitness_ yang lebih rendah, hibrida mengembalikan _mask_ awal dari BPSO.

#figure(
  block(
    width: 100%,
    stroke: 0.7pt + black,
    inset: 7pt,
  )[
    #set align(left)
    #set par(first-line-indent: 0pt, justify: false, leading: 0.5em)
    #set text(size: 8.3pt)
    *Alur Hibrida BPSO + SA (1 _fold_ luar, 1 _classifier_)*
    #v(0.25em)
    + Inisialisasi populasi BPSO (56-bit); perbaiki _mask_ nol penuh.
    + Evaluasi hingga 75 kandidat _mask_ via 3 _fold_ dalam (@eq_fitness).
    + Ambil _mask_ _global best_ BPSO beserta skor _fitness_-nya.
    + Tetapkan _mask_ tersebut sebagai posisi awal dan _best_ SA.
    + Ulangi 25 kali: balik 1 bit, hitung _fitness_ 3 _fold_ dalam, terapkan aturan penerimaan $exp(-Delta / T)$, perbarui _best_, dan turunkan suhu $T$.
    + Kembalikan _mask_ terbaik dari kedua tahap untuk pelatihan ulang.
  ],
  caption: [Ringkasan prosedur dua tahap hibrida BPSO + SA pada anggaran total 100 evaluasi _fitness_.],
) <fig_bpso_sa>

== Classifier dan Rancangan Validasi

Dua model klasifikasi diuji secara terpisah pada kelima metode seleksi fitur tersebut, yakni KNN dengan $k = 5$ dan Random Forest (RF), sehingga menghasilkan 10 konfigurasi eksperimen. KNN memprediksi berdasarkan lima tetangga terdekat dan peka terhadap geometri ruang fitur, sedangkan RF menggabungkan prediksi banyak pohon keputusan dengan variasi sampel dan fitur. Pencarian subset fitur dijalankan terpisah untuk masing-masing _classifier_ agar _mask_ yang terpilih sesuai dengan karakteristik model pengujiannya.

Evaluasi memakai skema validasi silang bersarang terstratifikasi (_nested stratified cross-validation_). Pertama, Cell2Cell dibagi menjadi tiga _fold_ luar terstratifikasi; dua _fold_ dipakai sebagai data latih dan satu _fold_ sebagai data uji. Kedua, data latih dibagi lagi menjadi tiga _fold_ dalam terstratifikasi untuk menghitung nilai _fitness_ tiap kandidat _mask_. Ketiga, setelah 100 evaluasi _fitness_ selesai, _mask_ dengan _fitness_ terendah dipakai untuk melatih ulang _classifier_ pada seluruh data latih _fold_ luar, lalu diuji pada _fold_ uji. Seluruh siklus diulang pada ketiga _fold_ luar dan tiga _seed_ acak dengan pembagian _fold_ yang identik antar skenario.

= Rencana Evaluasi dan Analisis

Metrik yang dilaporkan mencakup F1 kelas _churn_ (rata-rata dan simpangan baku antar _seed_), _precision_, _recall_, ROC-AUC, rata-rata jumlah fitur asal terpilih, serta waktu komputasi dalam detik dari awal pencarian hingga pelatihan ulang selesai. Seluruh eksperimen dijalankan pada perangkat dan aturan pencatatan waktu yang sama.

#figure(
  table(
    columns: (1.15fr, 0.8fr, 0.72fr, 0.72fr, 0.78fr, 0.62fr, 0.68fr),
    align: (left, center, center, center, center, center, center),
    table.header([*Metode*], [*F1 #sym.plus.minus SD*], [*Prec.*], [*Rec.*], [*AUC*], [*Fitur*], [*Detik*]),
    [GWO biner], [-], [-], [-], [-], [-], [-],
    [SA], [-], [-], [-], [-], [-], [-],
    [BPSO], [-], [-], [-], [-], [-], [-],
    [GA], [-], [-], [-], [-], [-], [-],
    [BPSO + SA], [-], [-], [-], [-], [-], [-],
  ),
  caption: [Format tabel pelaporan hasil untuk masing-masing _classifier_ (KNN dan Random Forest). Tanda - menandakan skor uji belum tersedia.],
) <tab_hasil>

Pembahasan hasil nantinya diawali dengan membandingkan F1 kelas _churn_ kelima metode pada _classifier_ yang sama, lalu meninjau jumlah fitur yang dipangkas serta pergeseran _recall_ dan ROC-AUC. Perbandingan khusus dilakukan antara hibrida BPSO + SA terhadap BPSO tunggal dan SA tunggal untuk menilai apakah pembagian anggaran 75 dan 25 evaluasi memberi perbaikan nyata dibanding 100 evaluasi pada satu metode saja. Pola hasil antara KNN dan RF juga dibandingkan untuk melihat kepekaan masing-masing model terhadap reduksi fitur.

= Kesimpulan dan Keterbatasan

Rancangan ini membandingkan lima eksperimen seleksi fitur (GWO biner, SA, BPSO, GA, dan hibrida BPSO + SA) pada dua _classifier_ (KNN dan Random Forest) di dataset Cell2Cell, membentuk 10 konfigurasi uji dengan anggaran 100 evaluasi _fitness_ per _fold_ luar. Kesimpulan mengenai konfigurasi terbaik menunggu hasil eksekusi penuh pada data uji.

Keterbatasan utama rancangan ini terletak pada biaya komputasi pendekatan _wrapper_ karena setiap pemanggilan _fitness_ membutuhkan tiga pelatihan _classifier_ pada _fold_ dalam. Meskipun jumlah evaluasi disamakan, waktu eksekusi aktual antar _classifier_ dapat berbeda karena perbedaan kompleksitas pelatihan dan prediksi antara KNN dan RF. Selain itu, karena 51 kolom pada file sumber sudah terskala di rentang $[0, 1]$, interpretasi hasil terikat langsung pada versi dataset Cell2Cell yang diuji.

#bibliography("references.bib", style: "ieee", title: "Daftar Pustaka")
