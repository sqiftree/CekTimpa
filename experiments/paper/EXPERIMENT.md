# PRD: Eksperimen Ulang Paper CekTimpa (versi notebook)

Dokumen ini adalah instruksi untuk AI agent di VS Code (Claude Code) yang bekerja di repo `sqiftree/CekTimpa`, branch `experiment-paper`. Baca seluruh dokumen sebelum mengubah apa pun. Konteks paper ada di `docs/paper/main.tex` dan `docs/paper/catatan-paper-cektimpa.md` (salin ke sana kalau belum ada).

## 1. Latar belakang

Paper membandingkan empat metode deteksi copy-move pada dataset CoMoFoD: tiga fitur blok (A rerata sub-blok, GS Gaussian, DCT) dan SIFT sebagai pembanding. Eksperimen lama punya tiga masalah yang dikritik dosen:

1. Pembagian data terbalik (30% tuning, 70% uji). Harus 70% tuning, 30% uji.
2. Banyak parameter tidak punya dasar. Setiap nilai harus berasal dari literatur, dari tuning dengan rentang kandidat yang berasal dari literatur, atau dari alasan teknis yang tertulis.
3. Hasil tidak bisa dijelaskan. Setiap angka di paper harus bisa ditelusuri ke sel notebook yang menghasilkannya.

## 2. Tujuan dan batasan

Tujuan:
- Menjalankan ulang seluruh eksperimen dalam bentuk notebook `.ipynb` yang rapi, berurutan, dan bisa diulang.
- Menghasilkan semua tabel dan gambar yang dibutuhkan paper (bagian 8).
- Mencatat asal setiap parameter (bagian 5).

Batasan:
- Jangan mengubah algoritma di `src/` (detektor, fitur, pencocokan, pascapemrosesan). Kode itu dianggap benar dan sudah dijelaskan di Metodologi paper. Yang boleh diubah hanya lapisan eksperimen di `experiments/paper/`.
- Kalau ternyata perlu mengubah `src/`, berhenti dan tanyakan ke pengguna dulu, karena Metodologi paper harus ikut berubah.
- Jangan mengarang referensi. Hanya pakai sumber di bagian 6. Sumber baru boleh ditambahkan hanya kalau isinya sudah dibaca dari PDF atau halaman resminya, lalu dicatat di `catatan-paper-cektimpa.md` beserta kutipan dan halamannya.
- Jangan pernah memakai data uji untuk memilih parameter, membuat keputusan desain, atau mencoba ulang konfigurasi.

## 3. Dataset

Lokasi: `experiments/paper/data/`. Ada 200 set, tiap set punya empat berkas:

| Akhiran | Isi (verifikasi dulu, lihat langkah 0) |
|---|---|
| `_F` | citra palsu |
| `_O` | citra asli |
| `_B` | mask biner |
| `_M` | mask kedua |

Langkah 0 (wajib sebelum eksperimen, notebook `00_cek_data.ipynb`):
1. Cek ukuran semua citra. Catat apakah semuanya 512 × 512.
2. Cek isi `_B` dan `_M`: tampilkan 6 contoh berdampingan dengan `_F`, hitung luas masing-masing dan tumpang tindihnya. Tentukan mana yang memuat wilayah sumber dan wilayah salinan sekaligus. Detektor menandai kedua wilayah, jadi ground truth harus memuat keduanya. Kalau `_B` dan `_M` masing-masing hanya satu wilayah, pakai gabungannya (`--mask-mode union`).
3. Cari dokumentasi CoMoFoD (readme di folder dataset atau situs resminya) untuk pembagian kategori per nomor set: translasi, rotasi, skala, distorsi, kombinasi. Jangan menebak. Kalau tidak ketemu, tulis "tidak diketahui" dan lewati analisis per kategori.
4. Simpan hasil cek ke `experiments/paper/results/data_check.json` dan tulis ringkasannya di sel markdown.

## 4. Pembagian data

- Pembagian per set: `_F` dan `_O` dari set yang sama selalu masuk bagian yang sama.
- Diacak dengan seed 1000, lalu 70% (140 set) untuk penyetelan dan 30% (60 set) untuk uji. Ini sudah diimplementasikan di `split_by_source` dengan `tune_frac=0.7`.
- Referensi: Raschka 2018, §1.5 menyebut 70/30 sebagai pembagian holdout yang umum, dan data uji hanya dipakai sekali di akhir. Pendukung: Gholamy dkk. 2018, yang menyebut 20 sampai 30% data untuk pengujian memberi hasil terbaik secara empiris.
- Simpan daftar nomor set tiap bagian ke `results/split.json` supaya bisa diperiksa.

Istilah di paper: "data penyetelan" (berperan sebagai data latih, karena metode ini tidak punya bobot yang dilatih) dan "data uji".

## 5. Parameter: asal dan cara memilih

Prinsip: kalau literatur memberi nilai, rentang kandidat dibuat di sekitar nilai itu, lalu nilai terbaik dipilih di data penyetelan. Dengan begitu setiap nilai akhir punya dua dasar: rentangnya dari literatur, pilihannya dari data.

Catatan penting: nilai literatur hanya bisa diambil langsung kalau definisi dan skalanya sama dengan kode kita. Contoh: ambang jarak fitur Wandji (T1 = 0,014) dihitung pada skala fitur yang berbeda, jadi tidak bisa dipakai langsung.

### 5.1 Metode blok (A, GS, DCT)

| Parameter | Kode | Nilai literatur | Kandidat | Cara |
|---|---|---|---|---|
| Ukuran blok B | `block_size` | 16: Christlein, Tuba, Wandji; 8: Kaplan | {8, 16} | Disetel (tahap 1) |
| Langkah geser s | `stride` | 1: Christlein, Wandji | 1 | Tetap |
| Ambang suara T | `threshold_t` | Wandji: Ts = b + 2 (18 untuk b = 16) | {⌈(B+2)/2⌉, B+2, 2(B+2)}, yaitu {5, 10, 20} untuk B = 8 dan {9, 18, 36} untuk B = 16 | Disetel (tahap 1) |
| Jarak minimum d_min | `d_min` | Wandji: T2 = 2b; Christlein: 50 piksel (pada citra yang jauh lebih besar dari 512 × 512) | {2B, 50}, dicek terhadap pergeseran terkecil (5.3 butir 4) | Disetel (tahap 2) |
| Jumlah pembanding K | `window` | Wandji: Tn = b | B | Tetap, ikut Wandji |
| Ambang jarak fitur ε | `eps` | Tidak ada pada skala yang sama (ambang Wandji 0,014 memakai skala fitur lain) | dari analisis awal (5.3 butir 1), per fitur | Disetel (tahap 2) |
| Ambang simpangan baku τ_σ | `min_std` | Konsep dari Christlein (daerah datar memicu deteksi keliru), tanpa nilai | {0; persentil 10 dari analisis awal} | Disetel (tahap 2). 0 berarti filter mati, jadi sekaligus uji ablasi |
| Luas minimum A_min | `area_min` | Konsep dari Christlein, tanpa nilai | dari analisis awal (5.3 butir 3) | Tetap setelah analisis awal |
| Ukuran fitur J, κ, n | `g_sub`, `g_samples`, `n_coeffs` | Tidak ada | 4, 4, 16 | Tetap. Alasan: ketiga fitur sama-sama berdimensi 16, jadi satu ε berlaku adil |
| σ kernel GS | `gaussian_sigma` | Tidak ada | 1,0 | Tetap, ditulis sebagai keterbatasan |
| Pencocokan | `match_method` | lexsort: Wandji, Kaplan | lexsort | Tetap |

### 5.2 SIFT

| Parameter | Kode | Nilai literatur | Kandidat | Cara |
|---|---|---|---|---|
| Uji rasio r | `ratio_threshold` | Lowe: 0,8 | {0,6; 0,7; 0,8} | Disetel |
| Inlier minimum | `min_inliers` | Tidak ada | {4; 6; 10} | Disetel |
| d_min | `d_min` | Sama dengan metode blok | Ikut nilai terpilih metode blok | Tetap |
| 3 lapisan per oktaf, σ = 1,6 | bawaan OpenCV | Lowe | 3; 1,6 | Tetap |
| Ambang kontras, ambang tepi | `contrast_threshold`, `edge_threshold` | Bawaan OpenCV (cek dokumentasi resmi OpenCV untuk nilai pastinya) | 0,015; 8 | Tetap. Alasan: lebih longgar dari bawaan agar keypoint tetap muncul di daerah berkontras rendah, kelemahan SIFT menurut Christlein |

### 5.3 Analisis awal data penyetelan (notebook `01a_analisis_awal.ipynb`)

Untuk parameter yang nilai literaturnya tidak bisa dipakai langsung (skala atau definisinya berbeda), rentang kandidat ditentukan dari pengukuran sederhana pada data penyetelan. Semua pengukuran di bawah hanya memakai 140 set penyetelan, tidak boleh menyentuh data uji. Simpan hasilnya ke `results/analisis_awal.json` dan tampilkan histogramnya.

1. **ε (ambang jarak fitur).** Untuk B kandidat, ambil 2000 blok acak dari citra penyetelan yang lolos τ_σ. Ukur dua sebaran jarak fitur:
   - jarak "sama": blok yang sama dengan dua realisasi derau ringan independen (σ = 2 per kanal), yang mewakili blok sumber dan salinannya setelah sedikit gangguan;
   - jarak "beda": dua blok acak dari lokasi berbeda.

   ε harus lebih besar dari sebagian besar jarak "sama" tetapi lebih kecil dari hampir semua jarak "beda". Kandidat ε = persentil 50, 90, dan 99 dari jarak "sama", dibatasi tidak melebihi persentil 1 dari jarak "beda". Hitung per fitur, karena skala fiturnya berbeda.
2. **τ_σ (ambang simpangan baku).** Hitung sebaran σ_X semua blok pada citra penyetelan. Kandidat τ_σ = 0 (filter mati) dan persentil 10 sebaran tersebut, dibulatkan.
3. **T (ambang suara) dan A_min.** Dari mask ground truth citra palsu penyetelan, hitung luas komponen terkecil wilayah salinan, lalu sisi persegi setaranya L_min = √luas. Rumus L ≥ B − 1 + √T memberi batas atas T = (L_min − B + 1)², yaitu T terbesar yang masih bisa mendeteksi wilayah salinan terkecil. Kandidat T dari Wandji (bagian 5.1) yang melebihi batas ini tetap dites tetapi dicatat. A_min ditetapkan di bawah luas komponen ground truth terkecil, supaya wilayah salinan asli tidak terbuang oleh pascapemrosesan.
4. **d_min.** Hitung panjang vektor pergeseran antara wilayah sumber dan salinan dari mask ground truth penyetelan (jarak antarpusat dua komponen). d_min harus lebih kecil dari pergeseran terkecil, karena salinan yang bergeser kurang dari d_min tidak akan pernah terdeteksi (Christlein menyebut hal yang sama untuk nilai 50 piksel mereka). Kandidat {2B, 50} dari literatur yang melebihi pergeseran terkecil dicatat sebagai keterbatasan.

Di paper, setiap nilai dari analisis ini ditulis dengan dasar "ditentukan dari sebaran pada data penyetelan" beserta angkanya, misalnya "persentil 90 jarak fitur blok yang sama di bawah derau ringan".

### 5.4 Prosedur penyetelan (notebook `01_penyetelan.ipynb`)

- Data: seluruh 140 set penyetelan, citra palsu dan citra asli.
- Kriteria pemilihan: F1 piksel gabungan (pooled) di seluruh data penyetelan, yaitu TP, FP, dan FN dijumlahkan dari semua citra (termasuk citra asli, yang hanya bisa menyumbang FP), lalu F1 = 2TP / (2TP + FP + FN). Alasan: kriteria lama hanya memakai citra palsu, sehingga parameter paling longgar selalu menang dan FPR SIFT di run lama mencapai 45%. Dengan F1 gabungan, alarm palsu di citra asli ikut menurunkan skor tanpa perlu ambang FPR buatan.
- Laporkan juga F1 rerata per citra palsu dan FPR tingkat citra untuk setiap kandidat, supaya tabel penyetelan bisa dibahas.
- Tahap 1: grid penuh B × T untuk setiap metode blok (2 × 3 = 6 kombinasi per metode), plus grid r × min_inliers untuk SIFT (3 × 3 = 9).
- Tahap 2: dengan B dan T terpilih, setel d_min, ε, dan τ_σ satu per satu, berurutan dalam urutan itu.
- Aturan seri: pilih nilai yang lebih konservatif (T lebih besar, ε lebih kecil, inlier lebih banyak).
- Simpan konfigurasi akhir ke `results/best_config.json`, dan tabel lengkap semua kandidat ke `results/e2_tuning.csv`.
- Setelah `best_config.json` ditulis, jangan diubah lagi. Kalau terpaksa diubah, catat alasannya dan jalankan ulang semua skenario uji.

## 6. Referensi yang boleh dipakai

| Kunci | Sumber | Dipakai untuk |
|---|---|---|
| christlein | Christlein dkk. 2012, IEEE TIFS 7(6):1841-1854, https://ieeexplore.ieee.org/document/6301704 | pipeline, B = 16, s = 1, d_min = 50, metrik P/R/F1, tingkat derau (0,02-0,10 ternormalisasi) dan JPEG (100-20), ambang per fitur |
| wandji | Wandji dkk. 2013, arXiv:1308.5661 | s = 1, T2 = 2b, Ts = b + 2, Tn = b, lexsort |
| kaplan | Kaplan dkk. 2020, doi 10.17694/bajece.651435 | B = 8, lexsort, JPEG membuang frekuensi tinggi |
| tuba | Tuba dkk. 2017, WSEAS Trans. Signal Process. 13 | B = 16 |
| lowe | Lowe 2004, doi 10.1023/B:VISI.0000029664.99615.94 | SIFT, rasio 0,8, 3 lapisan, σ = 1,6 |
| amerini | Amerini dkk. 2011, doi 10.1109/TIFS.2011.2129512 | gagasan SIFT copy-move |
| muja | Muja & Lowe 2009, doi 10.5220/0001787803310340 | FLANN |
| fischler | Fischler & Bolles 1981, doi 10.1145/358669.358692 | RANSAC |
| tralic | Tralic dkk. 2013, ELMAR, https://ieeexplore.ieee.org/document/6658316 | CoMoFoD |
| raschka | Raschka 2018, arXiv:1811.12808 | pembagian 70/30, data uji dipakai sekali, varians data uji kecil |
| efron | Efron & Tibshirani 1993, doi 10.1007/978-1-4899-4541-9 | bootstrap |
| gonzalez | Gonzalez & Woods 2018, ed. ke-4 | Gaussian, median, morfologi |

## 7. Skenario uji (notebook `02_pengujian.ipynb`)

Semua memakai `best_config.json` dan hanya 60 set uji.

| Skenario | Data uji | Kondisi | Dasar tingkat |
|---|---|---|---|
| E1 citra bersih | 60 palsu + 60 asli | tanpa serangan | |
| E3 derau Gaussian | 60 palsu | σ = 2, 5, 10, 20 | Christlein: setara σ 5-26 pada skala 8-bit |
| E3 salt-and-pepper | 60 palsu | p = 0,01; 0,02; 0,05 | derau impuls, pasangan filter median (Gonzalez) |
| E3 blur Gaussian | 60 palsu | σ = 0,5; 1; 1,5; 2 | CoMoFoD memakai blur |
| E3 JPEG | 60 palsu | Q = 90, 70, 50, 30 | Christlein: 100-20 |
| E4 fotometrik | 60 palsu | gamma 0,7; 1,3; 1,6; ekualisasi histogram | perubahan fotometrik global |
| E5 prafilter | 60 palsu | (S&P 0,02 dan derau σ = 10) × (tanpa, median 3 × 3, Gaussian σ = 1) | |
| E6 sensitivitas fitur (baru) | blok dari citra asli data penyetelan | lihat di bawah | |

E6 adalah eksperimen kecil yang murah, untuk membuktikan penjelasan matematis kenapa A dan GS gagal kena derau:
1. Ambil 2000 blok acak berukuran B terpilih dari citra asli data penyetelan (bukan data uji), hanya blok yang lolos τ_σ.
2. Untuk setiap σ ∈ {1, 2, 5, 10}, buat dua salinan blok dengan realisasi derau independen, lalu hitung jarak fitur ‖f(X + n₁) − f(X + n₂)‖ untuk A, GS, dan DCT.
3. Plot median jarak (dengan rentang persentil 25-75) terhadap σ untuk tiap fitur, beri garis horizontal di ε terpilih.
4. Bandingkan dengan perkiraan teoretis: rasio jarak antarfitur seharusnya kira-kira A : GS : DCT = 1,6 : 0,9 : 0,4 per satuan σ untuk B = 8. Tulis di markdown apakah cocok atau tidak.

Catatan: derau ditambahkan per kanal RGB, lalu dirata-rata saat konversi keabuan, jadi σ efektif pada citra keabuan sekitar σ/√3. Hitung E6 di domain keabuan dengan σ efektif tersebut, dan tulis konversinya.

Untuk setiap skenario, simpan baris per citra per metode ke CSV di `results/`, dengan kolom: set, label, kategori, skenario, kondisi, tingkat, metode, TP, FP, FN, precision, recall, F1, terdeteksi, waktu_ms, PSNR.

## 8. Gambar dan tabel untuk paper (notebook `03_gambar_tabel.ipynb`)

Notebook ini hanya membaca CSV, tidak menjalankan detektor. Simpan semua gambar ke `experiments/paper/figures/` dalam format PDF (vektor, untuk LaTeX) dan PNG 300 dpi (untuk Word). Lebar gambar satu kolom IEEE 3,5 inci, dua kolom 7,16 inci. Font minimal 8 pt setelah diskalakan. Pakai palet yang aman untuk buta warna, dan bedakan metode dengan warna sekaligus bentuk penanda.

Gambar:
1. `fig_contoh_deteksi`: grid 3 baris × 6 kolom (citra palsu, ground truth, mask A, GS, DCT, SIFT) untuk tiga set uji: satu translasi yang berhasil, satu rotasi atau skala, satu kasus gagal. Pilih set secara jujur, lalu tulis kriteria pemilihannya di markdown.
2. `fig_penyetelan`: heatmap F1 gabungan B × T untuk A, GS, DCT (tiga panel), dan heatmap r × inlier untuk SIFT. Tandai sel terpilih.
3. `fig_e1`: diagram batang F1 rerata per metode dengan selang kepercayaan 95% bootstrap, plus TPR dan FPR.
4. `fig_e3`: empat panel garis (derau Gaussian, S&P, blur, JPEG), sumbu x tingkat serangan, sumbu y F1, pita CI 95%.
5. `fig_e4`: batang berkelompok untuk gamma dan ekualisasi histogram.
6. `fig_e5`: batang berkelompok, tanpa / median / Gaussian, untuk dua jenis derau.
7. `fig_e6`: jarak fitur terhadap σ dengan garis ε.
8. `fig_kategori` (kalau kategori diketahui): F1 per kategori transformasi per metode pada E1.

Tabel (simpan sebagai CSV dan sebagai potongan LaTeX `booktabs`):
1. `tab_parameter`: semua parameter, nilai akhir, dan dasar. Isinya untuk Tabel III paper.
2. `tab_e1`: precision, recall, F1 (dengan CI), IoU, TPR, FPR, median waktu per metode.
3. `tab_penyetelan`: kandidat terpilih per parameter beserta skornya.

Format angka di semua gambar dan tabel: koma desimal (0,51), karena paper berbahasa Indonesia.

## 9. Struktur folder setelah dirombak

```
experiments/paper/
  data/                    dataset CoMoFoD (tidak di-commit)
  lib/                     kode eksperimen yang dipanggil notebook
    bench_common.py        (pindahan, tetap dipakai)
    attacks.py
    runner.py              fungsi paralel per citra
  00_cek_data.ipynb
  01a_analisis_awal.ipynb
  01_penyetelan.ipynb
  02_pengujian.ipynb
  03_gambar_tabel.ipynb
  results/                 CSV, JSON, metadata
  figures/                 PDF dan PNG untuk paper
  README.md                urutan menjalankan notebook
```

Aturan notebook:
- Komputasi berat (paralel dengan `ProcessPoolExecutor`) ditaruh di `lib/runner.py`, karena multiprocessing di Jupyter butuh fungsi yang bisa diimpor. Notebook hanya memanggil dan menampilkan.
- Setiap notebook berawal dengan sel konfigurasi (path, seed, jumlah worker), dan berakhir dengan sel ringkasan markdown berisi angka utama.
- Hasil yang mahal disimpan ke CSV. Kalau CSV sudah ada, notebook memakai CSV itu dan tidak menghitung ulang, kecuali variabel `HITUNG_ULANG = True`.
- Simpan metadata run: versi Python, OpenCV, NumPy, CPU, jumlah worker, waktu mulai dan selesai.
- Hapus skrip lama yang sudah digantikan notebook, tapi jangan hapus hasil run lama. Pindahkan ke `results/arsip_30_70/`.
- Kode bersih, komentar hanya di bagian yang penting.

## 10. Anggaran waktu

Run lama makan sekitar 4 jam. Sebelum menjalankan penyetelan penuh:
1. Jalankan satu kondisi pada 5 citra untuk setiap metode, catat waktu per citra.
2. Hitung perkiraan total waktu untuk 01 dan 02, lalu tampilkan ke pengguna sebelum mulai.
3. Kalau perkiraan lebih dari 6 jam, tawarkan pengurangan ke pengguna: tahap 2 hanya untuk ε dan d_min, atau B hanya {8, 16} dengan T tiga nilai. Jangan mengurangi data uji.

## 11. Definisi selesai

- [ ] `data_check.json` ada, isi mask sudah dipastikan, kategori dicatat atau ditandai tidak diketahui.
- [ ] `split.json` berisi 140 set penyetelan dan 60 set uji, tanpa irisan.
- [ ] `analisis_awal.json` ada dan dipakai untuk rentang ε, τ_σ, T, A_min, d_min.
- [ ] `best_config.json` ditulis sebelum `02_pengujian.ipynb` dijalankan, dengan stempel waktu yang membuktikan urutannya.
- [ ] Semua CSV hasil, gambar (PDF dan PNG), dan tabel ada.
- [ ] `tab_parameter` punya kolom dasar untuk setiap parameter, dan tidak ada yang kosong.
- [ ] Setiap notebook bisa dijalankan ulang dari awal tanpa error (Restart and Run All).
- [ ] `results/RINGKASAN.md` berisi angka utama, nilai terpilih, temuan E6, dan daftar keterbatasan, untuk dipakai menulis Bagian V paper.

## 12. Yang harus ditanyakan ke pengguna, bukan diputuskan sendiri

- Mengubah apa pun di `src/`.
- Mengurangi skenario atau data karena waktu.
- Hasil cek mask yang ambigu.
- Menambah referensi baru.