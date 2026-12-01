## Catatan temuan (ditulis setelah membaca hasil, bukan dihitung otomatis)

**E1 citra bersih.** SIFT unggul jelas: F1 rerata citra palsu 0,45 [0,36; 0,55] dibanding A 0,24, GS 0,27, DCT 0,22.
CI ketiga metode blok saling tumpang tindih, jadi urutan GS > A > DCT tidak bisa diklaim berbeda bermakna dengan
60 set uji. SIFT juga paling banyak alarm palsu pada citra asli (FPR citra 0,27 vs 0,12/0,12/0,17).
Pada data penyetelan pola ini sama (F1 gabungan SIFT 0,69 vs 0,36–0,45), jadi hasil uji konsisten dengan penyetelan.

**Per kategori.** Metode blok hanya kuat pada translasi (F1 0,65–0,67, SIFT 0,25), turun tajam pada rotasi (0,14–0,16)
dan hampir nol pada skala (0,00–0,03). SIFT stabil di 0,40–0,58 pada rotasi, skala, distorsi, kombinasi. Ini sesuai
sifat fitur: A, GS, DCT dihitung pada grid blok tegak dan tidak invarian rotasi/skala. n per kategori kecil (9–15 set),
CI lebar (lihat `fig_kategori`).

**E3 serangan.** Metode blok runtuh cepat terhadap derau aditif: derau Gaussian σ = 5 sudah membuat F1 ≤ 0,04, dan
JPEG Q ≤ 70 membuat F1 ≤ 0,01. Salt-and-pepper p = 0,01 masih memberi A/GS ≈ 0,16–0,19 tetapi DCT 0,03.
Sebaliknya, blur Gaussian tidak merusak metode blok (F1 0,19–0,29, sedikit naik untuk A/GS) karena blur meredam derau
dan menyamakan blok yang hampir identik; SIFT justru turun pada blur σ = 2 (0,13) karena keypoint hilang.
SIFT lebih tahan derau dan JPEG (derau σ = 10: 0,28; JPEG Q = 30: 0,22).

**E4 fotometrik.** Gamma 0,7–1,6 hampir tidak mengubah F1 metode mana pun (perubahan ≤ 0,04, di dalam CI).
Ekualisasi histogram menurunkan SIFT (0,45 → 0,30), metode blok hampir tetap.

**E5 prafilter.** Median 3 × 3 memulihkan sebagian kinerja terhadap salt-and-pepper p = 0,02
(A 0,09 → 0,20, GS 0,11 → 0,21, DCT 0,00 → 0,14, SIFT 0,08 → 0,38). Gaussian σ = 1 tidak cocok untuk salt-and-pepper
(metode blok tetap ≈ 0). Untuk derau Gaussian σ = 10 tidak ada prafilter yang memulihkan metode blok (F1 ≤ 0,01);
SIFT naik 0,26 → 0,39 dengan Gaussian σ = 1. Baris "tanpa prafilter" E5 sedikit berbeda dari E3 pada tingkat yang
sama (mis. SIFT derau σ = 10: 0,26 vs 0,28) karena benih derau bergantung pada indeks kondisi; selisihnya di dalam CI.

**E6 sensitivitas.** Jarak median per satuan σ RGB pada B = 8: A 1,60, GS 1,09, DCT 0,40. Nilai A dan DCT cocok
dengan perkiraan EXPERIMENT.md (1,6 dan 0,4); **GS tidak cocok** (1,09, bukan 0,9). Nilai teoretis RMS
√2·σ_eff·‖W‖_F memberi 1,12 untuk GS, jadi angka empiris benar untuk implementasi `src/` (fitur "B", σ Gaussian 1,0,
g_sub = 4, g_samples = 4); perkiraan 0,9 di PRD tampaknya berasal dari parameter lain. Mohon cek sumber angka 0,9 sebelum
dipakai di naskah. Pada B = 16 urutan berubah: GS 1,10 > A 0,80 > DCT 0,20. ε terpilih kira-kira setara dengan jarak
pada σ RGB ≈ 3 (A), ≈ 3,3 (GS), ≈ 3 (DCT B = 16), jadi derau σ ≥ 5 hampir pasti mendorong pasangan blok asli
melewati ε. Ini menjelaskan keruntuhan metode blok di E3 untuk σ ≥ 5.

**Waktu.** Median waktu per citra: SIFT 293 ms, A 4,1 s, GS 6,3 s, DCT 7,5 s. Diukur dengan 8 proses paralel
di i5-12450HX, jadi nilai absolut lebih lambat dari run tunggal; perbandingan relatif tetap sah karena semua metode
diukur pada kondisi yang sama dalam satu job per citra.

## Keterbatasan yang perlu disebut di naskah

1. **d_min = 50 lebih besar dari pergeseran terkecil di data penyetelan (28,2 px, set 036).** Pemalsuan dengan
   pergeseran < 50 px tidak bisa terdeteksi oleh konfigurasi terpilih. d_min = 50 tetap dipilih karena F1 gabungan
   lebih tinggi (FPR A 0,136 → 0,036).
2. **DCT memakai B = 16, T = 9, padahal batas atas T untuk komponen terkecil (320 px) pada B = 16 adalah 8,3.**
   Komponen ground truth sekecil itu secara teoretis tidak bisa mengumpulkan T suara. Selisih F1 gabungan DCT B16/T9 vs
   B8/T20 sangat kecil (0,346 vs 0,343), jadi pilihan B untuk DCT praktis seri.
3. **Beberapa nilai terpilih ada di tepi rentang kandidat:** ε = persentil 99 (terbesar) untuk ketiga metode blok,
   T = 2(B+2) (terbesar) untuk A dan GS, d_min = 50 (terbesar), SIFT r = 0,6 (terkecil) dan inlier = 10 (terbesar).
   Optimum sebenarnya mungkin di luar rentang. Rentang kandidat mengikuti EXPERIMENT.md dan tidak diperluas memakai data uji.
4. **σ Gaussian GS (1,0), g_sub, g_samples, n_coeffs DCT, stride, shift_tol, dan parameter SIFT (contrast 0,015,
   edge 8, 3 layer, σ 1,6) tidak disetel**; nilainya bawaan `src/`. Nilai contrast/edge SIFT di `src/` berbeda dari
   bawaan OpenCV (0,04 dan 10).
5. **n kecil per kategori** (9–15 set uji), CI bootstrap lebar.
6. **Jalur cepat penyetelan.** Penyetelan memakai implementasi tervektorisasi yang diverifikasi identik per piksel
   dengan `detect_copymove_block` (lihat 01_penyetelan). Pengujian memakai detektor `src/` asli.
7. **Kategori dari `readme.txt` resmi CoMoFoD** (translasi 001–040, rotasi 041–080, skala 081–120, distorsi 121–159,
   kombinasi 160–200). Kalau naskah mengutip rentang lain dari situs web, sesuaikan.
8. **Ground truth `_B`** memuat sumber dan salinan; set 099 punya `_B` tidak biner (antialias), dibinerkan pada 128.

## Hal yang perlu kamu putuskan / cek

- Berkas `docs/paper/main.tex` dan `catatan-paper-cektimpa.md` yang dirujuk EXPERIMENT.md tidak ada di repo,
  jadi penanda biru Bab IV belum bisa saya cocokkan langsung.
- Angka perkiraan GS 0,9 di EXPERIMENT.md (lihat E6).
- Tidak ada perubahan pada `src/`, tidak ada skenario atau data yang dipotong, tidak ada referensi baru.
