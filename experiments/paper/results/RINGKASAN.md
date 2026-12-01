# Ringkasan eksperimen ulang (70/30)

Dibuat otomatis oleh `03_gambar_tabel.ipynb` dari CSV/JSON di `results/`. Angka memakai koma desimal.

## Data dan pembagian
- CoMoFoD small, 200 set 512 × 512, identik dengan arsip resmi. Ground truth: mask `_B` (_B biner dan memuat wilayah sumber dan salinan sekaligus; _M adalah piksel citra palsu di dalam _B (colored mask), selalu subset _B, sehingga union = _B.)
- Pembagian per set, seed 1000: 140 set penyetelan, 60 set uji.
- Kategori dari `readme.txt` resmi: translasi 001-040 (40 set), rotasi 041-080 (40 set), skala 081-120 (40 set), distorsi 121-159 (39 set), kombinasi 160-200 (41 set).
- Kategori di data uji: distorsi 15, kombinasi 12, rotasi 14, skala 10, translasi 9.

## Analisis awal (data penyetelan)
- τ_σ persentil 10: B = 8 → 2,8, B = 16 → 3,9.
- Komponen ground truth terkecil 320 px (L_min = 17,89); batas atas T: B = 8 → 118,6, B = 16 → 8,3. Kandidat T yang melebihi batas: {'8': [], '16': [9, 18, 36]}.
- A_min = 300 px.
- Pergeseran sumber–salinan terkecil 28,2 px (persentil 5: 51,4, median 198,8). Kandidat d_min yang melebihinya: B = 8 → [50], B = 16 → [32, 50].
- Kandidat ε (persentil 50/90/99 jarak blok sama, derau σ = 2):
| fitur_B | kandidat | beda_p1 |
|---|---|---|
| A_B8 | 3,300; 4,090; 4,710 | 44,10 |
| GS_B8 | 2,230; 2,950; 3,570 | 34,76 |
| DCT_B8 | 0,824; 1,030; 1,190 | 4,75 |
| A_B16 | 1,670; 2,060; 2,430 | 48,54 |
| GS_B16 | 2,280; 2,850; 3,350 | 57,87 |
| DCT_B16 | 0,416; 0,512; 0,598 | 5,86 |

## Konfigurasi terpilih (`best_config.json`, ditulis 2026-12-01T01:14:28+07:00)
| Metode | block_size | threshold_t | d_min | eps | min_std | area_min | ratio_threshold | min_inliers |
|---|---|---|---|---|---|---|---|---|
| A | 8 | 20 | 50 | 4,71 | 2,8 | 300 | – | – |
| GS | 8 | 20 | 50 | 3,57 | 2,8 | 300 | – | – |
| DCT | 16 | 9 | 50 | 0,598 | 3,9 | 300 | – | – |
| SIFT | – | – | 50 | – | – | 300 | 0,6 | 10 |

## Penyetelan
| Metode | Tahap | Kandidat | Terpilih | F1_gabungan | F1_rerata_palsu | FPR_citra | F1g_min | F1g_maks |
|---|---|---|---|---|---|---|---|---|
| A | B × T | (8, 5), (8, 10), (8, 20), (16, 9), (16, 18), (16, 36) | (8, 20) | 0,398 | 0,300 | 0,136 | 0,336 | 0,398 |
| A | d_min | 16; 50 | 50 | 0,409 | 0,287 | 0,036 | 0,398 | 0,409 |
| A | ε | 3,300; 4,090; 4,710 | 4,710 | 0,426 | 0,299 | 0,086 | 0,365 | 0,426 |
| A | τ_σ | 0,000; 2,800 | 2,800 | 0,426 | 0,299 | 0,086 | 0,262 | 0,426 |
| GS | B × T | (8, 5), (8, 10), (8, 20), (16, 9), (16, 18), (16, 36) | (8, 20) | 0,389 | 0,297 | 0,229 | 0,335 | 0,389 |
| GS | d_min | 16; 50 | 50 | 0,419 | 0,293 | 0,086 | 0,389 | 0,419 |
| GS | ε | 2,230; 2,950; 3,570 | 3,570 | 0,451 | 0,315 | 0,093 | 0,371 | 0,451 |
| GS | τ_σ | 0,000; 2,800 | 2,800 | 0,451 | 0,315 | 0,093 | 0,260 | 0,451 |
| DCT | B × T | (8, 5), (8, 10), (8, 20), (16, 9), (16, 18), (16, 36) | (16, 9) | 0,346 | 0,229 | 0,200 | 0,315 | 0,346 |
| DCT | d_min | 32; 50 | 50 | 0,347 | 0,225 | 0,107 | 0,346 | 0,347 |
| DCT | ε | 0,416; 0,512; 0,598 | 0,598 | 0,359 | 0,239 | 0,164 | 0,332 | 0,359 |
| DCT | τ_σ | 0,000; 3,900 | 3,900 | 0,359 | 0,239 | 0,164 | 0,202 | 0,359 |
| SIFT | r × inlier | {0,6; 0,7; 0,8} × {4, 6, 10} | (0,6, 10) | 0,686 | 0,452 | 0,214 | 0,525 | 0,686 |

## E1 citra bersih (60 palsu + 60 asli)
| Metode | Precision | Recall | F1 [CI 95%] | IoU | TPR | FPR | F1 gabungan | Waktu median (ms) |
|---|---|---|---|---|---|---|---|---|
| A | 0,37 | 0,20 | 0,24 [0,15; 0,33] | 0,20 | 0,48 | 0,12 | 0,37 | 4.146 |
| GS | 0,39 | 0,23 | 0,27 [0,18; 0,36] | 0,22 | 0,52 | 0,12 | 0,40 | 6.314 |
| DCT | 0,28 | 0,21 | 0,22 [0,14; 0,31] | 0,18 | 0,42 | 0,17 | 0,38 | 7.500 |
| SIFT | 0,49 | 0,47 | 0,45 [0,36; 0,55] | 0,37 | 0,77 | 0,27 | 0,52 | 293 |

## E1 per kategori (F1 rerata)
| kategori | A | GS | DCT | SIFT |
|---|---|---|---|---|
| translasi | 0,67 | 0,66 | 0,65 | 0,25 |
| rotasi | 0,14 | 0,15 | 0,16 | 0,44 |
| skala | 0,00 | 0,03 | 0,00 | 0,40 |
| distorsi | 0,35 | 0,42 | 0,30 | 0,58 |
| kombinasi | 0,08 | 0,10 | 0,05 | 0,50 |

## E3–E5 (F1 rerata citra palsu)
| skenario | kondisi | tingkat | A | GS | DCT | SIFT |
|---|---|---|---|---|---|---|
| e3 | blur_gaussian | 0,5 | 0,26 | 0,27 | 0,20 | 0,43 |
| e3 | blur_gaussian | 1 | 0,27 | 0,28 | 0,20 | 0,44 |
| e3 | blur_gaussian | 1,5 | 0,29 | 0,29 | 0,21 | 0,35 |
| e3 | blur_gaussian | 2 | 0,29 | 0,29 | 0,19 | 0,13 |
| e3 | derau_gaussian | 2 | 0,17 | 0,20 | 0,20 | 0,44 |
| e3 | derau_gaussian | 5 | 0,00 | 0,01 | 0,04 | 0,36 |
| e3 | derau_gaussian | 10 | 0,00 | 0,00 | 0,00 | 0,28 |
| e3 | derau_gaussian | 20 | 0,00 | 0,00 | 0,00 | 0,07 |
| e3 | jpeg | 30 | 0,00 | 0,00 | 0,00 | 0,22 |
| e3 | jpeg | 50 | 0,01 | 0,01 | 0,01 | 0,30 |
| e3 | jpeg | 70 | 0,00 | 0,01 | 0,01 | 0,30 |
| e3 | jpeg | 90 | 0,06 | 0,12 | 0,12 | 0,41 |
| e3 | salt_pepper | 0,01 | 0,16 | 0,19 | 0,03 | 0,23 |
| e3 | salt_pepper | 0,02 | 0,09 | 0,10 | 0,00 | 0,08 |
| e3 | salt_pepper | 0,05 | 0,01 | 0,01 | 0,00 | 0,04 |
| e4 | ekualisasi_histogram | 1 | 0,25 | 0,26 | 0,19 | 0,30 |
| e4 | gamma | 0,7 | 0,24 | 0,25 | 0,21 | 0,44 |
| e4 | gamma | 1,3 | 0,26 | 0,27 | 0,20 | 0,41 |
| e4 | gamma | 1,6 | 0,25 | 0,26 | 0,23 | 0,45 |
| e5 | derau_gaussian+gaussian | 10 | 0,00 | 0,01 | 0,00 | 0,39 |
| e5 | derau_gaussian+median | 10 | 0,00 | 0,00 | 0,00 | 0,29 |
| e5 | derau_gaussian+tanpa | 10 | 0,00 | 0,00 | 0,00 | 0,26 |
| e5 | salt_pepper+gaussian | 0,02 | 0,02 | 0,02 | 0,00 | 0,16 |
| e5 | salt_pepper+median | 0,02 | 0,20 | 0,21 | 0,14 | 0,38 |
| e5 | salt_pepper+tanpa | 0,02 | 0,09 | 0,11 | 0,00 | 0,08 |

## E6 sensitivitas fitur (jarak median per satuan σ RGB; teori = RMS √2·σ_eff·‖W‖_F per σ)
| B | emp A | emp DCT | emp GS | teori_ps A | teori_ps DCT | teori_ps GS |
|---|---|---|---|---|---|---|
| 8 | 1,604 | 0,399 | 1,092 | 1,633 | 0,408 | 1,124 |
| 16 | 0,799 | 0,2 | 1,097 | 0,816 | 0,204 | 1,122 |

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

