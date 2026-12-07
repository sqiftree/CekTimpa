# Laporan refactor `src/`

Refactor kerapian `src/` sesuai `REFACTOR.md`, di branch `refactor/overhaul` (dibuat dari `94e8288`, sama
dengan `origin/main`). Branch ini belum di-merge. Semua keluaran `src/` identik bit demi bit dengan
sebelum refactor (uji emas). Satu perbaikan non-algoritmik (impor `numpy` yang hilang di
`src/attacks`) dilakukan setelah disetujui pengguna.

## Status

| Bagian `REFACTOR.md` | Status |
|---|---|
| Uji emas, di-commit sebelum refactor | Selesai (`86783cb`) |
| Konfigurasi ruff, `ruff format`, `ruff check` | Selesai; seluruh `src/` lolos |
| Refactor per modul, `pytest` lolos setelah tiap modul | Selesai |
| Docstring bahasa Indonesia, type hint fungsi publik | Selesai. Atas permintaan pengguna, docstring dipangkas menjadi satu baris (tanpa paragraf dan Args/Returns) |
| Rujukan literatur dan persamaan paper di docstring | Selesai, sebagai baris `Rujukan:` berisi label `\label{eq:...}`/`sec:...` dari `docs/paper/main.tex` dan literatur |
| `README.md`, `docs/PARAMETER.md`, `docs/APLIKASI.md`, arsip README lama | Selesai |
| `docs/PETA-PAPER-KODE.md` | Selesai: bagian, nomor dan label persamaan dari `main.tex` |
| Perbandingan 5 citra uji dengan `e1.csv` | Selesai; lihat bagian di bawah |

## Daftar commit

| Commit | Isi |
|---|---|
| `86783cb` | Uji emas (`tests/golden/`, `tests/test_golden.py`), dibuat dari kode sebelum refactor |
| `b8da59e` | `src/attacks`: tambah `import numpy as np` yang hilang (disetujui pengguna) |
| `4936fed` | `pyproject.toml`: konfigurasi ruff dan pytest; `ruff`, `pytest-xdist` di `requirements.txt` |
| `5fc9335` | `metrics` |
| `77ef259` | `preprocessing` |
| `1807d83` | `blocks` |
| `b7b8382` | `features` |
| `daff185` | `matching` |
| `5f3a49c` | `postprocess` |
| `2664d4b` | `geometric` |
| `44f4232` | `detectors` |
| `8edc9ca` | `utils`, `attacks`, `forgery_generator`, `documentation`, paket `src` |
| `8ace8c7` | Rujukan literatur parameter di docstring |
| `b63c6b9` | README, `docs/PARAMETER.md`, `docs/PETA-PAPER-KODE.md`, `docs/APLIKASI.md`, arsip |
| `228966e` | Docstring dipangkas menjadi satu baris + baris `Rujukan:` (label paper dan literatur); komentar diringkas |

## Perubahan per modul

Di semua modul: docstring satu baris dalam bahasa Indonesia, ditambah baris `Rujukan:` bila fungsi
mengikuti persamaan paper atau literatur; type hint; format `ruff format`; impor diurutkan; komentar
hanya untuk alasan yang tidak terlihat dari kode. Nama dan tanda
tangan fungsi publik, nilai bawaan argumen, dan pesan error tidak diubah.

- **metrics**: hanya dokumentasi dan nama variabel lokal (`m` → `metrics`).
- **preprocessing**: dokumentasi. `bilateral_detail`: cabang `else` yang tidak pernah jalan dibuang
  (lihat temuan 3).
- **blocks**: `extract_blocks` dipecah menjadi `_block_coords`, `_min_gradient_2d`, dan `_empty_blocks`.
  Cabang `n_blocks == 0` dibuang karena tidak pernah tercapai.
- **features**: `feature_dct` mendapat pembantu `_zigzag_order()`; `feature_b_local` menghitung indeks
  `np.ix_` sekali di luar loop. Docstring fitur H salah menyebut "Fitur E", sudah diperbaiki.
- **matching**: `select_winners` memakai satu kamus, bukan dua kamus (`groups`, `pairs_by_key`) yang
  selalu berisi hal yang sama. `collinear`: dua pemeriksaan yang tidak pernah tercapai dibuang.
  Ditambah komentar alasan normalisasi arah vektor pergeseran dan alasan membalik kunci `np.lexsort`.
- **postprocess**: `build_detection_mask` dipecah per tahap; `remove_small_components` menjadi fungsi
  publik baru yang juga dipakai mask SIFT.
- **geometric**: `verify_geometric_pairs` dipecah (`_orient_pairs`, `_has_plausible_area`,
  `_is_spread_out`); pemilihan estimator dipindah keluar loop.
- **detectors**: `detect_copymove_block` dipecah (`_read_config` → `_BlockConfig`,
  `_detect_keypoint_mode`, `_empty_result`); `detect_copymove_sift` dipecah (`_read_config`,
  `_ratio_test`, `_match_and_verify`). Validasi citra bersama dipindah ke `base._as_rgb_uint8`. Komentar
  baru menjelaskan bahwa FLANN memakai RNG global OpenCV.
- **utils, attacks, forgery_generator, documentation**: dokumentasi dan format. `src/attacks/paper/`
  ditandai sebagai salinan lama yang tidak diimpor.

## Uji emas

`tests/golden/make_golden.py` dijalankan sekali pada commit `94e8288` (sebelum refactor). Berkas acuan
ada di `tests/golden/data/` (4,2 MB), dan `tests/test_golden.py` membandingkannya dengan
`np.array_equal` serta mencocokkan dtype. Cakupannya:

- 10 set penyetelan (`split.json["penyetelan"][::14]`: 001, 018, 036, 055, 079, 098, 118, 136, 162,
  181), citra palsu dan asli, × A, GS, DCT, SIFT dengan `best_config.json`. Yang disimpan: mask,
  garis tepi, keputusan palsu/asli, pasangan, vektor pergeseran, jumlah pasangan kandidat (blok:
  keluaran `lexsort.find_candidates`; SIFT: `n_candidates`), vektor fitur 100 blok pertama, metadata,
  metrik piksel, serta sidik SHA-256 untuk overlay dan gambar tiap tahap SIFT.
- 2 citra sintetis 160 × 160 dan 128 × 176 ber-seed tetap, agar uji jalan tanpa dataset.
- Serangan `experiments/paper/lib/attacks.py` pada citra RGB dan keabuan tetap. `src/attacks` dibanding
  dengan acuan yang sama.
- Metrik `src/metrics` pada masukan tetap.
- Semua fungsi publik `src/` (termasuk modul yang tidak dipakai paper) pada masukan sintetis kecil:
  639 kunci di `units.npz`.

SIFT dan RANSAC dijalankan setelah `cv2.setRNGSeed(0)` (lihat temuan 1). Hasil `pytest` terakhir
(`pytest -n 6 -v`, Python 3.12.13, NumPy 2.5.4, OpenCV 5.0.0):

```text
PASSED tests/test_golden.py::test_golden_comofod[comofod_001_F]
PASSED tests/test_golden.py::test_golden_comofod[comofod_001_O]
PASSED tests/test_golden.py::test_golden_comofod[comofod_018_F]
PASSED tests/test_golden.py::test_golden_comofod[comofod_018_O]
PASSED tests/test_golden.py::test_golden_comofod[comofod_036_F]
PASSED tests/test_golden.py::test_golden_comofod[comofod_036_O]
PASSED tests/test_golden.py::test_golden_comofod[comofod_055_F]
PASSED tests/test_golden.py::test_golden_comofod[comofod_055_O]
PASSED tests/test_golden.py::test_golden_comofod[comofod_079_F]
PASSED tests/test_golden.py::test_golden_comofod[comofod_079_O]
PASSED tests/test_golden.py::test_golden_comofod[comofod_098_F]
PASSED tests/test_golden.py::test_golden_comofod[comofod_098_O]
PASSED tests/test_golden.py::test_golden_comofod[comofod_118_F]
PASSED tests/test_golden.py::test_golden_comofod[comofod_118_O]
PASSED tests/test_golden.py::test_golden_comofod[comofod_136_F]
PASSED tests/test_golden.py::test_golden_comofod[comofod_136_O]
PASSED tests/test_golden.py::test_golden_comofod[comofod_162_F]
PASSED tests/test_golden.py::test_golden_comofod[comofod_162_O]
PASSED tests/test_golden.py::test_golden_comofod[comofod_181_F]
PASSED tests/test_golden.py::test_golden_comofod[comofod_181_O]
PASSED tests/test_golden.py::test_golden_units[attacks]
PASSED tests/test_golden.py::test_golden_units[metrics]
PASSED tests/test_golden.py::test_golden_units[synthetic]
PASSED tests/test_golden.py::test_golden_units[units]
PASSED tests/test_golden.py::test_src_attacks_match_paper_attacks
SKIPPED tests/test_bilateral_detection.py::test_detector_coverage_dataset
================== 98 passed, 1 skipped in 169.83s (0:02:49) ===================
```

Uji yang dilewati membutuhkan `dataset/OneDrive_2_10-25-2026/10t.tif` (COVERAGE) dan juga dilewati
sebelum refactor. `ruff format --check src` dan `ruff check src`: lolos.

Sebelum refactor, `pytest` gagal mengoleksi `tests/test_modular_imports.py` dan gagal pada
`tests/test_metrics.py::test_alternate_attacks_are_reproducible_and_preserve_rgb` karena `import
src.attacks` gagal (NameError `np`). Keduanya lolos setelah commit `b8da59e`.

## Perbandingan 5 citra uji dengan `e1.csv`

`02_pengujian.ipynb` tidak punya sel uji cepat, jadi saya memakai `tests/golden/cek_e1.py`. Skrip itu
memanggil `runner.test_job` (fungsi yang sama dengan sel E1 notebook) untuk 5 set uji pertama (009,
014, 015, 020, 023), citra palsu dan asli, keempat metode, lalu membandingkan semua kolom
`TEST_FIELDS` kecuali `waktu_ms`.

| | Sebelum refactor | Sesudah refactor |
|---|---|---|
| Baris dibandingkan | 40 | 40 |
| Identik dengan `e1.csv` | 39 | 39 |
| Berbeda | `023` palsu, SIFT | `023` palsu, SIFT (nilai sama persis dengan sebelum refactor) |

Baris yang berbeda:

```text
023 label=1 SIFT BEDA {'FP': ('3436', '3476'), 'precision': ('0.485321', '0.48243'), 'F1': ('0.493902', '0.492401')}
```

Selisih ini sudah ada sebelum refactor dan disebabkan temuan 1: hasil SIFT bergantung pada keadaan RNG
OpenCV di proses worker saat `e1.csv` dibuat. Keluaran sebelum dan sesudah refactor identik.

## Temuan yang tidak diubah

Tidak ada yang diperbaiki di bagian ini; semuanya menunggu keputusan pengguna.

### Dugaan masalah

1. **SIFT tidak deterministik di dalam satu proses.** `cv2.FlannBasedMatcher` dengan KD-tree acak
   memakai RNG global OpenCV, jadi memanggil `detect_copymove_sift` dua kali pada citra yang sama dalam
   satu proses bisa memberi hasil berbeda. Contoh pada 023_F: mask 6777, 7061, lalu 6070 piksel pada tiga
   panggilan berturut-turut. Proses baru selalu mulai dari keadaan yang sama (setara
   `cv2.setRNGSeed(0)`). Akibatnya angka SIFT di `e1.csv`, `e3.csv`, `e4.csv`, `e5.csv`, dan
   `e2_tuning.csv` bergantung pada urutan job di tiap worker `ProcessPoolExecutor`, dan tidak bisa
   direproduksi persis per baris. Usulan perbaikan di lapisan eksperimen: panggil
   `cv2.setRNGSeed(<seed per job>)` di `runner.test_job`/`tune_sift_job` sebelum deteksi. Ini mengubah
   angka SIFT sedikit dan butuh run ulang 01 dan 02.
2. **Filter jarak spasial SIFT terjadi sebelum uji rasio.** Di `_ratio_test`, tetangga yang lebih
   dekat dari `max(d_min, 1)` dibuang dulu, baru uji rasio dihitung pada dua tetangga terdekat yang
   tersisa. Akibatnya `n_candidates` selalu sama dengan `n_spatial`, dan gambar langkah 2 dan 3 di
   aplikasi selalu sama. Bila Bab III menulis filter spasial sebagai langkah setelah uji rasio,
   deskripsinya berbeda dari kode.
3. **`compute_bilateral_multiscale_detail` (tidak dipakai paper):** `bf1` sudah `float32`, sehingga
   syarat `bf1.astype(np.uint8) if bf1.dtype != np.uint8 else bf1` selalu memotong `bf1` ke `uint8`
   sebelum tingkat kedua. Kemungkinan maksudnya tingkat kedua bekerja pada `float32`.
4. **Konversi keabuan memotong, bukan membulatkan.** `to_intensity_grayscale` dan
   `to_luminance_grayscale` memakai `astype(np.uint8)` (pemotongan ke bawah). SIFT memakai
   `cv2.cvtColor(RGB2GRAY)` (BT.601 versi OpenCV dengan pembulatan), sedangkan metode blok memakai
   rerata intensitas. Perlu dicek bahwa Bab III menulis keduanya seperti itu.
5. **Prafilter E5 diterapkan pada citra RGB** oleh `experiments/paper/lib/bench_common.apply_prefilter`
   sebelum detektor, bukan lewat parameter `prefilter` di `src/` (yang bekerja pada citra keabuan).
   Operasinya sama (median 3 × 3, Gaussian σ = 1), tetapi urutannya terhadap konversi keabuan berbeda.
   Perlu dicek terhadap deskripsi E5 di paper.
6. **Validasi yang longgar.** `to_grayscale(method=...)` memakai luminans untuk nilai apa pun selain
   `"intensity"`; `apply_prefilter` mengembalikan citra apa adanya untuk `filter_type` yang tidak
   dikenal; `match_features` menaikkan `q_step` di bawah 1e-4 ke 1e-4 tanpa peringatan.
   `detect_copymove_block` sendiri sudah memvalidasi `prefilter`.
7. **Nilai bawaan argumen berbeda dari konfigurasi paper** (misalnya `detect_copymove_block`:
   `match_method="kdtree"`, `block_size=16`, `stride=2`; `detect_copymove_sift`: `ratio_threshold=0.75`,
   `min_inliers=6`). Lihat tabel di `docs/PARAMETER.md`. Tidak diubah karena perlu persetujuan.
8. **`_detect_keypoints_conventional` (mode KP)** menerima argumen `shift_tol` yang tidak dipakai.
9. **Dua implementasi urutan zigzag** (`feature_dct._zigzag_order` dan
   `feature_dct_bilateral.get_zigzag_indices`). Sudah dicek menghasilkan urutan yang sama untuk B = 1
   sampai 32, jadi bisa disatukan tanpa mengubah hasil.
10. **Syarat RANSAC yang tidak disebut paper.** `_is_spread_out()` juga menolak model yang inliernya
    menempati kurang dari `min_inliers` lokasi berbeda (grid 2 piksel). Bagian III-G paper hanya menyebut
    syarat nilai eigen ≥ 4 px².
11. **Jalur cepat penyetelan** di `experiments/paper/lib/runner.py` (`block_candidates`,
    `mask_from_candidates`) menyalin logika `lexsort` dan `shift_voting`. Perubahan algoritma di `src/`
    nanti harus ikut diterapkan di sana; `verify_fast_path` memeriksa kesetaraannya.

### Kode yang tidak dipakai paper

Sesuai keputusan pengguna, modul ini dibiarkan dan hanya dicatat. Semuanya masih tercakup uji emas
tingkat fungsi.

| Modul | Dipakai oleh |
|---|---|
| `features/feature_c.py`, `feature_d.py`, `feature_h.py` | uji lama |
| `features/feature_dct_bilateral.py`, `preprocessing/bilateral_filter.py`, `bilateral_detail.py`, `BilateralDetector` | uji lama, registri `get_detector` |
| `features/feature_b_image.py` (GS konteks citra), `features/standardization.py` | app (opsi manual), uji lama |
| `matching/kdtree.py`, `matching/collinear.py`, filter `min_grad_2d` | app (bawaan), uji lama |
| `preprocessing/hsi.py` | tidak ada (hanya diekspor) |
| `detectors/keypoints.py` (mode KP) | uji lama |
| `detectors/presets.py`, `keypoint_visualization.py`, `transform_description.py`, `utils/` | app |
| `geometric/homography.py` | opsi `geometry_model="homography"` |
| `forgery_generator.make_forgery` | tidak ada (kerangka yang selalu `NotImplementedError`) |
| `src/attacks/paper/` | tidak ada (salinan `src/attacks`, bukan paket) |
| `src/attacks/` | app, uji lama; eksperimen memakai salinan `experiments/paper/lib/attacks.py` |

## Pertanyaan yang menunggu jawaban

1. **Paper.** `docs/paper/main.tex` sekarang ada secara lokal tetapi belum di-commit. Label persamaannya
   sudah dirujuk di docstring dan `docs/PETA-PAPER-KODE.md`. Menurut urutan caption,
   tabel parameter adalah Tabel IV (sesuai `REFACTOR.md`; `EXPERIMENT.md` §8 menyebut Tabel III).
2. **Temuan 1 (RNG SIFT).** Perlu seed per job di lapisan eksperimen dan run ulang SIFT?
3. **Temuan 2, 4, 5.** Sudah dicek terhadap `main.tex`: paper menulis filter d_min sebelum uji rasio
   (sec:sift), keabuan intensitas dengan pembulatan ke bawah (eq:gray_intensity), luminans SIFT dengan
   pembulatan (eq:gray_luminance, sesuai `cv2.cvtColor`), dan prafilter per kanal RGB sebelum konversi
   keabuan (sec:prep). Semuanya sesuai kode. Tidak ada yang perlu diubah.
4. **Temuan 3, 6, 8, 9.** Boleh diperbaiki atau dirapikan? Temuan 9 tidak mengubah hasil, tetapi
   termasuk penggabungan kode.
5. **Modul yang tidak dipakai paper.** Tetap seperti sekarang, atau nanti dipindah ke `src/extras/`?
6. **Berkas yang tidak di-commit:** `REFACTOR.md` dan `experiments/paper/results/paket_hasil_70_30.zip`
   dibiarkan untracked. Perlu di-commit?
7. **Temuan 10.** Tambahkan syarat jumlah lokasi berbeda ke Bagian III-G paper, atau biarkan karena
   pengaruhnya kecil? Kodenya tidak diubah.
