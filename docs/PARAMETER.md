# Parameter metode

Nilai diambil dari [`experiments/paper/results/best_config.json`](../experiments/paper/results/best_config.json)
(dibuat 2026-12-01T01:14:28+07:00). Simbol dan dasar diambil dari tabel parameter paper
([`results/tabel/tab_parameter.csv`](../experiments/paper/results/tabel/tab_parameter.csv), dihasilkan
`03_gambar_tabel.ipynb`) dan [`EXPERIMENT.md`](../experiments/paper/EXPERIMENT.md) §5.

> Nomor tabel di paper (Tabel IV menurut `REFACTOR.md`, Tabel III menurut `EXPERIMENT.md` §8) belum
> dicocokkan dengan `docs/paper/main.tex`, karena berkas itu belum ada di repo.

Konfigurasi lengkap per metode dibentuk oleh `method_config()` di
[`experiments/paper/lib/bench_common.py`](../experiments/paper/lib/bench_common.py): `BLOCK_FIXED` atau
`SIFT_FIXED`, ditambah nilai hasil penyetelan, ditambah `window = block_size` untuk metode blok.

## Metode blok (A, GS, DCT)

Dipakai oleh `detect_copymove_block()` di `src/detectors/copymove_block.py`. Untuk GS, nama fitur di kode
adalah `"B"` dengan `gaussian_context="block"` (bawaan).

| Nama di kode | Simbol paper | A | GS | DCT | Dasar |
|---|---|---|---|---|---|
| `block_size` | B | 8 | 8 | 16 | Kandidat {8, 16}: 16 (Christlein, Tuba, Wandji), 8 (Kaplan); disetel tahap 1 |
| `stride` | s | 1 | 1 | 1 | Christlein, Wandji (s = 1); tetap |
| `threshold_t` | T | 20 | 20 | 9 | Kandidat {⌈(B+2)/2⌉, B+2, 2(B+2)} dari Wandji Ts = b + 2; disetel tahap 1 |
| `d_min` | d_min (px) | 50 | 50 | 50 | Kandidat {2B (Wandji T2 = 2b), 50 (Christlein)}; disetel tahap 2 |
| `window` | K | 8 | 8 | 16 | Wandji Tn = b; tetap K = B |
| `eps` | ε | 4,71 | 3,57 | 0,598 | Kandidat persentil 50/90/99 jarak fitur blok sama di bawah derau σ = 2 (analisis awal); disetel tahap 2 |
| `min_std` | τ_σ | 2,8 | 2,8 | 3,9 | Kandidat {0, persentil 10 σ_X blok penyetelan}; konsep Christlein; disetel tahap 2 |
| `area_min` | A_min (px) | 300 | 300 | 300 | Di bawah komponen ground truth terkecil (320 px) pada data penyetelan; tetap |
| `g_sub` | J | 4 | – | – | Semua fitur berdimensi 16 agar satu skala ε adil; tetap |
| `g_samples` | κ | – | 4 | – | Sama dengan J |
| `n_coeffs` | n | – | – | 16 | Sama dengan J |
| `gaussian_sigma` | σ kernel GS | – | 1,0 | – | Tidak ada acuan; tetap (keterbatasan) |
| `match_method` | – | `lexsort` | `lexsort` | `lexsort` | Wandji, Kaplan |
| `shift_tol` | – | 1 | 1 | 1 | Tetap (`best_config.json` → `tetap.blok`); tidak ada di tabel parameter paper |

Parameter blok lain memakai nilai bawaan kode dan tidak disetel: `q_step = 1,0` (fitur tidak diskalakan),
`include_dc = False` (DCT tanpa koefisien DC), `prefilter = "none"`, `min_grad_2d = 0`,
`feature_scaling = "native"`, `reject_collinear = False`. Prafilter pada E5 (median 3 × 3 dan Gaussian
σ = 1) diterapkan oleh `experiments/paper/lib/bench_common.apply_prefilter()` pada citra RGB sebelum
detektor, bukan lewat parameter `prefilter`.

## SIFT

Dipakai oleh `detect_copymove_sift()` di `src/detectors/copymove_sift.py`.

| Nama di kode | Simbol paper | Nilai | Dasar |
|---|---|---|---|
| `ratio_threshold` | r | 0,6 | Kandidat {0,6; 0,7; 0,8} di sekitar Lowe 0,8; disetel |
| `min_inliers` | inlier minimum | 10 | Kandidat {4, 6, 10}; disetel |
| `d_min` | d_min (px) | 50 | Ikut metode blok |
| `area_min` | A_min (px) | 300 | Sama dengan metode blok |
| `n_octave_layers`, `sigma` | lapisan per oktaf, σ SIFT | 3; 1,6 | Lowe; tetap |
| `contrast_threshold`, `edge_threshold` | ambang kontras, ambang tepi | 0,015; 8 | Lebih longgar dari bawaan OpenCV (0,04; 10) agar keypoint muncul di daerah berkontras rendah (Christlein); tetap |

Parameter SIFT lain memakai nilai bawaan kode dan tidak disetel: `kp_radius = 10`,
`geometry_model = "similarity"`, `ransac_threshold = 3`, `max_ransac_iter = 8`, `n_features = 4000`,
`flann_trees = 5`, `flann_checks = 64`.

## Nilai bawaan fungsi yang berbeda dari paper

Nilai bawaan argumen tidak diubah oleh refactor. Beberapa berbeda dari `best_config.json`, jadi
konfigurasi paper harus selalu diberikan lengkap:

| Fungsi | Argumen | Bawaan kode | Paper |
|---|---|---|---|
| `detect_copymove_block` | `block_size`, `stride`, `window` | 16, 2, 10 | B, 1, B |
| `detect_copymove_block` | `threshold_t`, `d_min`, `eps`, `area_min` | 25, 30, 3,0, 60 | lihat tabel di atas |
| `detect_copymove_block` | `match_method` | `"kdtree"` | `"lexsort"` |
| `detect_copymove_sift` | `ratio_threshold`, `min_inliers`, `d_min`, `area_min` | 0,75, 6, 30, 100 | 0,6, 10, 50, 300 |
| `detect_copymove` | `method` | `"sift"` | – |
