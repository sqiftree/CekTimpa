# Peta paper ke kode

> **Belum lengkap.** `docs/paper/main.tex` belum ada di repo, jadi nomor bagian dan nomor persamaan
> masih ditandai `?`. Kolom "Rumus" ditulis dari perilaku kode, bukan disalin dari paper. Setelah
> `main.tex` tersedia, isi nomornya dari urutan `\label{eq:...}` dan cocokkan rumusnya.

Format kolom ketiga: `berkas: fungsi()`. Fungsi di `experiments/paper/lib/` adalah lapisan eksperimen,
bukan detektor.

## Bab III Metodologi

| Bagian paper | Rumus (dari kode) | Kode |
|---|---|---|
| III-? Keabuan intensitas | (?) I = (R + G + B) / 3, float32, dipotong ke uint8 | `src/preprocessing/intensity.py: to_intensity_grayscale()` lewat `to_grayscale(method="intensity")` |
| III-? Keabuan SIFT | (?) BT.601 versi OpenCV (`COLOR_RGB2GRAY`, aritmetika titik tetap) | `src/detectors/copymove_sift.py: detect_copymove_sift()` |
| III-? Prafilter (E5) | (?) median 3 × 3; Gaussian σ = 1, ukuran kernel dari OpenCV | `experiments/paper/lib/bench_common.py: apply_prefilter()`; padanan di `src/preprocessing/median_filter.py: apply_median_prefilter()` dan `gaussian_filter.py: apply_gaussian_prefilter()` |
| III-? Pembagian blok | (?) jumlah blok N = (⌊(H − B)/s⌋ + 1)(⌊(W − B)/s⌋ + 1) | `src/blocks.py: extract_blocks()`, `_block_coords()` |
| III-? Penyaringan blok datar | (?) blok dibuang bila σ_X < τ_σ (simpangan baku populasi) | `src/blocks.py: extract_blocks()` |
| III-? Fitur A | (?) rerata tiap sub-blok J × J, D = J² | `src/features/feature_a.py: extract_feature_a()` |
| III-? Fitur GS | (?) Gaussian σ per blok (`BORDER_REFLECT_101`), sampel κ × κ di `linspace(0, B − 1, κ)`, D = κ² | `src/features/feature_b_local.py: extract_feature_b_local()` |
| III-? Fitur DCT | (?) DCT-II ortonormal 2D, n koefisien zigzag tanpa DC, dibagi B | `src/features/feature_dct.py: extract_feature_dct()`, `_zigzag_order()` |
| III-? Pengurutan leksikografis | (?) urutan berdasarkan `rint(f)`, dimensi pertama sebagai kunci utama | `src/matching/lexsort.py: find_candidates()` |
| III-? Syarat pasangan | (?) ‖f_i − f_j‖ ≤ ε, ‖p_i − p_j‖ ≥ d_min, untuk K blok berikutnya | `src/matching/lexsort.py: find_candidates()` |
| III-? Vektor pergeseran | (?) (dy, dx) = p_i − p_j, dinormalisasi agar dy > 0 atau (dy = 0, dx ≥ 0) | `src/matching/shift_voting.py: shift_key()` |
| III-? Voting | (?) vektor diterima bila didukung ≥ T pasangan | `src/matching/shift_voting.py: select_winners()`, `src/matching/__init__.py: match_features()` |
| III-? Mask deteksi | (?) closing 5 × 5, opening 3 × 3, isi lubang, buang komponen < A_min | `src/postprocess/mask.py: build_detection_mask()`, `remove_small_components()` |
| III-? Keputusan citra (blok) | (?) palsu bila ada pasangan dan mask tidak kosong | `src/detectors/copymove_block.py: detect_copymove_block()` |
| III-? SIFT | (?) keypoint dan deskriptor SIFT (3 lapisan per oktaf, σ = 1,6) | `src/detectors/copymove_sift.py: detect_copymove_sift()` |
| III-? Uji rasio Lowe | (?) d₁ < r · d₂ setelah membuang tetangga yang lebih dekat dari d_min | `src/detectors/copymove_sift.py: _ratio_test()` |
| III-? RANSAC | (?) model similarity, galat reproyeksi ≤ 3 px, ≥ `min_inliers` inlier | `src/geometric/verification.py: verify_geometric_pairs()`, `src/geometric/similarity.py: estimate()` |
| III-? Mask SIFT | (?) lingkaran jari-jari max(10, ukuran/2) di tiap inlier, closing elips 15 × 15, A_min | `src/detectors/keypoint_mask.py: _build_sift_mask()` |
| III-? Keputusan citra (SIFT) | (?) palsu bila ada model diterima dan mask tidak kosong | `src/detectors/copymove_sift.py: _match_and_verify()` |

## Bab IV Eksperimen

| Bagian paper | Rumus (dari kode) | Kode |
|---|---|---|
| IV-? Pembagian data | (?) 70/30 per set, seed 1000 | `experiments/paper/lib/bench_common.py: split_set_ids()` |
| IV-? Kandidat ε | (?) persentil 50/90/99 jarak fitur blok sama di bawah derau σ = 2 | `experiments/paper/lib/analysis.py: feature_distance_samples()` |
| IV-? Kandidat τ_σ | (?) persentil 10 σ_X blok penyetelan | `experiments/paper/lib/analysis.py: std_histogram()`, `hist_percentile()` |
| IV-? Precision, recall, F1 piksel | (?) P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN); 0 bila penyebut 0 | `src/metrics/pixel.py: calculate_pixel_metrics()`, `src/metrics/binary.py: _binary_metrics()` |
| IV-? F1 gabungan | (?) TP, FP, FN dijumlahkan atas semua citra (palsu dan asli) | `experiments/paper/lib/report.py: pooled()` |
| IV-? TPR dan FPR citra | (?) rerata `terdeteksi` pada citra palsu dan asli | `experiments/paper/lib/report.py: pooled()`; padanan di `src/metrics/image.py: calculate_image_metrics()` |
| IV-? PSNR | (?) 10 log₁₀(255² / MSE) | `src/metrics/psnr.py: calculate_psnr()` |
| IV-? Selang kepercayaan | (?) bootstrap persentil 95%, 2000 ulangan | `experiments/paper/lib/report.py: bootstrap_ci()` |
| IV-? Serangan E3 dan E4 | (?) derau Gaussian, salt-and-pepper, blur (kernel 2⌈3σ⌉ + 1), JPEG, gamma, ekualisasi histogram kanal Y | `experiments/paper/lib/attacks.py` (salinan perilaku `src/attacks/`) |
| IV-? Sensitivitas E6 | (?) jarak teori √2 · σ_eff · ‖W‖_F, σ_eff = σ/√3 | `experiments/paper/lib/analysis.py: e6_distances()`, `linear_gain()` |
