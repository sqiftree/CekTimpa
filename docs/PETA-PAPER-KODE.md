# Peta paper ke kode

Pemetaan dari `docs/paper/main.tex` ke kode. Paper memakai kelas IEEEtran: bagian bernomor I–VI,
subbagian A, B, C, dan sub-subbagian 1), 2), 3). Nomor persamaan mengikuti urutan 21 label
`\label{eq:...}` di `main.tex` (semua persamaan bernomor punya label). Label ditulis juga agar peta tetap
benar walaupun urutan persamaan berubah. Docstring di `src/` merujuk label yang sama.

Kolom "Kode" berformat `berkas: fungsi()`. Fungsi di `experiments/paper/lib/` adalah lapisan
eksperimen, bukan detektor.

## III. Metodologi

| Bagian | Pers. | Isi paper | Kode |
|---|---|---|---|
| III-A `sec:overview` | – | Pipeline blok lima tahap | `src/detectors/copymove_block.py: detect_copymove_block()` |
| III-B `sec:prep` | (1) `eq:gaussian` | Prafilter Gaussian σ_p per kanal RGB sebelum konversi keabuan; median 3 × 3 | `experiments/paper/lib/bench_common.py: apply_prefilter()`; padanan keabuan di `src/preprocessing/gaussian_filter.py: apply_gaussian_prefilter()`, `median_filter.py: apply_median_prefilter()` |
| III-B | (2) `eq:gray_intensity` | I = ⌊(r + g + b)/3⌋, 8-bit | `src/preprocessing/intensity.py: to_intensity_grayscale()` lewat `to_grayscale(method="intensity")` |
| III-B | (3) `eq:gray_luminance` | I = round(0,299 r + 0,587 g + 0,114 b), untuk SIFT | `src/detectors/copymove_sift.py: detect_copymove_sift()` (`cv2.cvtColor(..., COLOR_RGB2GRAY)`) |
| III-C `sec:blok` | (4) `eq:num_blocks` | N = (⌊(H − B)/s⌋ + 1)(⌊(W − B)/s⌋ + 1) | `src/blocks.py: extract_blocks()`, `_block_coords()` |
| III-C | (5) `eq:block_std` | Blok dibuang bila σ_X < τ_σ (simpangan baku populasi) | `src/blocks.py: extract_blocks()` |
| III-D1 | (6) `eq:subblock_avg` | Fitur A: rerata sub-blok J × J, D = J² | `src/features/feature_a.py: extract_feature_a()` |
| III-D2 | (7) `eq:gauss_feat` | Fitur GS: Gaussian σ_f per blok dengan pantulan tepi, sampel di ⌊p(B − 1)/(κ − 1)⌋ | `src/features/feature_b_local.py: extract_feature_b_local()` |
| III-D3 | (8)–(10) `eq:dct_matrix`, `eq:dct_basis`, `eq:dct_alpha` | DCT-II ortonormal, n koefisien zigzag setelah DC, dibagi B | `src/features/feature_dct.py: extract_feature_dct()`, `_zigzag_order()` |
| III-E `sec:match` | (11) `eq:euclid_thresh` | Urut leksikografis fitur yang dibulatkan, banding K blok berikutnya, ‖f_i − f_j‖ ≤ ε, buang jarak spasial < d_min | `src/matching/lexsort.py: find_candidates()` |
| III-E | (12) `eq:shift_vector` | v = p_i − p_j, dinormalisasi agar v_y > 0 atau (v_y = 0, v_x ≥ 0) | `src/matching/shift_voting.py: shift_key()` |
| III-E | (13) `eq:vote_thresh` | Vektor dipertahankan bila V(v) ≥ T | `src/matching/shift_voting.py: select_winners()`, `src/matching/__init__.py: match_features()` |
| III-F `sec:post` | (14), (15) `eq:morph_close`, `eq:morph_open` | Closing S_5, opening S_3, isi lubang, buang komponen < A_min; palsu bila M tidak kosong | `src/postprocess/mask.py: build_detection_mask()`, `remove_small_components()` |
| III-F | (16) `eq:morph_boundary` | β(M) = M − (M ⊖ S_3), untuk visualisasi | `src/postprocess/boundary.py: extract_boundary()` |
| III-G `sec:sift` | – | SIFT 128 dimensi pada luminans (3); FLANN randomized kd-tree, hingga 64 tetangga | `src/detectors/copymove_sift.py: detect_copymove_sift()`, `_match_and_verify()` |
| III-G | – | Buang diri sendiri dan tetangga < d_min, lalu uji rasio dua tetangga terdekat | `src/detectors/copymove_sift.py: _ratio_test()` |
| III-G | – | RANSAC similarity, galat ≤ 3 px, hingga 8 model berurutan, ≥ n_inl inlier, rasio luas hull [0,25; 4], nilai eigen kovariansi terkecil ≥ 4 px² | `src/geometric/verification.py: verify_geometric_pairs()`, `_has_plausible_area()`, `_is_spread_out()`; `src/geometric/similarity.py: estimate()` |
| III-G | – | Mask: lingkaran jari-jari max(ρ, ⌊0,5 d_k⌋), closing elips 15 × 15, buang < A_min | `src/detectors/keypoint_mask.py: _build_sift_mask()` |

Satu syarat ada di kode tetapi tidak disebut paper: `_is_spread_out()` juga menolak model yang inliernya
menempati kurang dari `min_inliers` lokasi berbeda (koordinat dibulatkan ke grid 2 piksel).

## IV. Pengaturan Eksperimen

| Bagian | Pers. | Isi paper | Kode |
|---|---|---|---|
| IV-A `sec:dataset` | – | 200 set 512 × 512, mask `_B`; semua mask diambangkan 128 (hanya set 099 yang tidak biner) | `experiments/paper/lib/bench_common.py: load_gt()`, `read_mask()`, `parse_comofod_readme()` |
| IV-B `sec:split` | – | 70/30 per set, seed 1000 | `experiments/paper/lib/bench_common.py: split_set_ids()` |
| IV-C `sec:attack` | (17) `eq:attack_noise` | Derau Gaussian per kanal, clip ke [0, 255] | `experiments/paper/lib/attacks.py`; sama dengan `src/attacks/noise_gaussian.py: apply_gaussian_noise()` |
| IV-C | (18) `eq:attack_gamma` | I' = ⌊255 (I/255)^γ⌋ | `experiments/paper/lib/attacks.py`; sama dengan `src/attacks/gamma.py: apply_gamma_correction()` |
| IV-C | – | Salt-and-pepper, blur kernel 2⌈3σ_b⌉ + 1, JPEG di memori, ekualisasi kanal Y; seed per kondisi | `experiments/paper/lib/attacks.py`, `bench_common.py: apply_attack()`, `attack_seed()`, `build_conditions()` |
| IV-D `sec:prelim` | – | Kandidat ε: persentil 50/90/99 jarak blok sama (σ_n = 2), dibanding persentil 1 blok berbeda | `experiments/paper/lib/analysis.py: sample_block_positions()`, `feature_distance_samples()` |
| IV-D | – | Kandidat τ_σ: persentil 10 σ_X | `experiments/paper/lib/analysis.py: std_histogram()`, `hist_percentile()` |
| IV-D | – | Luas komponen ground truth terkecil dan jarak antarpusat (dasar A_min, T, d_min) | `experiments/paper/lib/analysis.py: gt_components()` |
| IV-E `sec:param` | – | Penyetelan dua tahap dengan F1 gabungan; jalur cepat diverifikasi identik | `experiments/paper/lib/runner.py: tune_block_job()`, `tune_sift_job()`, `block_candidates()`, `mask_from_candidates()`, `verify_fast_path()`; `notebooks/01_penyetelan.ipynb` |
| IV-F `sec:metric` | (19), (20) `eq:pr`, `eq:f1` | P, R, F1 piksel; 0 bila penyebut 0 | `src/metrics/pixel.py: calculate_pixel_metrics()`, `src/metrics/binary.py: _binary_metrics()` |
| IV-F | – | F1 gabungan, TPR, FPR | `experiments/paper/lib/report.py: pooled()`; padanan di `src/metrics/image.py: calculate_image_metrics()` |
| IV-F | – | CI 95% bootstrap persentil, 2000 ulangan | `experiments/paper/lib/report.py: bootstrap_ci()` |
| IV-F | – | PSNR = 10 log₁₀(255²/MSE) | `src/metrics/psnr.py: calculate_psnr()` |
| IV-G `sec:protocol` | – | Urutan E2 → E1 → E3/E4 → E5 → E6 | `experiments/paper/lib/runner.py: test_job()`, `timing_job()`; `notebooks/02_pengujian.ipynb` |

## V. Hasil dan Pembahasan

| Bagian | Pers. | Isi paper | Kode |
|---|---|---|---|
| V-E `sec:sens` | (21) `eq:sens` | E‖f(X + n₁) − f(X + n₂)‖² = 2σ_g²‖W‖_F², σ_g = σ_n/√3 | `experiments/paper/lib/analysis.py: linear_gain()`, `e6_distances()` |
