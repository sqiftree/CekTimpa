# CekTimpa: Deteksi Pemalsuan Copy-Move Berbasis Blok

Kode untuk paper **"Evaluasi Kinerja Fitur Spasial dan Frekuensi untuk Deteksi Pemalsuan Copy-Move
Berbasis Blok"** ([`docs/paper/`](docs/paper/)). Paper membandingkan tiga fitur blok, yaitu rerata
sub-blok (A), sampel Gaussian (GS), dan koefisien DCT frekuensi rendah, dengan SIFT sebagai pembanding
pada 200 set CoMoFoD. Seluruh metode memakai pengolahan citra konvensional, tanpa *deep learning*.
# <p align="center">🔍 CekTimpa: Detektor Copy-Move</p>
<p align="center">
  <em>Deteksi COPY-MOVE: foto yang ditimpa potongan dari foto itu sendiri</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg" alt="Python Version" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Method-Pure%20PCD%20(Non--Deep%20Learning)-success.svg" alt="Pure PCD" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License" />
</p>

---

## 📖 Ringkasan Proyek

**CekTimpa** adalah aplikasi deteksi pemalsuan citra berbasis blok (*block-based copy-move forgery detection*) yang dibangun menggunakan konsep murni **Pengolahan Citra Digital (PCD)** dan matematika konvensional tanpa *deep learning*.

Aplikasi ini dirancang untuk mendeteksi manipulasi **Copy-Move**, yaitu tindakan menyalin satu area pada foto lalu menempelkannya ke area lain pada foto yang sama untuk menduplikasi atau menyembunyikan objek tertentu.

> [!IMPORTANT]
> **Cakupan & Batasan Klaim Ilmiah:**
> * CekTimpa **hanya** mendeteksi pemalsuan tipe **Copy-Move** (salin-tempel dalam satu citra yang sama).
> * Sistem **tidak** dirancang untuk mendeteksi *splicing* (menempelkan objek dari foto lain), manipulasi teks/struk, hasil *inpainting* / generatif AI, maupun filter artistik.
> * Luaran sistem berupa **"Terindikasi copy-move"** atau **"Tidak terindikasi copy-move"**. Status tidak terindikasi bukan jaminan mutlak bahwa citra 100% asli.

---

## 🧮 Metode & Materi Pengolahan Citra Digital

Sistem bekerja melalui tahapan modular berbasis silabus PCD:
1. **Representasi Blok & Neighborhood:** Citra dipartisi menjadi blok bertumpuk ukuran $B \times B$ ($16 \times 16$) dengan pergeseran *stride* $s$.
2. **Metode yang tersedia pada dashboard:**
   - **SIFT:** pencocokan keypoint dan verifikasi geometri RANSAC.
   - **Fitur A:** rata-rata sub-blok (box filtering).
   - **Fitur B:** Gaussian lowpass dan subsampling.
   - **DCT:** koefisien kosinus frekuensi rendah.
3. **Pencarian Pasangan & Voting Vektor Pergeseran:** Kuantisasi leksikografis, penapisan jarak spasial $D_{min}$, dan akumulasi vektor translasi $\vec{s} = \vec{p}_b - \vec{p}_a$ dengan ambang batas $T$.
4. **Pasca-Pemrosesan Morfologi:** Pembersihan mask deteksi menggunakan operasi *Closing*, *Opening*, *Hole Filling*, serta *Boundary Extraction* ($\beta(A) = A - (A \ominus SE)$) untuk garis batas di UI.

---

## 📁 Struktur Repositori

```text
CekTimpa/
├── Dockerfile                 # Konfigurasi container Docker multi-platform
├── docker-compose.yml         # Orkestrasi container untuk WSL live-reload
├── .dockerignore              # Pengecualian berkas image Docker
├── requirements.txt           # Dependensi pustaka Python
├── Makefile                   # Shortcut perintah praktis (make up, make test, dll.)
├── README.md                  # Dokumentasi proyek
├── .gitignore                 # Konfigurasi pengabaian berkas git
├── data/
│   ├── sources/               # Citra sumber asli
│   └── benchmark/             # Dataset pemalsuan sintetis (forged, authentic, masks)
├── src/
│   ├── __init__.py
│   ├── preprocessing/         # Grayscale, konversi RGB ke HSI, filter
│   │   ├── grayscale.py
│   │   └── filters.py
│   ├── blocks.py              # Ekstraksi sliding window blok BxB
│   ├── features/              # Satu modul per algoritma ekstraksi fitur
│   │   ├── feature_a.py
│   │   ├── feature_b.py
│   │   ├── feature_c.py
│   │   ├── feature_d.py
│   │   ├── feature_dct.py
│   │   └── feature_dct_bilateral.py
│   ├── matching/              # Backend KD-Tree, lexsort, dan voting shift
│   │   ├── kdtree.py
│   │   ├── lexsort.py
│   │   └── shift_voting.py
│   ├── geometric/             # Estimator similarity dan homography
│   ├── postprocess/           # Mask dan boundary
│   ├── attacks/               # Satu modul per metode noise/degradasi
│   ├── metrics/               # Metrik pixel, image, dan PSNR
│   ├── utils/                 # Overlay dan garis pergeseran
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── copymove_block.py  # Pipeline deteksi berbasis blok
│   │   ├── block_features.py  # Pemilihan algoritma fitur
│   │   └── keypoints.py       # Deteksi berbasis keypoint
│   ├── forgery_generator.py   # Generator salin-tempel sintetis + ground truth
│   ├── attacks.py             # Simulasi gangguan (noise, blur, gamma, histeq, JPEG)
│   ├── metrics.py             # Evaluasi kuantitatif (P, R, F1 piksel, TPR, FPR, PSNR)
│   └── utils.py               # Fungsi utilitas & visualisasi
├── experiments/
│   ├── __init__.py
│   ├── make_benchmark.py      # Pembuatan dataset uji terstandarisasi
│   ├── run_features.py        # Eksperimen 1: Komparasi fitur tanpa gangguan
│   ├── run_params.py          # Eksperimen 2: Sensitivitas parameter (B, stride, Q, T)
│   ├── run_noise_blur_jpeg.py # Eksperimen 3: Ketahanan terhadap noise, blur, & JPEG
│   ├── run_intensity.py       # Eksperimen 4: Perubahan kontras & gamma
│   ├── run_geometric.py       # Eksperimen 5: Ketahanan rotasi & skala (C vs D)
│   ├── run_color.py           # Eksperimen 6: Perbandingan Grayscale vs RGB vs HSI
│   ├── run_prefilter.py       # Eksperimen 7: Pengaruh pra-penapisan restorasi
│   ├── make_figures.py        # Pembuatan grafik publikasi dari CSV
│   └── results/               # Berkas luaran evaluasi empiris (*.csv)
├── app/
│   └── main.py                # Dashboard aplikasi interaktif Streamlit
└── tests/                     # Pengujian unit otomatis (pytest)
```

## Instalasi

Versi yang dipakai untuk hasil paper (`experiments/paper/results/pengujian.meta.json`):
Python 3.12.13, OpenCV 5.0.0, NumPy 2.5.4 (SciPy 1.18.1).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data CoMoFoD tidak di-commit. Salin 200 set 512 × 512 ke `experiments/paper/data/` dengan
`experiments/paper/prepare_comofod_small.py` (lihat [`experiments/paper/README.md`](experiments/paper/README.md)).

## Contoh pakai

`detect_copymove()` menerima citra RGB `uint8`. Konfigurasi di bawah sama dengan
`experiments/paper/results/best_config.json`.

```python
import cv2
from src.detectors import detect_copymove

image = cv2.cvtColor(cv2.imread("experiments/paper/data/images/forged/001_F.png"), cv2.COLOR_BGR2RGB)

blok = dict(stride=1, shift_tol=1, match_method="lexsort", d_min=50, area_min=300)
konfigurasi = {
    "A": dict(blok, feature="A", block_size=8, window=8, threshold_t=20, eps=4.71, min_std=2.8, g_sub=4),
    "GS": dict(blok, feature="B", block_size=8, window=8, threshold_t=20, eps=3.57, min_std=2.8,
               g_samples=4, gaussian_sigma=1.0),
    "DCT": dict(blok, feature="DCT", block_size=16, window=16, threshold_t=9, eps=0.598, min_std=3.9,
                n_coeffs=16),
}
for nama, cfg in konfigurasi.items():
    hasil = detect_copymove(image, method="block", config=cfg)
    print(nama, hasil.is_forged, hasil.forged_pixels_count)

hasil = detect_copymove(image, method="sift", config=dict(
    ratio_threshold=0.6, min_inliers=10, d_min=50, area_min=300,
    contrast_threshold=0.015, edge_threshold=8.0, n_octave_layers=3, sigma=1.6))
print("SIFT", hasil.is_forged, hasil.forged_pixels_count)
```

`hasil.mask` adalah mask biner (0/255) wilayah sumber dan salinan. Konfigurasi yang sama bisa dibaca
langsung dari `best_config.json` dengan `experiments.paper.lib.bench_common.method_config(metode, best)`.

FLANN pada SIFT membangun KD-tree acak dengan RNG global OpenCV, jadi dua panggilan SIFT dalam satu
proses bisa memberi mask berbeda. Panggil `cv2.setRNGSeed(0)` sebelum `detect_copymove(..., "sift")`
bila hasilnya harus bisa diulang; proses Python baru setara dengan seed 0.

## Peta modul

| Folder / berkas | Isi |
|---|---|
| `src/preprocessing/` | Konversi keabuan intensitas dan luminans, prafilter Gaussian dan median |
| `src/blocks.py` | Pembagian citra menjadi blok bertumpuk dan penyaringan simpangan baku |
| `src/features/` | Fitur A (`feature_a.py`), GS (`feature_b_local.py`), DCT (`feature_dct.py`) |
| `src/matching/` | Pengurutan leksikografis (`lexsort.py`) dan voting vektor pergeseran (`shift_voting.py`) |
| `src/postprocess/` | Mask deteksi (morfologi, pengisian lubang, luas minimum) dan garis tepi |
| `src/detectors/` | Pipeline blok (`copymove_block.py`), SIFT (`copymove_sift.py`), mask keypoint, registri `detect_copymove()` |
| `src/geometric/` | Verifikasi geometri RANSAC (similarity, homografi) untuk SIFT |
| `src/metrics/` | Metrik piksel, metrik citra, PSNR |
| `src/attacks/`, `src/utils/` | Serangan citra dan visualisasi untuk aplikasi |
| `experiments/paper/` | Notebook dan `lib/` eksperimen paper, hasil, gambar, tabel |
| `app/` | Aplikasi Streamlit ([`docs/APLIKASI.md`](docs/APLIKASI.md)) |
| `tests/` | Uji unit dan uji emas (`tests/golden/`) |

Hubungan bagian dan persamaan paper dengan fungsi ada di [`docs/PETA-PAPER-KODE.md`](docs/PETA-PAPER-KODE.md);
daftar parameter ada di [`docs/PARAMETER.md`](docs/PARAMETER.md). Modul yang tidak dievaluasi di paper
(fitur C, D, H, DCT-Bilateral, mode KP, `kdtree.py`, `collinear.py`, `hsi.py`) masih ada untuk
aplikasi dan uji lama.

## Mereproduksi eksperimen paper

Jalankan notebook di `experiments/paper/` berurutan. Waktu di bawah dari run 1 Desember 2026
(i5-12450HX, 8 worker); hasil yang sudah ada dipakai ulang kecuali `HITUNG_ULANG = True`.

| Urutan | Notebook | Keluaran | Perkiraan waktu |
|---|---|---|---|
| 1 | `00_cek_data.ipynb` | `data_check.json`, `split.json` | < 1 menit |
| 2 | `01a_analisis_awal.ipynb` | `analisis_awal.json` | ± 1 menit |
| 3 | `01_penyetelan.ipynb` | `best_config.json`, `e2_tuning.csv` | ± 28 menit (4 worker) |
| 4 | `02_pengujian.ipynb` | `e1.csv`, `e3.csv`, `e4.csv`, `e5.csv`, `e6_sensitivitas.csv` | ± 84 menit |
| 5 | `03_gambar_tabel.ipynb` | `figures/`, `results/tabel/`, `RINGKASAN.md` | ± 1 menit |

```bash
cd experiments/paper
for nb in 00_cek_data 01a_analisis_awal 01_penyetelan 02_pengujian 03_gambar_tabel; do
  ../../.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 "$nb.ipynb"
done
```

Rincian prosedur ada di [`experiments/paper/EXPERIMENT.md`](experiments/paper/EXPERIMENT.md).

## Menjalankan uji

```bash
pytest -n auto        # paralel dengan pytest-xdist
pytest                # tanpa paralel
```

`tests/test_golden.py` membandingkan keluaran `src/` dengan acuan di `tests/golden/data/` secara bit
demi bit. Kasus CoMoFoD dilewati bila dataset lokal tidak ada; kasus sintetis selalu jalan.

## Aplikasi Streamlit

Dashboard interaktif (`app/main.py`) menyediakan SIFT, A, B (GS), dan DCT dengan preset adaptif per citra:

```bash
streamlit run app/main.py      # http://localhost:8501
docker compose up --build      # lewat Docker, dengan live-reload
```

Panduan dashboard, perintah `make`, evaluasi dengan mask ground truth, dan keterbatasannya ada di
[`docs/APLIKASI.md`](docs/APLIKASI.md). README lama diarsipkan di
[`docs/arsip/README-lama.md`](docs/arsip/README-lama.md).

<!-- dataset-reference:start -->

## 📂 Sumber Dataset Pengujian & Acuan Benchmark

Untuk pengujian ilmiah dan evaluasi kinerja deteksi copy-move, tim dapat mengunduh citra dari sumber-sumber standar berikut:

### 1. Dataset Khusus Forensik Copy-Move (Dengan Ground Truth Mask)
* **CoMoFoD Database (Rekomendasi Utama):**
  * Tautan Resmi: [vcl.fer.hr/comofod/](http://vcl.fer.hr/comofod/)
  * Kaggle Mirror: [https://www.kaggle.com/datasets/tusharchauhan1898/comofod](https://www.kaggle.com/datasets/tusharchauhan1898/comofod)
  * Keterangan: 260 set citra: 200 set beresolusi 512×512 dan 60 set beresolusi 3000×2000, dilengkapi mask dan variasi gangguan. [Rincian resmi](https://www.vcl.fer.hr/comofod/comofod.html).
* **CASIA 2.0 Tampered Dataset (Kaggle):**
  * Tautan: [https://www.kaggle.com/datasets/santoshanand10203040/casiav2](https://www.kaggle.com/datasets/santoshanand10203040/casiav2)
  * Keterangan: Berisi ribuan sampel pemalsuan foto realistis (pilih sub-kategori copy-move).
* **COVERAGE Dataset (Kasus Mirip Objek Asli):**
  * Tautan: [https://www.kaggle.com/datasets/ma7moud3tef/coverage](https://www.kaggle.com/datasets/ma7moud3tef/coverage)
  * Keterangan: Pasangan citra asli dan manipulasi dengan objek yang mirip secara alami, untuk menguji alarm palsu akibat kemiripan objek. [Penjelasan penyusun](https://github.com/wenbihan/coverage).

### 2. Dataset Citra Sumber Asli (Laboratorium Pengolahan Citra Digital)
* **USC-SIPI Image Database:**
  * Tautan: [sipi.usc.edu/database/](https://sipi.usc.edu/database/)
  * Keterangan: Citra uji klasik laboratorium PCD (*Lena, Cameraman, Peppers, Baboon/Mandrill, House*).
* **Unsplash & Pexels (Foto Bebas Royalti Resolusi Tinggi):**
  * Tautan: [unsplash.com](https://unsplash.com/) dan [pexels.com](https://www.pexels.com/)
  * Keterangan: Sangat baik untuk mengambil objek tunggal (mobil, kapal, pohon) atau pola berulang (dinding bata, kain batik) untuk pengujian *false positive*.


### 3. Demo Sintetis Internal

`generate_synthetic_forgery` membuat objek lingkaran bertekstur 48×48 pada
latar gradien, dengan pilihan salinan identik atau objek tunggal. Mask demo
menandai area sumber dan salinan; demo ini belum mewakili foto nyata.

<!-- dataset-reference:end -->

## Tim

Departemen Informatika, Universitas Sebelas Maret (UNS), mata kuliah Pengolahan Citra Digital:
- Yashif Victoriawan, 
- Fairuz Siba Al Khirza, 
- Fadhil Rusadi, 
- Andre Saputra.

MIT, untuk keperluan akademik dan penelitian.
