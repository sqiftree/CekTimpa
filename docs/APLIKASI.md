# Aplikasi CekTimpa (Streamlit)

Dashboard di `app/main.py` menawarkan empat metode: **SIFT + FLANN + RANSAC**, **A** (rerata sub-blok),
**B** (Gaussian, di paper disebut GS), dan **DCT**. SIFT adalah pilihan keypoint, sedangkan A, B, dan DCT
adalah alternatif berbasis blok. Fitur C, D, H, DCT-Bilateral, dan mode KP tidak ditampilkan; kodenya
masih ada untuk uji lama (lihat [`docs/arsip/README-lama.md`](arsip/README-lama.md)).

Isi dokumen ini dipindah dari README lama.

## Cakupan

> [!IMPORTANT]
> **Cakupan & Batasan Klaim Ilmiah:**
> * CekTimpa **hanya** mendeteksi pemalsuan tipe **Copy-Move** (salin-tempel dalam satu citra yang sama).
> * Sistem **tidak** dirancang untuk mendeteksi *splicing* (menempelkan objek dari foto lain), manipulasi teks/struk, hasil *inpainting* / generatif AI, maupun filter artistik.
> * Luaran sistem berupa **"Terindikasi copy-move"** atau **"Tidak terindikasi copy-move"**. Status tidak terindikasi bukan jaminan mutlak bahwa citra 100% asli.

## Menjalankan

### Pintasan Makefile (WSL / Linux)

| Perintah | Deskripsi |
| :--- | :--- |
| **`make up`** | Menjalankan aplikasi di Docker + live-reload (`http://localhost:8501`) |
| **`make down`** | Menghentikan container Docker |
| **`make test-docker`** | Menjalankan pengujian `pytest` di dalam container Docker |
| **`make run-local`** | Menjalankan Streamlit langsung di Python lokal |
| **`make test`** | Menjalankan `pytest` di Python lokal |
| **`make clean`** | Membersihkan cache Python (`__pycache__`) |
| **`make help`** | Menampilkan daftar seluruh perintah yang tersedia |

### OPSI A: Menggunakan Docker & WSL (Sangat Direkomendasikan 🐳)
Jika Anda menggunakan **Docker Desktop / WSL**, Anda tidak perlu memasang pustaka OpenCV secara manual di host:

```bash
# Bangun image dan jalankan container
docker compose up --build
```
Aplikasi Streamlit otomatis aktif dan dapat diakses di peramban pada **`http://localhost:8501`**.  
*Fitur volume mount aktif, sehingga perubahan kode pada editor akan langsung live-reload di dalam container.*

Untuk menghentikan container:
```bash
docker compose down
```

---

### OPSI B: Menjalankan Secara Native (Python Virtual Environment)

1. **Buat dan Aktifkan Virtual Environment:**
   ```bash
   python3 -m venv venv

   # Di Linux / WSL / macOS:
   source venv/bin/activate

   # Di Windows CMD/PowerShell:
   venv\Scripts\activate
   ```

2. **Pasang Dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan Aplikasi Web Streamlit:**
   ```bash
   streamlit run app/main.py
   ```
   Aplikasi akan terbuka otomatis di peramban pada `http://localhost:8501`.

---

### Pengaturan dan evaluasi pada dashboard

Preset **Adaptif per citra** menjadi pilihan awal dashboard. Preset memperkirakan
ukuran blok/stride, jarak minimum, ambang kandidat, filter tekstur, luas mask,
dan parameter keypoint dari dimensi serta tekstur citra. Pilih **Manual** untuk
menggunakan nilai awal tetap, atau sesuaikan kontrol parameter secara langsung.
Preset hanya memberi titik awal heuristik; hasilnya bukan kalibrasi akurasi dan
tetap perlu ditinjau dengan ground truth pada citra yang relevan.

Pengaturan menampilkan parameter yang berlaku untuk metode terpilih. SIFT
menyediakan rasio deskriptor, batas keypoint, ambang kontras, minimum inlier,
toleransi reproyeksi, radius dukungan mask, dan luas minimum komponen.
Parameter default belum merupakan hasil kalibrasi pada dataset nyata; memilih
metode utama tidak berarti metode itu selalu terbaik untuk setiap citra.
Radius mask memperluas area visual tanpa menambah pasangan yang cocok.

Unggah mask ground truth melalui bagian evaluasi opsional untuk melihat
precision, recall, F1, IoU, FN, dan FP pada satu citra. Format JPG/JPEG, PNG,
dan TIFF diterima. Nilai JPEG dibinarisasi pada ambang grayscale 128 untuk
mengatasi artefak kompresi; mask PNG/TIFF harus biner 0/255. Mask harus
menandai sumber **dan** salinan dengan ukuran/orientasi sama; gabungkan dua
mask bila dataset memisahkannya. Mask berwarna dan ukuran berbeda ditolak
untuk evaluasi. Demo sintetis menyertakan mask secara otomatis.

#### Batasan yang ditemukan pada contoh foto pejalan kaki

Ground truth hanya dipakai **setelah deteksi** untuk menghitung metrik; ground
truth tidak menjadi petunjuk bagi algoritma saat mencari salinan. Pada contoh
foto penyeberangan 512×512 yang dibagikan bersama dua mask siluet perempuan,
mask JPEG dibinarisasi pada ambang 128. Dengan preset adaptif, A dan B tidak
menghasilkan pasangan yang lolos pencocokan. DCT menghasilkan banyak
kecocokan yang tidak relevan. SIFT menemukan kecocokan geometris, tetapi juga
mencocokkan pejalan kaki lain yang mirip sehingga mask prediksinya jauh lebih
luas daripada dua siluet pada ground truth. Pada satu pengujian preset, SIFT
menghasilkan precision 0.152, recall 0.836, dan F1 0.257. Angka ini hanya
mewakili contoh dan konfigurasi tersebut, bukan kinerja umum aplikasi.

Contoh tersebut memperlihatkan keterbatasan penting: orang yang sama-sama
memiliki pose, pakaian, atau tekstur serupa dapat menimbulkan kecocokan palsu;
metode blok dapat melewatkan area kecil yang berubah skala atau terlihat
berbeda karena perspektif; dan mask SIFT menandai dukungan keypoint, bukan
siluet objek penuh. Ambang JPEG juga dapat menggeser tepi mask beberapa piksel.
Karena itu, status "Tidak terindikasi" tidak membuktikan gambar asli, dan
status positif maupun overlay tetap perlu diperiksa secara visual serta
dibandingkan dengan ground truth.

Tab dataset membaca bagian README di antara komentar `dataset-reference:start`
dan `dataset-reference:end` setiap kali aplikasi dijalankan ulang. Perbarui
referensi dataset di bagian tersebut agar dokumentasi dan aplikasi tetap sama.

## Catatan CoMoFoD

Untuk CoMoFoD, `_O_` berarti original (negatif), `_F_` forged (positif), dan
`_B` mask evaluasi. UI menampilkan petunjuk jika nama berkas berpola `_O_`;
nama berkas tidak pernah digunakan untuk menentukan hasil detektor.
Jika UI sudah menampilkan DCT tetapi proses lama menolak fitur tersebut,
jalankan `docker compose restart cektimpa` untuk memuat ulang modul Python.

