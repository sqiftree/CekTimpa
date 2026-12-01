# Eksperimen paper CekTimpa

Instruksi lengkap ada di `EXPERIMENT.md`. Jalankan notebook berurutan dari folder ini:

| Urutan | Notebook | Keluaran utama |
|---|---|---|
| 1 | `00_cek_data.ipynb` | `results/data_check.json`, `results/split.json` |
| 2 | `01a_analisis_awal.ipynb` | `results/analisis_awal.json` |
| 3 | `01_penyetelan.ipynb` | `results/best_config.json`, `results/e2_tuning.csv` |
| 4 | `02_pengujian.ipynb` | `results/e1.csv`, `e3.csv`, `e4.csv`, `e5.csv`, `e6_sensitivitas.csv`, `results/mask_e1/` |
| 5 | `03_gambar_tabel.ipynb` | `figures/*.pdf|png`, `results/tabel/`, `results/RINGKASAN.md` |

Dari baris perintah (memakai `.venv` di akar repo):

```bash
cd experiments/paper
for nb in 00_cek_data 01a_analisis_awal 01_penyetelan 02_pengujian 03_gambar_tabel; do
  ../../.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 "$nb.ipynb"
done
```

- Hasil mahal (CSV per citra) dipakai ulang kalau sudah ada. Set `HITUNG_ULANG = True` di sel konfigurasi
  untuk menghitung ulang.
- `best_config.json` tidak ditimpa. Kalau hasil penyetelan berubah, notebook 01 berhenti dengan pesan;
  catat alasannya, hapus berkas itu secara manual, lalu jalankan ulang 01 dan semua skenario uji.
- Jumlah worker dipilih otomatis dari memori tersedia (sekitar 800 MB per worker).
- Data CoMoFoD (`data/images`, `data/masks`) tidak di-commit; salin dengan `prepare_comofod_small.py`.
  Kategori transformasi dibaca dari `data/benchmark/CoMoFoD/readme.txt` di akar repo.
- Hasil run lama (pembagian 30/70) dan skrip lamanya ada di `results/arsip_30_70/`.

Isi `lib/`:
- `bench_common.py`: pemuat data, pembagian 70/30, kategori, kondisi serangan, konfigurasi metode.
- `attacks.py`: serangan citra.
- `runner.py`: fungsi per citra yang dijalankan paralel (penyetelan jalur cepat, pengujian dengan detektor `src/`).
- `analysis.py`: analisis awal dan E6.
- `report.py`: agregasi F1 gabungan, bootstrap, format koma, tabel LaTeX.
