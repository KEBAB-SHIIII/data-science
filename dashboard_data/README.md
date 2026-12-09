# Dashboard Data — Dashboard Analisis Absensi Bimbel Mumtaz

Dashboard **Streamlit** (`app.py`) untuk eksplorasi bisnis dan model analitik dari data absensi les
Bimbel Mumtaz. Membaca CSV hasil pembersihan di folder data, lalu menampilkan ringkasan honor,
aktivitas tutor, murid, serta tiga eksperimen model.

## Setup & menjalankan

```bash
pip install -r dashboard_data/requirements.txt   # streamlit, pandas, numpy, plotly, scikit-learn
streamlit run dashboard_data/app.py
```

Jalankan dari root repo. Dashboard terbuka di `http://localhost:8501`.
Aplikasi dashboard sudah di-deploy dan bisa diakses melalui `https://mumtazbimbel.streamlit.app/`

## Data yang dibutuhkan

`app.py` mencari 4 file di folder **`Data/`** pada root repo (`PROJECT_DIR / "Data"`):

| File | Fungsi di dashboard |
|---|---|
| `absensi_gabungan.csv` | Data mentah: jumlah baris mentah, tab *Raw*, audit parsing kolom `durasi_les` |
| `absensi_clean.csv` | Sumber utama semua grafik dan model (wajib berisi 19 kolom, lihat `required` di `page()`) |
| `fs_makasih.csv` | Wajib ada saat start |
| `fs_pertumbuhan_murid_bulanan.csv` | Grafik dan tab *Pertumbuhan bulanan* |

Bila ada file yang hilang, dashboard berhenti dan menampilkan path yang dicari.
Penjelasan kolom tiap file ada di [`data/README.md`](../data/README.md).

> ⚠️ **`Data/` vs `data/`:** di repo foldernya bernama `data/` (huruf kecil). Di Windows/macOS
> tetap terbaca, tetapi di Linux (termasuk Streamlit Community Cloud) file tidak ditemukan.
> Solusinya: samakan nama folder, atau ubah `DATA_DIR` di `app.py` menjadi `PROJECT_DIR / "data"`.

## Isi dashboard

| Bagian | Isi |
|---|---|
| **Informasi Dataset** | Jumlah baris mentah & bersih, jumlah kolom, sel kosong |
| **Filter periode** | Pilih tahun, lalu *Bulanan* (pilih bulan) atau *Setahun penuh* |
| **Ringkasan periode** | Metrik sesi, murid, tutor, dan honor untuk periode terpilih |
| **Pendapatan per bulan** | Honor kotor, biaya admin, honor bersih (Oktober 2026 ditandai parsial) |
| **Tutor dengan sesi terbanyak** | Peringkat tutor |
| **Sumber pendaftaran murid** | Instagram, TikTok, WhatsApp, Teman, Lainnya |
| **Pertumbuhan jumlah siswa** | Murid aktif per bulan dan selisihnya |
| **Analisis tambahan** | Jenjang, mata pelajaran, hari, dll. |
| **Eksperimen regresi durasi sesi** | Memprediksi `duration_minutes` dari bulan, jumlah mapel, tutor, jenjang, sumber pendaftaran, hari. Model: Dummy, Ridge, ExtraTrees, HistGradientBoosting. Metrik MAE/RMSE/R², plus *permutation importance* |
| **Forecast jumlah sesi** | Prediksi sesi bulan berikutnya: *Naive*, rata-rata 3 bulan, tren linear |
| **Clustering aktivitas tutor** | KMeans pada ringkasan aktivitas tutor; jumlah klaster dipilih lewat *silhouette score* |
| **Pratinjau data** | Tab *Raw*, *Clean*, *Pertumbuhan bulanan* (10 baris pertama) |

## Asal data

- `absensi_clean.csv` dihasilkan oleh notebook **`Mumtaz.ipynb`** (root repo, untuk Google Colab)
  dari `absensi_gabungan.csv` + `master_murid.csv`, `master_tutor.csv`, `master_subjects.csv`,
  `tarif_gaji.csv`. Notebook ini juga memuat aturan bisnis honor dan pertanyaan bisnis tim.

## Catatan

- `tutor_id`, `student_id`, dan `subject_ids` harus sama dengan yang dipakai `ai_training/`
  dan dashboard web (`mumtaz-bimbel-dashboard`).
- `ai_training/clean_absen.py` bisa membersihkan Excel absen per-*sheet* murid dan membuat UUID tetap,
  sehingga bisa dipakai ulang untuk data dashboard.
- Data dibaca dengan `@st.cache_data`; cache otomatis diperbarui bila file CSV berubah.
