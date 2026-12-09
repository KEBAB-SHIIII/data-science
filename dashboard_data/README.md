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
Aplikasi dashboard sudah di-deploy dan bisa diakses melalui <https://mumtazbimbel.streamlit.app/>.

## Data yang dibutuhkan

`app.py` mencari 4 file di folder **`data/`** pada root repo (`PROJECT_DIR / "data"`):

| File | Fungsi di dashboard |
|---|---|
| `absensi_gabungan.csv` | Data mentah: jumlah baris mentah, tab *Raw*, audit parsing kolom `durasi_les` |
| `absensi_clean.csv` | Sumber utama semua grafik dan model (wajib berisi 19 kolom, lihat `required` di `page()`) |
| `fs_makasih.csv` | Wajib ada saat start |
| `fs_pertumbuhan_murid_bulanan.csv` | Grafik dan tab *Pertumbuhan bulanan* |

Bila ada file yang hilang, dashboard berhenti dan menampilkan path yang dicari.
Penjelasan kolom tiap file ada di [`data/README.md`](../data/README.md).

> ⚠️ Nama folder harus huruf kecil (`data/`). Di Linux (termasuk Streamlit Community Cloud)
> `Data/` dan `data/` dianggap berbeda, sehingga file tidak akan ditemukan.

## Isi dashboard

| Bagian | Isi |
|---|---|
| **Informasi Dataset** | Jumlah baris mentah & bersih, jumlah kolom, sel kosong |
| **Filter periode** | Pilih tahun, lalu *Bulanan* (pilih bulan) atau *Setahun penuh* |
| **Ringkasan periode** | Tutor aktif, murid aktif, total sesi, dan honor kotor untuk periode terpilih |
| **Pendapatan per bulan** | Honor kotor, biaya admin, honor bersih (Oktober 2026 ditandai parsial) |
| **Tutor dengan sesi terbanyak** | Peringkat tutor |
| **Sumber pendaftaran murid** | Instagram, TikTok, WhatsApp, Teman, Lainnya |
| **Pertumbuhan jumlah siswa** | Murid aktif per bulan dan selisihnya |
| **Analisis tambahan** | Distribusi identitas murid per kelas dan mata pelajaran yang paling sering diajarkan |
| **Eksperimen regresi durasi sesi** | Memprediksi `duration_minutes` dari bulan, jumlah mapel, tutor, jenjang, sumber pendaftaran, hari. Model: Dummy, Ridge, ExtraTrees, HistGradientBoosting. Metrik MAE/RMSE/R², plus *permutation importance* |
| **Forecast jumlah sesi** | Prediksi sesi bulan berikutnya: *Naive*, rata-rata 3 bulan, tren linear |
| **Clustering aktivitas tutor** | KMeans pada jumlah sesi, murid aktif, dan bulan aktif tiap tutor; jumlah klaster dipilih lewat *silhouette score* |
| **Pratinjau data** | Tab *Raw*, *Clean*, *Pertumbuhan bulanan* (10 baris pertama) |

## Asal data

- `absensi_clean.csv` disusun dengan alur dan aturan honor yang sama seperti notebook **`Mumtaz.ipynb`**
  (root repo), tetapi file di repo berisi kolom tambahan `sumber_pendaftaran` yang tidak dihasilkan
  notebook. Kolom itu wajib bagi dashboard, jadi jangan langsung menimpanya dengan ekspor notebook.
  Lihat [`data/README.md`](../data/README.md).
- Hasil analisis notebook (jawaban pertanyaan bisnis dan pemodelan) dirangkum di
  [README root](../README.md#hasil-analisis-mumtazipynb).

## Catatan

- `tutor_id`, `student_id`, dan `subject_ids` harus sama dengan yang dipakai `ai_training/`
  dan dashboard web (`mumtaz-bimbel-dashboard`).
- `ai_training/clean_absen.py` bisa membersihkan Excel absen per-*sheet* murid dan membuat UUID tetap,
  sehingga bisa dipakai ulang untuk data dashboard.
- Data dibaca dengan `@st.cache_data`; cache otomatis diperbarui bila file CSV berubah.
