# data-science — Bimbel Mumtaz

Repo tim Data Science untuk sistem absensi Bimbel Mumtaz Sampit (capstone KEBAB-SHIIII, ID tim A26-CS035).

## Isi repo

| Folder / file | Isi | Dipakai oleh |
|---|---|---|
| [`Mumtaz.ipynb`](Mumtaz.ipynb) | Notebook Colab analisis utama: pembersihan data absensi, perhitungan honor tutor, analisis bisnis, klasifikasi, *forecasting*, dan *clustering*. Ringkasan hasil ada di [Hasil analisis](#hasil-analisis-mumtazipynb) | Tim DS, tim AE (ekspor JSONL) |
| [`ai_training/`](ai_training/) | Menyiapkan data *training* model validasi absen (`valid` / `needs_revision` / `rejected`): skrip, notebook Colab, dokumentasi lengkap ([README](ai_training/README.md)) | AI Engineer — repo [`AI-MODEL-MUMTAZ`](https://github.com/KEBAB-SHIIII/AI-MODEL-MUMTAZ) |
| [`dashboard_data/`](dashboard_data/) | Dashboard Streamlit untuk analisis absensi, honor, murid, dan model ([README](dashboard_data/README.md)). Versi *online*: [mumtazbimbel.streamlit.app](https://mumtazbimbel.streamlit.app/) | Tim & pengelola bimbel |
| [`data/`](data/) | Dataset absensi (mentah, bersih, rekap bulanan) untuk notebook analisis dan dashboard. Daftar file, kamus kolom, dan alur data: [README](data/README.md) | [`Mumtaz.ipynb`](Mumtaz.ipynb) dan [`dashboard_data/`](dashboard_data/) |

Struktur folder `data/` (detail di [`data/README.md`](data/README.md)):

```
data/
├── absensi_gabungan.csv               ┐
├── absensi_clean.csv                  │ ada di repo; dibaca langsung dari data/
├── fs_makasih.csv                     │ oleh Mumtaz.ipynb dan dashboard_data/app.py
├── fs_pertumbuhan_murid_bulanan.csv   ┘
├── raw/              ← lokal saja: data mentah ai_training (ambil dari Google Drive tim)
└── ai_training/      ← lokal saja: hasil ai_training/
```

Nama folder memakai huruf kecil (`data/`), karena di Linux `Data/` dan `data/` dianggap berbeda.

## Mulai cepat

### Notebook analisis — `Mumtaz.ipynb`

1. Buka `Mumtaz.ipynb` di Google Colab (**File → Upload notebook**).
2. Pilih **Runtime → Run all**, lalu unggah 5 file saat diminta: `absensi_gabungan.csv`,
   `master_murid.csv`, `master_tutor.csv`, `master_subjects.csv`, `tarif_gaji.csv`.
   File master dan tarif tidak ada di repo; ambil dari Google Drive tim.
3. Hasil (`absensi_clean.csv`, `absensi_features.csv`, `absensi_bersih.jsonl`, laporan) terunduh
   otomatis sebagai `hasil_capstone.zip`.

Bila dijalankan di laptop (bukan Colab), letakkan kelima file di `data/`.

### Dashboard — `dashboard_data`

```bash
pip install -r dashboard_data/requirements.txt
streamlit run dashboard_data/app.py
```

### Data *training* AI — `ai_training`

```bash
pip install -r ai_training/requirements.txt
# letakkan data_ai.csv di data/raw/, lalu:
python ai_training/fix_data_ai.py data/raw/data_ai.csv data/ai_training/data_ai_clean.csv data/ai_training/data_ai_issues.csv
python ai_training/inject_anomalies.py data/ai_training/data_ai_clean.csv data/ai_training/sessions_with_synthetic.csv
python ai_training/build_training_set.py data/ai_training/sessions_with_synthetic.csv data/ai_training/training
```

Atau buka `ai_training/pipeline_colab.ipynb` di Google Colab dan pilih **Runtime → Run all**.

## Hasil analisis (`Mumtaz.ipynb`)

> ℹ️ Angka di bawah berasal dari hasil *run* terakhir yang tersimpan di notebook, yang memakai
> `absensi_gabungan.csv` berisi **5.035 sesi**. File di `data/` saat ini berisi **5.301 sesi**, jadi
> angka akan sedikit berbeda bila notebook dijalankan ulang. Analisis bisnis memakai **data 2026**
> (Januari – 21 Oktober; Oktober parsial); data 2025 hanya dipakai untuk pemeriksaan kualitas data.

### Aturan bisnis yang dipakai

- **Tarif per jam** menurut jenjang: PAUD & TK Rp40.000 · SD 1–3 Rp60.000 · SD 4–6 Rp80.000 · SMP Rp100.000 · SMA Rp120.000.
- **Jam honor:** < 30 menit tidak dibayar · 30–59 menit = 1 jam · ≥ 60 menit = jam penuh + 0,5 jam bila sisa ≥ 30 menit (89 → 1 jam; 90 → 1,5 jam; 150 → 2,5 jam).
- **Biaya admin:** Rp10.000 × jam honor dibulatkan ke atas. **Honor bersih** = tarif × jam honor − biaya admin.
- **Ditinjau dan tidak dibayar:** durasi < 30 atau > 180 menit · mulai sebelum 07.00 atau setelah 21.00 ·
  kolom tahun beda dengan tanggal les · salinan duplikat (salinan pertama tetap dibayar).
- **Murid aktif** = ID murid dengan minimal 1 sesi di bulan tsb. Satu anak punya ID berbeda per kelas,
  jadi jumlah murid = "identitas murid per kelas", bukan jumlah anak.

### Kualitas data

- Dari **5.035 sesi**, **4.976 (98,8%) lolos** pembersihan dan **59 dikeluarkan**. Penyebab utama adalah
  kolom durasi (49 sesi: format tidak terbaca, jam selesai ≤ jam mulai, jam tidak valid, kosong),
  sisanya `student_id` kosong (9) dan tahun tanggal tidak wajar (1).
- Semua ID tutor, murid, dan mapel di absensi cocok dengan tabel master (37 tutor, 193 ID murid, 23 mapel).
- Durasi sangat seragam: median 60 menit, rata-rata 61,9 menit.

### Jawaban pertanyaan bisnis

| # | Pertanyaan | Temuan utama |
|---|---|---|
| 1 | **Honor tutor per bulan** | Total Jan–21 Okt 2026: honor kotor **Rp198,0 juta**, biaya admin **Rp30,4 juta** (15,4%), honor bersih **Rp167,6 juta**. Tertinggi **September** (kotor Rp32,1 juta), terendah bulan penuh **Maret** (Rp12,2 juta). 2.893 dari 2.899 sesi aktual (99,8%) dibayar. |
| 2 | **Aktivitas tutor** | 26 dari 37 tutor aktif. Teratas: Aisyah (277 sesi), Eka Eriyana (246), Hasna (221), Eka Fitriana (215), Rahmi Ardhiya Mentari (202). **5 tutor menangani 40% sesi, 10 tutor 70,3%.** Tutor aktif per bulan turun dari 18–19 (Jan–Feb) ke 13–14 (Agu–Sep), sehingga beban per tutor naik dari ~19 ke ~31 sesi/bulan. |
| 3 | **Komposisi murid** | 133 dari 193 ID murid (68,9%) aktif di 2026. Terbesar **SD 1–3** (55 ID), lalu SD 4–6 (35), TK (24), SMP (12), PAUD (6), SMA (1). Per kelas: Kelas 1 (25), TK B (17), Kelas 2 (16). |
| 4 | **Murid aktif & baru per bulan** | Murid aktif stabil **37–53 ID/bulan**, terendah Maret. Lonjakan ID baru terbesar di **Juli** (79 → 107 kumulatif), bertepatan dengan tahun ajaran baru (sebagian adalah murid lama yang naik kelas). |
| 5 | **Mata pelajaran** | Terbanyak **Mengaji, Tajwid & Hafalan** (841 sesi), Matematika (690), Calistung (472), Bahasa Inggris (428). Mapel keagamaan total 1.262 sesi-mapel. Matematika naik tajam sejak Juli (puncak 131 di September); Calistung turun sejak Mei. |
| 6 | **Operasional bulanan** | Puncak April (418 sesi), Mei (399), **September (429 sesi; 450 jam)**. Terendah Maret (180) dan Juni (213), kemungkinan karena Ramadan/Idulfitri dan libur kenaikan kelas (perlu dikonfirmasi dengan kalender sekolah). |

### Hasil pemodelan

| # | Model | Hasil | Kesimpulan |
|---|---|---|---|
| 7 | **Klasifikasi** murid tidak aktif bulan depan (*logistic regression*; latih Jan–Apr, uji Jun–Agu) | Akurasi **45,8%** vs *baseline* 58,8%; F1-macro 0,457 vs 0,370. Mengenali 61% murid yang benar-benar tidak aktif, tetapi *precision* hanya 40% | **Belum andal.** Perlu menghubungkan ID murid antar kelas, data historis lebih panjang, dan fitur kalender sekolah |
| 8 | **Forecasting** jumlah sesi bulanan (naive, rata-rata 3 bulan, tren linear; *walk-forward* Jul–Sep) | Naive terbaik: **MAE 72 sesi (MAPE 20,4%)**; tren linear MAE 84,2; rata-rata 3 bulan MAE 98,3 | Prediksi **November 2026 ≈ 429 sesi**. Naive cenderung di bawah aktual saat tren naik; hasil indikatif (hanya 3 bulan uji) |
| 9 | **Clustering** tutor (KMeans; sesi, jam, murid, bulan aktif) | **3 klaster**, silhouette 0,48: aktivitas rendah (16 tutor, rata-rata 54,6 sesi), **tutor inti** (9 tutor, rata-rata 208 sesi, 12 murid, 8,6 bulan aktif), intensif (1 tutor, 152 sesi dalam 2 bulan) | Sebagian besar sesi ditanggung 9 tutor inti |

### Rekomendasi

- **Tambah atau aktifkan kembali tutor** dan ratakan jadwal tutor beraktivitas rendah; prioritaskan retensi tutor inti.
- **Pantau beban tutor**: pada September satu tutor menangani 98 sesi dalam sebulan.
- **Manfaatkan awal tahun ajaran (Juli)** untuk promosi dan pendaftaran ulang murid.
- **Antisipasi bulan sepi** (Ramadan, libur kenaikan kelas) dan bulan sibuk (masa ujian) dalam perencanaan jadwal dan anggaran honor.

### Keluaran notebook

| File | Isi |
|---|---|
| `absensi_clean.csv` | 4.970 sesi bersih (30 kolom) + perhitungan honor |
| `absensi_features.csv` | 4.970 baris fitur aktivitas tutor/murid |
| `absensi_bersih.jsonl` | 2.886 sesi aktual 2026 dalam format `target` + `config` untuk tim AE, tanpa data pribadi |

## Aturan kerja bersama

- Setiap orang bekerja di **folder masing-masing**. File di root (`README.md`, `.gitignore`)
  dipakai bersama — `git pull` dulu sebelum mengubahnya.
- Selalu `git pull` sebelum mulai bekerja, lalu commit & push sedikit-sedikit.
- **ID harus konsisten:** dashboard dan model AI harus memakai `tutor_id`, `student_id`, dan
  `subject_ids` yang sama untuk orang/mapel yang sama, karena model membandingkan sesi berdasarkan ID.

## ⚠️ Data

Data absen berisi catatan les anak-anak yang asli, dan repo ini **publik**.

- Empat CSV di `data/` dan output di `Mumtaz.ipynb` sengaja disimpan di repo agar notebook dan dashboard
  bisa langsung dipakai. Data baru di luar itu dibagikan lewat Google Drive tim.
- Jangan commit file `lookup_*.csv`, `config.local.json`, atau `ai_training/pipeline_colab.ipynb`
  yang masih berisi output (**Edit → Clear all outputs** dulu).
- Karena `data/.gitignore` meng-*ignore* semua isi `data/`, file **baru** di folder itu harus
  ditambahkan dengan `git add -f`. File yang sudah ter-*track* cukup `git add` biasa.
