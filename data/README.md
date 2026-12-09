# data/ — Dataset Absensi Bimbel Mumtaz

Folder ini menyimpan file CSV yang dipakai oleh notebook analisis (`Mumtaz.ipynb`) dan
dashboard Streamlit (`dashboard_data/app.py`).

> ⚠️ **Catatan Git:** `data/.gitignore` meng-*ignore* semua isi folder ini (`*`). Keempat CSV di bawah
> dan README ini sengaja disimpan di repo (sudah ter-*track*), jadi perubahan pada file-file ini cukup
> `git add` biasa. File **baru** di folder ini harus ditambahkan dengan `git add -f`.
> Repo ini publik dan CSV berisi nama tutor, nama murid, serta sekolah.

## Daftar file

| File | Baris | Kolom | Peran | Dipakai oleh |
|---|---:|---:|---|---|
| `absensi_gabungan.csv` | 5.301 | 15 | Data **mentah** gabungan absensi 2025 + 2026 | `Mumtaz.ipynb` (input), dashboard (tab *Raw*, audit parsing durasi) |
| `absensi_clean.csv` | 5.024 | 31 | Data **bersih** + fitur honor & aktivitas | Dashboard (sumber utama semua grafik & model) |
| `fs_makasih.csv` | 5.024 | 13 | Tabel datar per sesi dengan nama (bukan ID) + ringkasan aktivitas | Dashboard (wajib ada saat start) |
| `fs_pertumbuhan_murid_bulanan.csv` | 24 | 5 | Rekap murid aktif per bulan, Jan 2025 – Des 2026 | Dashboard (bagian *Pertumbuhan jumlah siswa*) |

Rentang tanggal les: **5 Februari 2025 – 21 Oktober 2026** (Oktober 2026 parsial).

## Alur data

```
absensi_gabungan.csv ─┐
master_murid.csv      │
master_tutor.csv      ├─► Mumtaz.ipynb ─► absensi_clean.csv* ─────────┐
master_subjects.csv   │   (Colab)         (+ absensi_features.csv,    │
tarif_gaji.csv       ─┘                    absensi_bersih.jsonl       ├─► dashboard_data/app.py
                                           di hasil_capstone.zip)     │
                       (skrip belum ada di repo) ─► fs_makasih.csv,   │
                                                    fs_pertumbuhan_… ─┘
```

\* lihat catatan di bawah tentang perbedaan versi.

- File master (`master_murid.csv`, `master_tutor.csv`, `master_subjects.csv`) dan `tarif_gaji.csv`
  **tidak ada** di folder ini; ambil dari Google Drive tim bila ingin menjalankan ulang notebook.
- `absensi_clean.csv` di repo **bukan** hasil langsung `Mumtaz.ipynb` versi sekarang. Ekspor notebook
  berisi 4.970 baris dan 30 kolom (tanpa `sumber_pendaftaran`), sedangkan file di repo berisi 5.024 baris
  dan 31 kolom. `sumber_pendaftaran` dibutuhkan dashboard, jadi jangan menimpa file ini dengan ekspor
  notebook tanpa menambahkan kolom tersebut.

## Kamus kolom

### `absensi_gabungan.csv` (mentah)

| Kolom | Keterangan |
|---|---|
| `id` | ID sesi (UUID tanpa tanda hubung) |
| `submitted_at` | Waktu tutor mengirim absen (lokal, `YYYY-MM-DD HH:MM:SS.ffffff`) |
| `nama_tutor`, `tutor_id` | Nama dan UUID tutor |
| `nama_murid`, `student_id` | Nama dan UUID murid. **Satu anak punya ID berbeda per kelas.** 9 baris `student_id` kosong |
| `kelas` | `PAUD`, `Belum Sekolah`, `TK A`, `TK B`, `Kelas 1` … `Kelas 10` |
| `asal_sekolah` | Sekolah murid |
| `sumber_pendaftaran` | `Instagram`, `TikTok`, `WhatsApp`, `Teman`, `Lainnya` |
| `mata_pelajaran`, `subject_id` | Nama dan UUID mapel (bisa lebih dari satu per sesi) |
| `tanggal_les` | Tanggal les. Ada nilai yang tidak wajar (mis. tahun `0097`) |
| `durasi_les` | Teks jam les bebas: `14.00 - 15.00`, `16-17`, `18:05:19:05`, `15.00-17.00, lanjut 19.00-20.00`, dll. 1 baris kosong |
| `dokumentasi` | URL bukti les (*dummy*, tidak dipakai analisis) |
| `tahun` | Tahun sumber file absen (2025 / 2026) |

### `absensi_clean.csv` (bersih, tanpa nilai kosong)

| Kelompok | Kolom | Keterangan |
|---|---|---|
| Identitas | `id`, `tutor_id`, `student_id`, `subject_ids` | UUID **dengan** tanda hubung. `subject_ids` = list JSON |
| Nama | `nama_tutor`, `nama_murid`, `asal_sekolah`, `sumber_pendaftaran`, `nama_mata_pelajaran` | `nama_mata_pelajaran` = list JSON, urutan sama dengan `subject_ids` |
| Waktu | `lesson_date` (`YYYY-MM-DD`), `source_year`, `year`, `month`, `month_year` (`YYYY-MM`), `day_of_week` (Senin…Minggu) | `source_year` = tahun file asal; bisa beda dengan `year` |
| Jam | `start_time` (`HH:MM`), `duration_minutes`, `duration_hours`, `duration_normalized` (`HH:MM-HH:MM`) | Hasil parsing `durasi_les` |
| Lain | `submitted_at` (UTC, ISO 8601), `education_level` (jenjang/kelas), `subject_count` | |
| Honor | `tariff_hourly_rate_idr`, `billable_hours`, `gross_pay_idr`, `admin_fee_idr`, `net_pay_idr` | Lihat aturan di bawah |
| Aktivitas | `tutor_sessions_to_date`, `student_sessions_to_date` | Urutan sesi kumulatif tutor/murid berdasarkan tanggal |
| | `month_sessions_for_tutor`, `month_sessions_for_student` | Jumlah sesi tutor/murid di bulan yang sama |

**Aturan honor** (dari `Mumtaz.ipynb`):

- Tarif per jam menurut jenjang: PAUD & TK Rp40.000 · SD 1–3 Rp60.000 · SD 4–6 Rp80.000 · SMP Rp100.000 · SMA Rp120.000.
- `billable_hours`: < 30 menit tidak dibayar (baris tidak masuk CSV ini) · 30–59 menit = 1 jam ·
  ≥ 60 menit = jam penuh + 0,5 bila sisa ≥ 30 menit (89 → 1; 90 → 1,5; 150 → 2,5).
- `admin_fee_idr` = Rp10.000 × `billable_hours` dibulatkan ke atas.
- `gross_pay_idr` = tarif × `billable_hours`; `net_pay_idr` = `gross_pay_idr` − `admin_fee_idr`.

### `fs_makasih.csv`

`nama_tutor, nama_murid, kelas, asal_sekolah, mata_pelajaran, materi, tanggal_les, jam_mulai, jam_selesai, sumber_pendaftaran, jumlah_sesi_tutor, jumlah_murid_aktif_bulanan, pertumbuhan_murid_vs_bulan_lalu`

Satu baris per sesi (jumlah baris sama dengan `absensi_clean.csv`), memakai nama (bukan ID).
Kolom `materi` saat ini **kosong semua**. `jumlah_sesi_tutor` = total sesi tutor tsb.;
dua kolom terakhir diambil dari rekap bulanan di bawah sesuai bulan les.

### `fs_pertumbuhan_murid_bulanan.csv`

| Kolom | Keterangan |
|---|---|
| `bulan_les` | `YYYY-MM`, Januari 2025 – Desember 2026 (24 bulan) |
| `jumlah_sesi_tercatat` | Jumlah sesi pada bulan tsb. |
| `jumlah_murid_aktif_bulanan` | Jumlah ID murid unik yang les pada bulan tsb. (kosong bila belum ada sesi) |
| `pertumbuhan_murid_vs_bulan_lalu` | Selisih murid aktif dengan bulan sebelumnya |
| `status_data` | `Ada sesi tercatat` / `Belum ada sesi tercatat` |

## Catatan penting

- **Nama folder:** `Mumtaz.ipynb` dan `dashboard_data/app.py` membaca file langsung dari `data/`
  (huruf kecil). Jangan ganti menjadi `Data/`, karena di Linux (termasuk Streamlit Community Cloud)
  dashboard akan gagal dengan pesan *"File dataset dashboard belum ditemukan"*.
- **ID harus konsisten** dengan `ai_training/` dan dashboard web (`tutor_id`, `student_id`, `subject_ids`).
- Jumlah murid dihitung per **ID murid**, artinya "identitas murid per kelas", bukan jumlah anak.
- Subfolder `data/raw/` dan `data/ai_training/` (dipakai `ai_training/`, lihat README root) dibuat di
  laptop masing-masing dan tidak ikut repo.
