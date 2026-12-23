# Proyek UAS Analisis Data Multivariat

Judul : PENGELOMPOKAN KABUPATEN/KOTA DI INDONESIA BERDASARKAN DIMENSI KETAHANAN PANGAN MENGGUNAKAN EMPAT ALGORITMA CLUSTERING TAHUN 2024–2026

Link Dataset : https://data.go.id/dataset/dataset/indeks-ketahanan-pangan-ikp-tingkat-kabupaten-kota-tahun-2024-2026-12-indikator

Kelompok 9 : Clustering

Anggota Kelompok :
- Narendra Farel Arivanto (25032014029)
- Nadhif Dafa Aditra (25032014029)

# FoodCluster AI — Streamlit Dashboard

Aplikasi interaktif untuk menampilkan hasil penelitian clustering ketahanan pangan kabupaten/kota Indonesia periode 2024–2026.

## Isi aplikasi

- Dashboard ringkasan penelitian
- Dataset dengan pencarian dan filter
- Eksplorasi statistik, histogram, boxplot, scatter plot, korelasi, dan indikasi outlier IQR
- Visualisasi PCA dan hasil empat algoritma per tahun
- Perbandingan hasil data penuh dan peringkat rata-rata bootstrap
- Pencarian profil kabupaten/kota berdasarkan label K-Means
- Hasil Friedman dan seluruh 72 pasangan Wilcoxon-Holm
- Ringkasan MANOVA satu-sampel
- Unduhan laporan PDF, notebook asli, dan tabel CSV

## Menjalankan secara lokal di Windows

Buka terminal pada folder `FoodCluster_AI_Streamlit`, lalu jalankan:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Jika PowerShell memblokir aktivasi virtual environment, jalankan perintah berikut pada terminal yang sama:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Deploy menggunakan Streamlit Community Cloud

1. Buat repository GitHub baru.
2. Upload seluruh isi folder ini ke root repository.
3. Buka Streamlit Community Cloud dan hubungkan akun GitHub.
4. Pilih repository, branch, dan file utama `app.py`.
5. Deploy aplikasi.

Pastikan folder `data`, `outputs`, `notebooks`, `reports`, dan `.streamlit` ikut diunggah. Jangan hanya mengunggah `app.py`.

Aplikasi Streamlit berjalan sebagai aplikasi terpisah. Aplikasi menerapkan kembali konfigurasi model final yang sama dengan notebook:

- K-Means: `k=2` pada 2024, 2025, dan 2026; `n_init=20`, `random_state=42`.
- Hierarchical: `k=2`, Ward linkage.
- GMM: `components=2`, covariance full, `n_init=5`, `reg_covar=1e-6`, `random_state=42`.
- DBSCAN: parameter `eps` final per tahun dan `min_samples=5`.

StandardScaler dipasang pada gabungan data 2024–2026, sedangkan PCA digunakan untuk visualisasi saja. Ringkasan bootstrap, Friedman, Wilcoxon-Holm, profil cluster, dan pencocokan centroid yang tersimpan di folder `outputs` berasal dari keluaran notebook.
