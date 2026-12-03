# Klasifikasi Kunci Gitar

Klasifikasi rekaman satu kunci gitar ke lima kelas (C, Am, G, Em, Dm) dengan KNN dan SVM pada fitur chroma dan MFCC. Proyek Pembelajaran Mesin Kelompok 5, Informatika Universitas Udayana.

## Data

[Guitar Chords V3](https://www.kaggle.com/datasets/fabianavinci/guitar-chords-v3) (Fabiana Vinci), diletakkan di `data/raw/Training` dan `data/raw/Test`. Dipakai 1.100 klip (220 per kelas) dari 55 gitar: 20 asli (400 klip) dan 35 sintetis (700 klip). Kedua folder digabung lalu dibagi 80 : 20 per gitar, jadi 880 klip latih (44 gitar) dan 220 klip uji (11 gitar).

## Struktur

```
chordlib/          config, data_loader, preprocessing, features, model,
                   evaluation, database, service, visualization
01_data_dan_fitur.ipynb
02_pelatihan_dan_evaluasi.ipynb
03_ketahanan_dan_uji_statistik.ipynb
app.py             Streamlit: Klasifikasi, Perbandingan Model, Riwayat
frontend/          antarmuka dari desain Figma (React + Tailwind), build ada di frontend/build
artifacts/         model, hasil evaluasi, basis data SQLite, rekaman contoh
data/processed/    fitur.npz, meta.json
```

## Menjalankan aplikasi

Python 3.10 sampai 3.13. Versi pustaka dikunci karena versi lain (misalnya scikit-learn 1.9) menghasilkan susunan gitar uji yang berbeda dan model tersimpan hanya cocok dengan scikit-learn 1.7.

```
pip install -r requirements.txt
streamlit run app.py
```

Unggahan harus .wav, paling besar 10 MB, durasi 0,5 sampai 30 detik. Aplikasi hanya butuh `chordlib/`, `artifacts/`, `frontend/build/`, dan `.streamlit/`.

## Notebook

Letakkan dataset di `data/raw/Training` dan `data/raw/Test`, lalu pasang dependensi notebook dan jalankan 01, 02, 03 berurutan dengan kernel dari lingkungan yang sama.

```
pip install -r requirements-notebook.txt
```

## Deploy ke Streamlit Community Cloud

1. Push proyek ke repositori GitHub (`data/raw` tidak ikut karena ada di `.gitignore`).
2. Di share.streamlit.io pilih New app, isi repositori, branch, dan `app.py` sebagai berkas utama.
3. Di Advanced settings pilih Python 3.12.

Cloud memakai `requirements.txt` dan `frontend/build` yang sudah ada di repositori, tanpa Node.js. Di cloud riwayat prediksi hanya menampilkan unggahan dari sesi pengunjung itu sendiri, dan isinya hilang saat aplikasi di-restart karena disk cloud tidak permanen.

## Mengubah tampilan

Build antarmuka sudah ada di `frontend/build`. Node.js hanya diperlukan bila tampilan diubah, lalu hasil build ikut di-commit:

```
cd frontend
npm install
npm run build
```

## Metode

- Audio mono 22.050 Hz, normalisasi puncak, potong senyap 30 dB, durasi diseragamkan ke median (3,74 detik).
- Fitur: chroma 12 + MFCC 13, diringkas mean dan std menjadi 50 dimensi.
- GridSearchCV 5 lipatan per gitar, skor F1 macro, 36 kombinasi per algoritma.
- Model terbaik: F1 macro CV tertinggi; bila selisih <= 0,01, yang simpangan baku CV-nya paling kecil. Data uji tidak dipakai untuk memilih.
- Skenario dasar: templat biner kunci yang paling mirip rerata chroma (kemiripan kosinus), tanpa pelatihan.

## Hasil

| Fitur | Algoritma | F1 macro CV | Akurasi uji | F1 macro uji |
| --- | --- | --- | --- | --- |
| Rerata chroma | Templat (dasar) | - | 0,923 | 0,923 |
| Chroma | KNN | 0,922 ± 0,041 | 0,982 | 0,982 |
| Chroma | SVM | 0,937 ± 0,039 | 0,982 | 0,982 |
| MFCC | KNN | 0,678 ± 0,031 | 0,682 | 0,685 |
| MFCC | SVM | 0,715 ± 0,057 | 0,727 | 0,727 |
| Chroma + MFCC | KNN | 0,932 ± 0,042 | 0,986 | 0,986 |
| Chroma + MFCC | SVM | 0,951 ± 0,027 | 0,982 | 0,982 |

Model terbaik SVM RBF (C 10, gamma scale) dengan fitur gabungan.

| Pengujian | KNN | SVM |
| --- | --- | --- |
| Latih asli, uji sintetis | 0,850 | 0,857 |
| Latih sintetis, uji asli | 0,858 | 0,740 |
| Derau SNR 20 dB | 0,816 | 0,804 |
| Derau SNR 10 dB | 0,733 | 0,750 |

- Uji McNemar KNN vs SVM pada data uji: χ² = 0, p = 1,000 (tidak berbeda bermakna).
- Uji 5x2 cv pada data latih: t = -16,97, p < 0,0001 (SVM lebih tinggi rata-rata 0,028).

## Catatan

- Data uji hanya 11 gitar, sehingga akurasi uji ikut dipengaruhi gitar yang terpilih. F1 macro CV lebih stabil.
- Kesalahan pada data uji hanya 3 (KNN) dan 4 (SVM) klip, semuanya dari gitar asli, terlalu sedikit untuk analisis pasangan kunci yang tertukar.
- Skor keyakinan KNN = proporsi bobot tetangga; SVM = jumlah suara one-vs-one / 4 (persamaan 24 dan 33 laporan).
- Basis data mengikuti Tabel 8 laporan; entitas SKENARIO digabung ke kolom `jenis_fitur` pada `model_klasifikasi`.
- `chord_classifier.joblib` berformat pickle, jangan memuat berkas dari sumber yang tidak dipercaya.

## Kelompok 5

Kadek Wina Septhiana (2208561132), I Ketut Manik Ambarawan (2308561017), Jevan Bernard Kaloko (2308561078), Komang Indra Pradnya (2308561114)
