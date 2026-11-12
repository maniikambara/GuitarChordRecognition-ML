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
artifacts/         model, hasil evaluasi, basis data SQLite
data/processed/    fitur.npz, meta.json
```

```
pip install -r requirements.txt
streamlit run app.py --server.maxUploadSize 10
```

Notebook dijalankan berurutan 01, 02, 03.

## Metode

- Audio mono 22.050 Hz, normalisasi puncak, potong senyap 30 dB, durasi diseragamkan ke median (3,74 detik).
- Fitur: chroma 12 + MFCC 13, diringkas mean dan std menjadi 50 dimensi.
- GridSearchCV 5 lipatan per gitar, skor F1 macro, 36 kombinasi per algoritma.
- Model terbaik: F1 macro CV tertinggi; bila selisih <= 0,01, akurasi uji, lalu waktu prediksi.

## Hasil

| Fitur | Algoritma | F1 macro CV | Akurasi uji |
| --- | --- | --- | --- |
| Chroma | KNN | 0,922 | 0,982 |
| Chroma | SVM | 0,937 | 0,982 |
| MFCC | KNN | 0,678 | 0,682 |
| MFCC | SVM | 0,715 | 0,727 |
| Chroma + MFCC | KNN | 0,932 | 0,986 |
| Chroma + MFCC | SVM | 0,951 | 0,982 |

Model terbaik SVM RBF (C 10, gamma scale) dengan fitur gabungan.

| Pengujian | KNN | SVM |
| --- | --- | --- |
| Latih asli, uji sintetis | 0,850 | 0,857 |
| Latih sintetis, uji asli | 0,858 | 0,740 |
| Derau SNR 20 dB | 0,816 | 0,804 |
| Derau SNR 10 dB | 0,733 | 0,750 |

Uji 5x2 cv: t = -16,97, p < 0,0001 (SVM lebih tinggi rata-rata 0,028).

## Catatan

- Data uji hanya 11 gitar, sehingga akurasi uji ikut dipengaruhi gitar yang terpilih. F1 macro CV lebih stabil.
- Kesalahan pada data uji hanya 3 (KNN) dan 4 (SVM) klip, terlalu sedikit untuk analisis pasangan kunci yang tertukar.
- Pembagian dipisah per gitar, bukan per pemain; beberapa pemain merekam lebih dari satu gitar.
- `chord_classifier.joblib` berformat pickle, jangan memuat berkas dari sumber yang tidak dipercaya.

## Kelompok 5

Kadek Wina Septhiana (2208561132), I Ketut Manik Ambarawan (2308561017), Jevan Bernard Kaloko (2308561078), Komang Indra Pradnya (2308561114)
