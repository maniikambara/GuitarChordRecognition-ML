# Klasifikasi Kunci Gitar (Guitar Chord Recognition)

Sistem klasifikasi rekaman audio satu kunci gitar ke dalam lima kelas (C, Am, G, Em, Dm) memakai fitur Chroma dan MFCC dengan classifier K-Nearest Neighbors (KNN) dan Support Vector Machine (SVM). Proyek ini disusun oleh Kelompok 5 untuk mata kuliah Pembelajaran Mesin, Program Studi Informatika, Universitas Udayana, dan mengikuti rancangan pada laporan `Kelompok5-Project1-NIM.docx`.

## Status data dan model

Proyek ini memakai dataset Kaggle Guitar Chords V3 secara langsung. Dataset tidak disertakan dan tidak diunduh otomatis: letakkan dataset yang sudah Anda unduh pada `data/raw/` sebelum menjalankan notebook 01. Repositori ini juga tidak menyertakan model terlatih; model dihasilkan dengan menjalankan notebook 01 dan 02 pada mesin Anda. Tidak ada data pengganti: bila dataset tidak ditemukan atau labelnya tidak dikenali, notebook 01 berhenti dengan ringkasan isi folder.

## Struktur proyek

| Berkas | Fungsi |
| --- | --- |
| `chordlib.py` | Pustaka inti: konfigurasi, pra pemrosesan, validasi unggahan, ekstraksi fitur, pemuatan dataset Kaggle, pencarian hiperparameter, evaluasi, uji statistik, penyimpanan model, prediksi, riwayat SQLite, dan fungsi visualisasi |
| `01_data_dan_fitur.ipynb` | Pemuatan data, analisis templat nada, eksplorasi durasi, pra pemrosesan, ekstraksi fitur |
| `02_pelatihan_dan_evaluasi.ipynb` | Pembagian data, GridSearchCV, skenario 1 sampai 3, pemilihan model terbaik, confusion matrix, analisis pasangan tertukar, penyimpanan model |
| `03_ketahanan_dan_uji_statistik.ipynb` | Uji konsistensi pipeline, skenario 4 dan 5, uji statistik 5x2 cv |
| `app.py` | Frontend Streamlit dengan halaman Klasifikasi, Perbandingan Model, dan Riwayat |
| `requirements.txt` | Dependensi Python |

Notebook dan aplikasi mengimpor `chordlib.py`, sehingga kode pra pemrosesan dan ekstraksi fitur identik pada saat pelatihan dan saat aplikasi berjalan.

Berkas berikut dibuat saat notebook atau aplikasi dijalankan, bukan bagian dari kode sumber:

| Lokasi | Dibuat oleh | Isi |
| --- | --- | --- |
| `data/processed/fitur.npz`, `data/processed/meta.json` | Notebook 01 | Matriks fitur dan metadata dataset |
| `artifacts/chord_classifier.joblib`, `artifacts/hasil_evaluasi.json` | Notebook 02 | Model terlatih dan hasil evaluasi |
| `artifacts/hasil_ketahanan.json` | Notebook 03 | Hasil skenario 4, 5, dan uji statistik |
| `artifacts/riwayat_prediksi.db` | Aplikasi | Riwayat prediksi (SQLite) |

## Instalasi

Dibutuhkan Python 3.10 atau lebih baru.

```
pip install -r requirements.txt
```

## Menjalankan proyek

1. Letakkan dataset yang sudah diunduh pada `data/raw/` (lihat bagian Data).
2. Jalankan seluruh sel `01_data_dan_fitur.ipynb`.
3. Jalankan seluruh sel `02_pelatihan_dan_evaluasi.ipynb`.
4. Jalankan seluruh sel `03_ketahanan_dan_uji_statistik.ipynb` (melengkapi halaman Perbandingan Model).
5. Jalankan aplikasi dari folder proyek:

```
streamlit run app.py --server.maxUploadSize 10
```

Opsi `--server.maxUploadSize 10` membatasi unggahan di sisi server sebesar 10 MB. Aplikasi juga memeriksa batas ini sendiri.

Notebook harus dijalankan dari folder proyek (Jupyter melakukannya secara bawaan bila dibuka dari folder ini) dan berurutan, karena notebook 02 dan 03 membaca keluaran notebook sebelumnya serta memeriksa sidik jari dataset agar data dan pembagiannya konsisten.

## Data

Dataset: Guitar Chords V3 oleh Fabiana Vinci di Kaggle (https://www.kaggle.com/datasets/fabianavinci/guitar-chords-v3). Dataset berisi delapan kunci (Am, Bb, Bdim, C, Dm, Em, F, G) dari gitar asli dan gitar sintetis. Proyek ini memakai lima kelas: C, Am, G, Em, Dm. Ketentuan lisensi dan penggunaan mengikuti halaman dataset di Kaggle.

Struktur folder dataset tidak diasumsikan kaku. Folder dapat diletakkan langsung atau bersarang di dalam `data/raw/`. Aturan pengenalan label:

1. Label ditentukan dari nama folder terdalam, lalu nama berkas, lalu folder di atasnya, memakai pencocokan token utuh dan tidak peka huruf besar kecil terhadap Am, Bb, Bdim, C, Dm, Em, F, G.
2. Berkas dari kunci di luar lima kelas (Bb, Bdim, F) disaring.
3. Bila bagian pertama yang diperiksa memuat lebih dari satu nama kunci, berkas dilewati sebagai ambigu. Berkas tanpa nama kunci dihitung sebagai tanpa label.
4. Jumlah masing masing, beserta contoh jalur berkasnya, dicetak oleh notebook 01.
5. Bila dataset sudah terbagi menjadi folder latih dan uji, seluruh berkas digabung lalu dibagi ulang dengan pembagian berstrata 80 : 20 yang sama untuk semua model.
6. Sumber rekaman (asli atau sintetis) diduga dari kata kunci seperti real atau synthetic pada jalur berkas. Bila tidak ditemukan, skenario 4 dilewati dengan keterangan, dan skenario lain tidak terpengaruh.

Bila dataset berada di luar `data/raw/`, ubah `DATA_DIR` pada notebook 01. Notebook 03 membaca lokasi tersebut dari `data/processed/meta.json`.

## Metode singkat

1. Pra pemrosesan: mono 22.050 Hz, normalisasi amplitudo puncak, pemotongan senyap (top_db 30 dB), penyeragaman durasi ke median durasi klip (dipotong atau ditambah nol).
2. Fitur: chroma 12 kelas nada dan 13 koefisien MFCC (n_fft 2048, hop_length 512), diringkas dengan rerata dan simpangan baku menjadi vektor 50 dimensi (24 chroma, 26 MFCC).
3. Standardisasi z-score di dalam `Pipeline`, sehingga hanya dipelajari dari data latih pada setiap lipatan.
4. GridSearchCV dengan validasi silang berstrata lima lipatan dan skor F1 macro. Ruang pencarian: KNN 36 kombinasi, SVM 36 kombinasi (Tabel 11 laporan).
5. Pembagian data berstrata 80 : 20 dengan `random_state` 42. Data uji tidak dipakai untuk memilih hiperparameter.
6. Model terbaik: F1 macro validasi silang tertinggi. Bila selisih tidak lebih dari 0,01, dipilih akurasi uji yang lebih tinggi, lalu waktu prediksi yang lebih singkat. Ambang 0,01 adalah keputusan implementasi karena laporan tidak menyebut angka.

## Kesesuaian dengan laporan

| Kebutuhan pada laporan | Implementasi |
| --- | --- |
| FR-01 memuat data dan menyaring lima kelas | `chordlib.load_dataset`, notebook 01 |
| FR-02 pra pemrosesan | `chordlib.trim_signal`, `finalize_clip`, notebook 01 |
| FR-03 chroma, MFCC, vektor tetap | `chordlib.extract_features`, notebook 01 |
| FR-04 pembagian berstrata dan validasi silang | `chordlib.split_indices`, `cv_splitter`, notebook 02 |
| FR-05 KNN dan SVM dengan GridSearchCV | `chordlib.grid_search`, notebook 02 |
| FR-06 confusion matrix, akurasi, presisi, recall, F1 per kelas dan macro | `chordlib.evaluate_model`, notebook 02 |
| FR-07 perbandingan dan pemilihan model terbaik | `chordlib.select_best`, notebook 02 |
| FR-08 pasangan kunci yang tertukar | `chordlib.confusion_pairs`, notebook 02 |
| FR-09 validasi unggahan .wav | `chordlib.decode_wav_bytes`, `app.py` |
| FR-10 prediksi dengan KNN, SVM, atau model terbaik | `chordlib.predict_clip`, `app.py` |
| FR-11 kunci, skor keyakinan, skor kelas, kromagram | halaman Klasifikasi |
| FR-12 riwayat dan perbandingan model | halaman Riwayat dan Perbandingan Model, SQLite |
| FR-13 simpan dan muat model | `chordlib.save_bundle`, `load_bundle` |
| Skenario 1 sampai 3 (Tabel 10) | notebook 02 |
| Skenario 4 (lintas sumber) dan 5 (derau 20 dB dan 10 dB) | notebook 03 |
| Uji statistik validasi silang berulang | uji 5x2 cv, notebook 03 |

Kasus uji TC-01 sampai TC-13 pada Tabel 9: format selain WAV, ukuran 10 MB (diterima) dan lebih dari 10 MB (ditolak), durasi 0,5 detik (diterima) dan 0,4 detik (ditolak), berkas senyap atau rusak, klasifikasi tanpa berkas, pilihan model, riwayat, dan perbandingan model ditangani oleh `decode_wav_bytes` dan `app.py`. Batas 10 MB dihitung sebagai 10 x 1024 x 1024 byte.

Perbedaan antara laporan dan implementasi yang perlu disesuaikan pada teks laporan: laporan menyebut modul terpisah seperti `data_loader.py` (bagian 3.2.1 dan 3.2.2) dan modul per tahap (NF-07), sedangkan implementasi memilih satu pustaka `chordlib.py` ditambah tiga notebook per tahap. Rancangan antarmuka pada laporan memakai menu di bagian atas, sedangkan aplikasi memakai pemilih halaman di sidebar.

## Keamanan dan batasan

1. Berkas model memakai format joblib (pickle). Muat hanya berkas yang Anda hasilkan sendiri lewat notebook 02. Jangan memuat `chord_classifier.joblib` dari sumber yang tidak dipercaya.
2. Unggahan divalidasi: ukuran, tanda pengenal RIFF/WAVE (bukan hanya ekstensi), durasi minimal, deteksi senyap, dan nilai sampel yang valid. Berkas didekode di memori dan tidak ditulis ke disk maupun dieksekusi.
3. Riwayat hanya menyimpan nama berkas (dibersihkan dan dipotong 120 karakter), nama model, kunci prediksi, dan skor, dengan kueri SQL berparameter. Riwayat bersifat bersama untuk seluruh pengguna instans aplikasi yang sama.
4. Skor keyakinan KNN adalah proporsi suara tetangga, sedangkan pada SVM adalah estimasi probabilitas, sehingga keduanya tidak setara langsung. Label SVM ditentukan oleh fungsi keputusan dan pada kasus tertentu dapat berbeda dari skor probabilitas tertinggi.
5. Penyeragaman durasi dengan penambahan nol dapat memengaruhi simpangan baku fitur MFCC pada klip yang lebih pendek dari median. Ini mengikuti rancangan laporan dan perlu diperhatikan saat menafsirkan hasil.
6. Model akhir dilatih pada data latih saja, bukan data latih ditambah data uji, agar angka evaluasi sesuai dengan model yang disimpan.
7. Masukan wajib berupa satu kunci per klip; rekaman yang memuat beberapa kunci harus dipotong manual.

## Pustaka

[1] N. B. Korade et al., "Intelligent guitar chord recognition using spectrogram-based feature extraction and AlexNet architecture for categorization," Int. J. Adv. Comput. Sci. Appl., vol. 16, no. 4, hlm. 758 sampai 767, 2025.

[2] R. Bade, S. Thapa, R. Risav, S. Bhandari, dan S. Satyal, "Chord classification using machine learning," KEC J. Sci. Eng., vol. 10, no. 1, hlm. 55 sampai 66, Mei 2026, doi: 10.3126/kjse.v10i1.93848.

[3] S. Raschka, "Model evaluation, model selection, and algorithm selection in machine learning," arXiv:1811.12808, Nov. 2018.

[4] A. Géron, Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, edisi ke-3. Sebastopol, CA, USA: O'Reilly Media, 2023.

[5] F. Vinci, "Guitar Chords V3," Kaggle. https://www.kaggle.com/datasets/fabianavinci/guitar-chords-v3

[6] librosa development team, dokumentasi librosa.effects.trim, librosa.feature.chroma_stft, dan librosa.feature.mfcc. https://librosa.org

[7] scikit-learn developers, dokumentasi KNeighborsClassifier, SVC, dan GridSearchCV. https://scikit-learn.org

Daftar pustaka lengkap tersedia pada laporan.

## Penyusun

Kelompok 5, Program Studi Informatika, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Udayana, 2026.

1. Kadek Wina Septhiana (2208561132)
2. I Ketut Manik Ambarawan (2308561017)
3. Jevan Bernard Kaloko (2308561078)
4. Komang Indra Pradnya (2308561114)
