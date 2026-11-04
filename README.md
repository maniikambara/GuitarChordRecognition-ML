# Klasifikasi Kunci Gitar (Guitar Chord Recognition)

Sistem klasifikasi rekaman audio satu kunci gitar ke dalam lima kelas (C, Am, G, Em, Dm) memakai fitur Chroma dan MFCC dengan classifier K-Nearest Neighbors (KNN) dan Support Vector Machine (SVM). Proyek ini disusun oleh Kelompok 5 untuk mata kuliah Pembelajaran Mesin, Program Studi Informatika, Universitas Udayana, dan mengikuti rancangan pada laporan `Kelompok5-Project1-NIM.docx`.

## Status data dan model

Notebook 01 membaca dataset Kaggle Guitar Chords V3 dari `data/raw/` dan tidak mengunduh apa pun. Bila folder itu belum berisi dataset, unduh dari Kaggle dan ekstrak ke sana (lihat bagian Data). Tidak ada data pengganti: bila dataset tidak ditemukan atau labelnya tidak dikenali, notebook 01 berhenti dengan ringkasan isi folder.

Model, hasil evaluasi, dan basis data dihasilkan dengan menjalankan notebook 01 sampai 03. Jalankan ulang ketiganya secara berurutan setiap kali kode pada `chordlib/` atau isi `data/raw/` berubah, karena notebook 03 menolak berjalan bila sidik jari dataset tidak cocok.

## Struktur proyek

| Berkas | Fungsi |
| --- | --- |
| `chordlib/` | Pustaka inti, satu modul per tahap (lihat tabel berikutnya) |
| `01_data_dan_fitur.ipynb` | Pemuatan data, analisis templat nada, eksplorasi durasi, pra pemrosesan, ekstraksi fitur |
| `02_pelatihan_dan_evaluasi.ipynb` | Pembagian data per sesi rekaman, GridSearchCV, skenario 1 sampai 3, pemilihan model terbaik, confusion matrix, analisis pasangan tertukar, penyimpanan model |
| `03_ketahanan_dan_uji_statistik.ipynb` | Uji konsistensi pipeline, skenario 4 dan 5, uji statistik 5x2 cv |
| `app.py` | Antarmuka Streamlit dengan menu atas: Klasifikasi, Perbandingan Model, dan Riwayat |
| `requirements.txt` | Dependensi Python |

Modul pada `chordlib/` (kebutuhan NF-07 laporan):

| Modul | Isi |
| --- | --- |
| `config.py` | Konfigurasi Tabel 5 laporan, jalur berkas, utilitas JSON |
| `data_loader.py` | Pemuatan dataset, label kunci, sesi rekaman, sumber rekaman, penyimpanan fitur |
| `preprocessing.py` | Normalisasi amplitudo, pemotongan senyap, penyeragaman durasi, pemotongan manual |
| `features.py` | Chroma, MFCC, peringkasan statistik, templat nada |
| `model.py` | Pembagian data, pipeline KNN dan SVM, GridSearchCV, simpan dan muat model |
| `evaluation.py` | Metrik, pasangan tertukar, pemilihan model terbaik, derau, uji 5x2 cv |
| `database.py` | Basis data SQLite sesuai ERD laporan |
| `service.py` | Validasi unggahan dan layanan prediksi |
| `visualization.py` | Plot waveform, kromagram, dan confusion matrix |

Notebook dan aplikasi memakai `import chordlib as cl`, sehingga kode pra pemrosesan dan ekstraksi fitur identik pada saat pelatihan dan saat aplikasi berjalan.

Berkas berikut dibuat saat notebook atau aplikasi dijalankan, bukan bagian dari kode sumber:

| Lokasi | Dibuat oleh | Isi |
| --- | --- | --- |
| `data/processed/fitur.npz`, `data/processed/meta.json` | Notebook 01 | Matriks fitur, label, sesi, sumber, dan metadata dataset |
| `artifacts/klasifikasi_kunci.db` | Notebook 01 dan 02, aplikasi | Basis data SQLite (lihat bagian Basis data) |
| `artifacts/chord_classifier.joblib`, `artifacts/hasil_evaluasi.json` | Notebook 02 | Model terlatih dan hasil evaluasi lengkap |
| `artifacts/hasil_ketahanan.json` | Notebook 03 | Hasil skenario 4, 5, dan uji statistik |

## Instalasi

Dibutuhkan Python 3.10 atau lebih baru. Jalankan perintah berikut dari folder proyek, di dalam lingkungan Python yang aktif (venv atau conda):

```
pip install -r requirements.txt
```

Proyek diuji pada Windows 11 dengan Python 3.10, scikit-learn 1.7, librosa 0.11, dan Streamlit 1.63. Streamlit minimal versi 1.46 karena aplikasi memakai menu navigasi di bagian atas.

## Menjalankan proyek

1. Pastikan dataset ada pada `data/raw/` (lihat bagian Data).
2. Jalankan ketiga notebook secara berurutan. Lewat antarmuka Jupyter, buka setiap notebook dari folder proyek lalu jalankan seluruh selnya:

```
jupyter notebook
```

   Atau jalankan tanpa membuka peramban:

```
jupyter nbconvert --to notebook --execute --inplace 01_data_dan_fitur.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_pelatihan_dan_evaluasi.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_ketahanan_dan_uji_statistik.ipynb
```

3. Jalankan aplikasi dari folder proyek:

```
streamlit run app.py --server.maxUploadSize 10
```

Opsi `--server.maxUploadSize 10` membatasi unggahan di sisi server sebesar 10 MB. Aplikasi juga memeriksa batas ini sendiri.

Pada komputer penguji, notebook 01 selesai dalam sekitar 1 menit, notebook 02 sekitar 30 detik, dan notebook 03 sekitar 1,5 menit. Notebook harus dijalankan dari folder proyek dan berurutan, karena notebook 02 dan 03 membaca keluaran notebook sebelumnya serta memeriksa sidik jari dataset agar data dan pembagiannya konsisten.

## Data

Dataset: Guitar Chords V3 oleh Fabiana Vinci di Kaggle (https://www.kaggle.com/datasets/fabianavinci/guitar-chords-v3). Dataset berisi 1.760 berkas `.wav` dari delapan kunci (Am, Bb, Bdim, C, Dm, Em, F, G), 220 berkas per kunci, yang dimainkan pada 20 gitar asli dan 35 gitar sintetis (GarageBand dan plugin). Proyek ini memakai lima kelas: C, Am, G, Em, Dm, sehingga terpakai 1.100 klip. Halaman dataset mencantumkan lisensi "Unknown"; ketentuan penggunaan mengikuti halaman tersebut.

Ekstrak dataset sehingga folder `Training` dan `Test` bawaan Kaggle berada di dalam `data/raw/`:

```
data/raw/Training/<kunci>/<kunci>_<gitar>_<nomor cara petik>.wav
data/raw/Test/<kunci>/<kunci>_<gitar>_<nomor cara petik>.wav
```

Aturan pengenalan pada `chordlib/data_loader.py`:

1. Label ditentukan dari nama folder terdalam, lalu nama berkas, lalu folder di atasnya, memakai pencocokan token utuh dan tidak peka huruf besar kecil terhadap Am, Bb, Bdim, C, Dm, Em, F, G. Susunan folder lain tetap dikenali selama nama kunci muncul pada jalur berkas.
2. Berkas dari kunci di luar lima kelas (Bb, Bdim, F) disaring. Bila bagian pertama yang diperiksa memuat lebih dari satu nama kunci, berkas dilewati sebagai ambigu. Jumlah masing masing dicetak oleh notebook 01.
3. Sesi rekaman adalah nama gitar pada nama berkas. Satu gitar memainkan setiap kunci dengan empat cara petik, sehingga satu sesi berisi 20 klip pada lima kelas. Nama dinormalkan dan salah ketik pada dataset (misalnya `AcustiicPlug` dan `acusticBG`) diperbaiki agar satu gitar bernama sama pada semua kunci. Hasilnya 55 sesi.
4. Sumber rekaman ditentukan dari nama sesi: nama yang berakhiran `Plug` atau `GB` adalah gitar sintetis (35 sesi, 700 klip), sisanya gitar asli (20 sesi, 400 klip). Angka ini cocok dengan keterangan halaman dataset.
5. Folder `Training` dan `Test` digabung, lalu dibagi ulang 80 : 20 per sesi rekaman dengan stratifikasi kelas dan `random_state` 42. Hasilnya 880 klip latih dari 44 gitar dan 220 klip uji dari 11 gitar, tanpa gitar yang muncul di kedua bagian. Pembagian per sesi mengikuti bagian 3.2.4 laporan: pembagian acak per klip akan menaruh rekaman gitar yang sama pada data latih dan data uji sehingga akurasi tampak lebih tinggi daripada kemampuan generalisasi yang sebenarnya.

Bila dataset berada di luar `data/raw/`, ubah `DATA_DIR` pada notebook 01. Notebook 03 membaca lokasi tersebut dari `data/processed/meta.json`.

## Metode singkat

1. Pra pemrosesan: mono 22.050 Hz, normalisasi amplitudo puncak, pemotongan senyap (top_db 30 dB), penyeragaman durasi ke median durasi klip (3,74 detik pada dataset ini; dipotong atau ditambah nol).
2. Fitur: chroma 12 kelas nada dan 13 koefisien MFCC (n_fft 2048, hop_length 512), diringkas dengan rerata dan simpangan baku menjadi vektor 50 dimensi (24 chroma, 26 MFCC).
3. Standardisasi z-score di dalam `Pipeline`, sehingga hanya dipelajari dari data latih pada setiap lipatan.
4. GridSearchCV dengan validasi silang berstrata lima lipatan per sesi rekaman dan skor F1 macro. Ruang pencarian: KNN 36 kombinasi, SVM 36 kombinasi (Tabel 11 laporan).
5. Pembagian data berstrata 80 : 20 per sesi rekaman dengan `random_state` 42. Data uji tidak dipakai untuk memilih hiperparameter.
6. Model terbaik: F1 macro validasi silang tertinggi. Bila selisih tidak lebih dari 0,01, dipilih akurasi uji yang lebih tinggi, lalu waktu prediksi yang lebih singkat. Ambang 0,01 adalah keputusan implementasi karena laporan tidak menyebut angka.

## Basis data

`artifacts/klasifikasi_kunci.db` adalah basis data SQLite dengan enam tabel sesuai ERD laporan (bagian 3.4.3, Tabel 8). Seluruh relasi satu ke banyak dan kunci asing ditegakkan.

| Tabel | Diisi oleh | Isi setelah ketiga notebook dijalankan |
| --- | --- | --- |
| `kelas_kunci` | Notebook 01 | 5 baris: nama kunci, tipe, nada penyusun |
| `sampel_audio` | Notebook 01 dan 02 | 1.100 baris: jalur berkas, sumber rekaman, durasi, laju sampel, subset latih atau uji |
| `fitur_audio` | Notebook 01 | 3.300 baris: vektor chroma, MFCC, dan gabungan setiap sampel |
| `model_klasifikasi` | Notebook 02 | 6 baris: algoritma, jenis fitur, hiperparameter, skor validasi silang, jalur model |
| `hasil_evaluasi` | Notebook 02 | 6 baris: akurasi, presisi, recall, F1 macro, confusion matrix, waktu latih, waktu prediksi |
| `prediksi` | Aplikasi | Riwayat prediksi pengguna |

`path_model` hanya terisi untuk dua model pada kombinasi fitur terbaik, yaitu yang disimpan ke `chord_classifier.joblib`. Halaman Perbandingan Model membaca `model_klasifikasi` dan `hasil_evaluasi`, dan halaman Riwayat membaca `prediksi`. Nama sesi rekaman tidak termasuk atribut Tabel 8 sehingga disimpan pada `fitur.npz`, bukan pada basis data.

## Hasil

Angka berikut diperoleh dengan menjalankan ketiga notebook pada versi pustaka yang disebut di bagian Instalasi. Nilai selain waktu bersifat tetap karena `random_state` tetap.

| Skenario | Fitur | Algoritma | F1 macro validasi silang | Akurasi uji | F1 macro uji |
| --- | --- | --- | --- | --- | --- |
| 1 | Chroma (24) | KNN | 0,9219 | 0,9818 | 0,9819 |
| 1 | Chroma (24) | SVM | 0,9370 | 0,9818 | 0,9818 |
| 2 | MFCC (26) | KNN | 0,6782 | 0,6818 | 0,6849 |
| 2 | MFCC (26) | SVM | 0,7147 | 0,7273 | 0,7268 |
| 3 | Chroma + MFCC (50) | KNN | 0,9318 | 0,9864 | 0,9864 |
| 3 | Chroma + MFCC (50) | SVM | 0,9512 | 0,9818 | 0,9818 |

Model terbaik menurut kriteria laporan adalah SVM kernel RBF (C 10, gamma scale) dengan fitur gabungan.

| Pengujian | KNN | SVM |
| --- | --- | --- |
| Skenario 4, latih gitar asli dan uji gitar sintetis (akurasi) | 0,8500 | 0,8571 |
| Skenario 4, latih gitar sintetis dan uji gitar asli (akurasi) | 0,8575 | 0,7400 |
| Skenario 5, derau SNR 20 dB (akurasi rerata lima ulangan) | 0,8164 | 0,8036 |
| Skenario 5, derau SNR 10 dB (akurasi rerata lima ulangan) | 0,7327 | 0,7500 |

Uji 5x2 cv pada data latih: t = -16,97 dan p kurang dari 0,0001, dengan akurasi SVM rata rata 0,028 lebih tinggi daripada KNN. Kesalahan pada data uji hanya 3 klip (KNN) dan 4 klip (SVM), sehingga urutan pasangan kunci yang tertukar dan korelasinya dengan jumlah nada bersama tidak dapat ditafsirkan.

## Kesesuaian dengan laporan

| Kebutuhan pada laporan | Implementasi |
| --- | --- |
| FR-01 memuat data dan menyaring lima kelas | `data_loader.load_dataset`, notebook 01 |
| FR-02 pra pemrosesan | `preprocessing.trim_signal`, `finalize_clip`, notebook 01 |
| FR-03 chroma, MFCC, vektor tetap | `features.extract_features`, notebook 01 |
| FR-04 pembagian berstrata dan validasi silang | `model.split_indices`, `cv_splitter`, notebook 02 |
| FR-05 KNN dan SVM dengan GridSearchCV | `model.grid_search`, notebook 02 |
| FR-06 confusion matrix, akurasi, presisi, recall, F1 per kelas dan macro | `evaluation.evaluate_model`, notebook 02 |
| FR-07 perbandingan dan pemilihan model terbaik | `evaluation.select_best`, notebook 02 |
| FR-08 pasangan kunci yang tertukar | `evaluation.confusion_pairs`, notebook 02 |
| FR-09 validasi unggahan .wav | `service.decode_wav_bytes`, `app.py` |
| FR-10 prediksi dengan KNN, SVM, atau model terbaik | `service.classify_upload`, `predict_clip`, `app.py` |
| FR-11 kunci, skor keyakinan, skor kelas, kromagram | halaman Klasifikasi |
| FR-12 riwayat dan perbandingan model | halaman Riwayat dan Perbandingan Model, `database.py` |
| FR-13 simpan dan muat model | `model.save_bundle`, `load_bundle` |
| NF-07 modul terpisah per tahap | paket `chordlib/` |
| Risiko data pertama (bagian 3.2.4), pembagian per kelompok | `data_loader.parse_session`, `model.split_indices` |
| Segmentasi manual (bagian 3.2.3 langkah 5) | `preprocessing.cut_segment`, tidak dijalankan pada alur utama |
| Rancangan basis data (bagian 3.4.3) | `database.py`, enam tabel |
| Rancangan antarmuka (bagian 3.4.5), menu di bagian atas | `st.navigation` pada `app.py` |
| Skenario 1 sampai 3 (Tabel 10) | notebook 02 |
| Skenario 4 (lintas sumber) dan 5 (derau 20 dB dan 10 dB) | notebook 03 |
| Uji statistik validasi silang berulang | uji 5x2 cv, notebook 03 |

Kasus uji TC-01 sampai TC-13 pada Tabel 9: format selain WAV, ukuran 10 MB (diterima) dan lebih dari 10 MB (ditolak), durasi 0,5 detik (diterima) dan 0,4 detik (ditolak), berkas senyap, berkas rusak atau terpotong, klasifikasi tanpa berkas, pilihan model, riwayat, dan perbandingan model ditangani oleh `service.decode_wav_bytes` dan `app.py`. Batas 10 MB dihitung sebagai 10 x 1024 x 1024 byte.

Hal yang berbeda dari teks laporan dan perlu dicatat pada laporan tahap berikutnya:

1. Laporan menyebut pembagian 80 : 20 berstrata (bagian 3.5.2) dan pembagian per kelompok bila metadata sesi tersedia (bagian 3.2.4). Metadata sesi tersedia dari nama berkas, sehingga keduanya diterapkan sekaligus: 80 : 20 berstrata per sesi rekaman.
2. NF-06 menyebut berkas sementara dihapus setelah proses. Aplikasi mendekode unggahan di memori dan tidak pernah menulis berkas sementara.
3. Tabel 8 tidak mencantumkan nama kolom kunci. Implementasi memakai `id_kelas`, `id_sampel`, `id_fitur`, `id_model`, `id_evaluasi`, dan `id_prediksi`.

## Keamanan dan batasan

1. Berkas model memakai format joblib (pickle). Muat hanya berkas yang Anda hasilkan sendiri lewat notebook 02. Jangan memuat `chord_classifier.joblib` dari sumber yang tidak dipercaya.
2. Unggahan divalidasi: ukuran, tanda pengenal RIFF/WAVE (bukan hanya ekstensi), keutuhan berkas, durasi minimal, deteksi senyap, dan nilai sampel yang valid. Berkas didekode di memori dan tidak ditulis ke disk maupun dieksekusi.
3. Riwayat hanya menyimpan nama berkas (dibersihkan dan dipotong 120 karakter), model, kunci prediksi, dan skor, dengan kueri SQL berparameter. Riwayat bersifat bersama untuk seluruh pengguna instans aplikasi yang sama.
4. Skor keyakinan KNN adalah proporsi suara tetangga, sedangkan pada SVM adalah estimasi probabilitas, sehingga keduanya tidak setara langsung. Label SVM ditentukan oleh fungsi keputusan dan pada kasus tertentu dapat berbeda dari skor probabilitas tertinggi.
5. Penyeragaman durasi dengan penambahan nol dapat memengaruhi simpangan baku fitur MFCC pada klip yang lebih pendek dari median. Ini mengikuti rancangan laporan dan perlu diperhatikan saat menafsirkan hasil.
6. Model akhir dilatih pada data latih saja, bukan data latih ditambah data uji, agar angka evaluasi sesuai dengan model yang disimpan.
7. Masukan wajib berupa satu kunci per klip; rekaman yang memuat beberapa kunci harus dipotong manual.
8. Data uji hanya memuat 11 gitar, sehingga akurasi uji peka terhadap gitar mana yang terpilih. F1 macro validasi silang (rerata lima lipatan pada 44 gitar latih) adalah perkiraan yang lebih stabil dan sebaiknya dilaporkan bersama akurasi uji.
9. Pembagian per sesi memisahkan gitar, bukan pemain. Beberapa pemain merekam lebih dari satu gitar, sehingga gaya petik pemain yang sama masih dapat muncul pada data latih dan data uji.
10. Sumber rekaman ditentukan dari pola nama berkas dataset ini. Pada dataset dengan pola nama lain, sesi dan sumber tidak dikenali: setiap berkas menjadi kelompok tersendiri dan skenario 4 dilewati dengan keterangan.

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
