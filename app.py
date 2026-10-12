"""app.py

Antarmuka Streamlit untuk sistem Klasifikasi Kunci Gitar (KNN dan SVM pada
fitur Chroma dan MFCC). Tiga halaman sesuai rancangan antarmuka laporan:
Klasifikasi, Perbandingan Model, dan Riwayat.

Menjalankan (dari folder proyek):
    streamlit run app.py --server.maxUploadSize 10

Aplikasi memuat artifacts/chord_classifier.joblib yang dihasilkan notebook 02.
Seluruh pra pemrosesan dan ekstraksi fitur dipanggil dari chordlib.py, kode yang
sama dengan yang dipakai saat pelatihan.
"""

import sqlite3
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import chordlib as cl

MODEL_CHOICES = {"KNN": "knn", "SVM": "svm", "Model terbaik": "terbaik"}
MAX_MB = cl.MAX_UPLOAD_BYTES // (1024 * 1024)
TIME_TARGET_SECONDS = 5.0

st.set_page_config(page_title="Klasifikasi Kunci Gitar", page_icon=":material/music_note:", layout="wide")


# ---------------------------------------------------------------------------
# Pemuatan sumber daya
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _load_bundle(path_str, mtime):
    """mtime ikut menjadi kunci cache agar model baru dimuat otomatis setelah dilatih ulang."""
    return cl.load_bundle(path_str)


def get_bundle():
    if not cl.MODEL_PATH.exists():
        return None
    return _load_bundle(str(cl.MODEL_PATH), cl.MODEL_PATH.stat().st_mtime)


def read_json_or_none(path):
    if not path.exists():
        return None
    try:
        return cl.load_json(path)
    except (OSError, ValueError):
        return None


def show_figure(fig):
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Halaman Klasifikasi
# ---------------------------------------------------------------------------

def classify(bundle, data, name, model_key):
    """Validasi, prediksi, dan pencatatan riwayat untuk satu berkas."""
    start = time.perf_counter()
    y, sr = cl.decode_wav_bytes(data)
    result = cl.predict_clip(bundle, y, sr, model_key)
    result["waktu_detik"] = time.perf_counter() - start
    result["nama"] = name
    result["riwayat_gagal"] = False
    try:
        cl.add_history(name, cl.ALGO_LABELS[result["model"]], result["kunci"], result["keyakinan"])
    except (sqlite3.Error, OSError):
        result["riwayat_gagal"] = True
    return result


def show_result(result):
    label = cl.ALGO_LABELS[result["model"]]
    st.subheader("Hasil klasifikasi")
    st.text(f"Berkas: {result['nama']}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Kunci prediksi", result["kunci"])
    c2.metric("Skor keyakinan", f"{result['keyakinan']:.1%}")
    c3.metric("Model", label)

    if result["waktu_detik"] > TIME_TARGET_SECONDS:
        st.warning(f"Waktu proses {result['waktu_detik']:.1f} detik melebihi target {TIME_TARGET_SECONDS:.0f} detik.")
    else:
        st.caption(f"Waktu proses dari pra pemrosesan hingga hasil: {result['waktu_detik']:.2f} detik.")
    if result["riwayat_gagal"]:
        st.warning("Hasil tidak dapat dicatat ke riwayat.")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 3))
        cl.plot_waveform(ax, result["klip"], cl.SAMPLE_RATE, "Waveform setelah pra pemrosesan")
        fig.tight_layout()
        show_figure(fig)
    with right:
        fig, ax = plt.subplots(figsize=(5, 3))
        cl.plot_chromagram(ax, result["chroma"], cl.SAMPLE_RATE, "Kromagram")
        fig.tight_layout()
        show_figure(fig)

    st.subheader("Skor setiap kelas")
    scores = pd.DataFrame({"Kunci": list(result["skor"]), "Skor": list(result["skor"].values())})
    st.bar_chart(scores.set_index("Kunci"))
    st.dataframe(scores.sort_values("Skor", ascending=False).round(4), hide_index=True)
    if label == "KNN":
        st.caption("Pada KNN, skor adalah proporsi suara tetangga terdekat (berbobot jarak bila skema distance dipilih).")
    else:
        st.caption(
            "Pada SVM, skor adalah estimasi probabilitas dari probability=True. Skor kedua model tidak setara "
            "langsung dan hanya menunjukkan kepastian relatif di dalam masing masing model."
        )
        if result["label_proba_berbeda"]:
            st.caption("Kunci prediksi ditentukan oleh fungsi keputusan SVM dan dapat berbeda dari skor probabilitas tertinggi.")


def page_classify(bundle):
    st.header("Klasifikasi kunci gitar")
    st.write(
        f"Unggah satu rekaman berformat .wav yang berisi satu kunci gitar (ukuran paling besar {MAX_MB} MB, "
        f"durasi minimal {cl.MIN_DURATION} detik), pilih model, lalu tekan Klasifikasi. "
        f"Kunci yang dikenali: {', '.join(bundle['chords'])}."
    )

    uploaded = st.file_uploader("Berkas rekaman (.wav)", type=None, key="uploader")
    model_label = st.radio("Model", list(MODEL_CHOICES), horizontal=True)

    if st.button("Klasifikasi", type="primary"):
        st.session_state.pop("hasil", None)
        if uploaded is None:
            st.warning("Unggah berkas .wav terlebih dahulu.")
        else:
            try:
                if uploaded.size > cl.MAX_UPLOAD_BYTES:
                    raise cl.AudioValidationError(f"Ukuran berkas melebihi batas {MAX_MB} MB.")
                data = uploaded.getvalue()
                with st.spinner("Memproses audio..."):
                    st.session_state["hasil"] = classify(bundle, data, uploaded.name, MODEL_CHOICES[model_label])
            except cl.AudioValidationError as exc:
                st.error(str(exc))
            except Exception:
                st.error("Terjadi kesalahan saat memproses audio. Coba berkas lain.")

    if "hasil" in st.session_state:
        show_result(st.session_state["hasil"])


# ---------------------------------------------------------------------------
# Halaman Perbandingan Model
# ---------------------------------------------------------------------------

def page_compare(bundle):
    st.header("Perbandingan model")
    ev = read_json_or_none(cl.EVAL_PATH)
    if ev is None:
        st.info("Hasil evaluasi belum tersedia. Jalankan notebook 02_pelatihan_dan_evaluasi.ipynb.")
        return
    if ev.get("fingerprint") != bundle.get("fingerprint"):
        st.warning("Hasil evaluasi tidak berasal dari model yang sedang dimuat. Jalankan ulang notebook 02.")

    best = ev["model_terbaik"]
    st.write(
        f"Model terbaik: {cl.ALGO_LABELS[best['algoritma']]} dengan fitur {cl.FEATURE_LABELS[best['fitur']]}. "
        f"{best['alasan']}"
    )
    split = ev["split"]
    st.caption(f"Data latih {split['n_latih']} klip, data uji {split['n_uji']} klip (pembagian berstrata 80 : 20).")

    tab_metrics, tab_cm, tab_pairs, tab_robust = st.tabs(
        ["Metrik", "Confusion matrix", "Pasangan tertukar", "Ketahanan dan uji statistik"]
    )

    with tab_metrics:
        rows = [
            {
                "Skenario": r["skenario"],
                "Fitur": cl.FEATURE_LABELS[r["fitur"]],
                "Dimensi": r["dimensi"],
                "Algoritma": cl.ALGO_LABELS[r["algoritma"]],
                "F1 macro CV": r["cv_f1_macro"],
                "Akurasi uji": r["accuracy"],
                "Presisi macro": r["precision_macro"],
                "Recall macro": r["recall_macro"],
                "F1 macro uji": r["f1_macro"],
                "Waktu latih (detik)": r["waktu_latih_detik"],
                "Waktu prediksi (ms per klip)": r["waktu_prediksi_ms"],
            }
            for r in ev["skenario"]
        ]
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)

    with tab_cm:
        fs_options = list(cl.FEATURE_SETS)
        fs = st.selectbox(
            "Kombinasi fitur", fs_options, index=fs_options.index(best["fitur"]), format_func=lambda k: cl.FEATURE_LABELS[k]
        )
        cols = st.columns(2)
        for col, algo in zip(cols, ("knn", "svm")):
            row = next(r for r in ev["skenario"] if r["fitur"] == fs and r["algoritma"] == algo)
            with col:
                fig, ax = plt.subplots(figsize=(4.5, 4))
                cl.plot_confusion_matrix(ax, row["confusion_matrix"], ev["chords"], f"{cl.ALGO_LABELS[algo]} (akurasi {row['accuracy']:.3f})")
                fig.tight_layout()
                show_figure(fig)

    with tab_pairs:
        algo = st.radio("Model", ["knn", "svm"], index=["knn", "svm"].index(best["algoritma"]), horizontal=True,
                        format_func=lambda k: cl.ALGO_LABELS[k], key="pairs_algo")
        pairs = pd.DataFrame(ev["pasangan_tertukar"][algo]).rename(columns={
            "pasangan": "Pasangan kunci", "pertukaran": "Jumlah pertukaran",
            "nada_bersama": "Nada bersama", "kemiripan_kosinus": "Kemiripan kosinus templat",
        })
        st.dataframe(pairs, hide_index=True)
        corr = ev["korelasi_pertukaran_nada_bersama"].get(algo)
        total = int(pairs["Jumlah pertukaran"].sum())
        if corr is None or total < 5:
            st.caption("Kesalahan terlalu sedikit atau tidak bervariasi, sehingga korelasi tidak ditafsirkan.")
        else:
            st.caption(f"Korelasi Spearman antara pertukaran dan nada bersama: rho = {corr['rho']:.3f}, p = {corr['p']:.3f}.")

    with tab_robust:
        rb = read_json_or_none(cl.ROBUST_PATH)
        if rb is None:
            st.info("Hasil ketahanan belum tersedia. Jalankan notebook 03_ketahanan_dan_uji_statistik.ipynb.")
        else:
            st.subheader("Skenario 5: derau Gaussian")
            st.dataframe(pd.DataFrame(rb["derau"]).round(4), hide_index=True)
            st.subheader("Skenario 4: pergeseran sumber rekaman")
            if rb["lintas_sumber"]["tersedia"]:
                st.dataframe(pd.DataFrame(rb["lintas_sumber"]["baris"]).round(4), hide_index=True)
            else:
                st.caption(rb["lintas_sumber"]["alasan"])
            st.subheader("Uji statistik 5x2 cv, KNN dibanding SVM")
            t5 = rb["uji_5x2cv"]
            st.write(f"t = {t5['t']:.3f}, p = {t5['p']:.4f}. {t5['kesimpulan']}")


# ---------------------------------------------------------------------------
# Halaman Riwayat
# ---------------------------------------------------------------------------

def page_history():
    st.header("Riwayat prediksi")
    try:
        rows = cl.list_history()
    except (sqlite3.Error, OSError):
        st.error("Riwayat tidak dapat dibaca.")
        return
    if not rows:
        st.info("Belum ada prediksi yang tercatat.")
        return
    df = pd.DataFrame(rows, columns=["Waktu", "Berkas", "Model", "Kunci prediksi", "Keyakinan"])
    df["Keyakinan"] = (df["Keyakinan"] * 100).round(1).astype(str) + " persen"
    st.dataframe(df, hide_index=True)
    st.caption("Urutan dari yang terbaru. Riwayat hanya menyimpan nama berkas, bukan isi audio.")
    confirm = st.checkbox("Saya yakin ingin menghapus seluruh riwayat")
    if st.button("Hapus riwayat", disabled=not confirm):
        cl.clear_history()
        st.rerun()


# ---------------------------------------------------------------------------
# Tata letak utama
# ---------------------------------------------------------------------------

st.title("Klasifikasi Kunci Gitar")
st.caption("KNN dan SVM pada fitur Chroma dan MFCC. Proyek Kelompok 5, mata kuliah Pembelajaran Mesin.")

try:
    bundle = get_bundle()
except Exception:
    st.error("Berkas model rusak atau tidak kompatibel. Jalankan ulang notebook 01 dan 02 untuk melatih ulang.")
    st.stop()

if bundle is None:
    st.error(
        "Model belum tersedia. Jalankan notebook 01_data_dan_fitur.ipynb lalu 02_pelatihan_dan_evaluasi.ipynb "
        "untuk menghasilkan artifacts/chord_classifier.joblib, kemudian muat ulang halaman ini."
    )
    st.stop()

for message in bundle.get("peringatan", []):
    st.warning(message)

with st.sidebar:
    page = st.radio("Halaman", ["Klasifikasi", "Perbandingan Model", "Riwayat"])
    st.divider()
    st.caption("Sumber data pelatihan")
    st.info(bundle["dataset_label"])
    best_key = bundle["model_terbaik"]
    st.caption(
        f"Model terbaik: {cl.ALGO_LABELS[best_key]}, fitur {cl.FEATURE_LABELS[bundle['feature_set']]}. "
        f"Akurasi uji {bundle['models'][best_key]['metrik_uji']['accuracy']:.1%}."
    )

if page == "Klasifikasi":
    page_classify(bundle)
elif page == "Perbandingan Model":
    page_compare(bundle)
else:
    page_history()
