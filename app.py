import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import chordlib as cl

MODEL_CHOICES = {"KNN": "knn", "SVM": "svm", "Model terbaik": "terbaik"}
MAX_MB = cl.MAX_UPLOAD_BYTES // 2**20
TIME_TARGET_SECONDS = 5.0

st.set_page_config(page_title="Klasifikasi Kunci Gitar", page_icon=":material/music_note:", layout="wide")


@st.cache_resource(show_spinner=False)
def _load_bundle(path_str, mtime):
    # mtime ikut jadi kunci cache supaya model baru langsung terbaca
    return cl.load_bundle(path_str)


def get_bundle():
    if not cl.MODEL_PATH.exists():
        return None
    return _load_bundle(str(cl.MODEL_PATH), cl.MODEL_PATH.stat().st_mtime)


def read_json_or_none(path):
    try:
        return cl.load_json(path)
    except (OSError, ValueError):
        return None


def show_figure(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_result(result):
    label = cl.ALGO_LABELS[result["model"]]
    st.subheader("Hasil klasifikasi")
    st.text(f"Berkas: {result['nama']}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Kunci prediksi", result["kunci"])
    c2.metric("Skor keyakinan", f"{result['keyakinan']:.1%}")
    c3.metric("Model", label)

    if result["waktu_detik"] > TIME_TARGET_SECONDS:
        st.warning(f"Waktu proses {result['waktu_detik']:.1f} detik, melebihi target {TIME_TARGET_SECONDS:.0f} detik.")
    else:
        st.caption(f"Waktu proses: {result['waktu_detik']:.2f} detik.")
    if result["riwayat_gagal"]:
        st.warning("Hasil tidak tercatat ke riwayat.")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 3))
        cl.plot_waveform(ax, result["klip"], cl.SAMPLE_RATE, "Waveform setelah pra pemrosesan")
        show_figure(fig)
    with right:
        fig, ax = plt.subplots(figsize=(5, 3))
        cl.plot_chromagram(ax, result["chroma"], cl.SAMPLE_RATE, "Kromagram")
        show_figure(fig)

    st.subheader("Skor setiap kelas")
    scores = pd.DataFrame({"Kunci": list(result["skor"]), "Skor": list(result["skor"].values())})
    st.bar_chart(scores.set_index("Kunci"))
    st.dataframe(scores.sort_values("Skor", ascending=False).round(4), hide_index=True)
    if label == "KNN":
        st.caption("Skor KNN = proporsi suara tetangga terdekat.")
    else:
        st.caption("Skor SVM = estimasi probabilitas, tidak bisa dibandingkan langsung dengan skor KNN.")
        if result["label_proba_berbeda"]:
            st.caption("Label SVM diambil dari fungsi keputusan, jadi bisa berbeda dari probabilitas tertinggi.")


def page_classify():
    st.header("Klasifikasi kunci gitar")
    st.write(
        f"Unggah rekaman .wav berisi satu kunci (maks. {MAX_MB} MB, min. {cl.MIN_DURATION} detik). "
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
                with st.spinner("Memproses audio..."):
                    st.session_state["hasil"] = cl.classify_upload(
                        bundle, uploaded.getvalue(), uploaded.name, MODEL_CHOICES[model_label]
                    )
            except cl.AudioValidationError as exc:
                st.error(str(exc))
            except Exception:
                st.error("Terjadi kesalahan saat memproses audio. Coba berkas lain.")

    if "hasil" in st.session_state:
        show_result(st.session_state["hasil"])


def page_compare():
    st.header("Perbandingan model")
    try:
        rows = cl.load_model_results()
        n_split = cl.subset_counts()
    except (sqlite3.Error, OSError, KeyError, ValueError):
        st.error("Hasil evaluasi di basis data tidak bisa dibaca. Jalankan ulang notebook 02.")
        return
    by_key = {(r["fitur"], r["algoritma"]): r for r in rows}
    fs_star, best_algo = bundle["feature_set"], bundle["model_terbaik"]
    if not all((fs_star, algo) in by_key for algo in cl.ALGO_LABELS):
        st.info("Hasil evaluasi belum ada. Jalankan notebook 02.")
        return

    st.write(f"Model terbaik: {cl.ALGO_LABELS[best_algo]}, fitur {cl.FEATURE_LABELS[fs_star]}. {bundle.get('alasan', '')}")
    st.caption(f"Data latih {n_split['latih']} klip, data uji {n_split['uji']} klip (80 : 20 per sesi rekaman).")

    tab_metrics, tab_cm, tab_pairs, tab_robust = st.tabs(
        ["Metrik", "Confusion matrix", "Pasangan tertukar", "Ketahanan dan uji statistik"]
    )

    with tab_metrics:
        table = pd.DataFrame(rows).rename(columns={
            "skenario": "Skenario", "dimensi": "Dimensi", "cv_f1_macro": "F1 macro CV", "accuracy": "Akurasi uji",
            "precision_macro": "Presisi macro", "recall_macro": "Recall macro", "f1_macro": "F1 macro uji",
            "waktu_latih_detik": "Waktu latih (detik)", "waktu_prediksi_ms": "Waktu prediksi (ms/klip)",
        })
        table.insert(1, "Fitur", table.pop("fitur").map(cl.FEATURE_LABELS))
        table.insert(3, "Algoritma", table.pop("algoritma").map(cl.ALGO_LABELS))
        st.dataframe(table.drop(columns=["best_params", "path_model", "confusion_matrix"]).round(4), hide_index=True)

    with tab_cm:
        fs_options = [fs for fs in cl.FEATURE_SETS if any((fs, a) in by_key for a in cl.ALGO_LABELS)]
        fs = st.selectbox("Kombinasi fitur", fs_options, index=fs_options.index(fs_star),
                          format_func=cl.FEATURE_LABELS.get)
        for col, algo in zip(st.columns(2), cl.ALGO_LABELS):
            row = by_key.get((fs, algo))
            if row is None:
                continue
            with col:
                fig, ax = plt.subplots(figsize=(4.5, 4))
                cl.plot_confusion_matrix(ax, row["confusion_matrix"], bundle["chords"],
                                         f"{cl.ALGO_LABELS[algo]} (akurasi {row['accuracy']:.3f})")
                show_figure(fig)

    with tab_pairs:
        algos = list(cl.ALGO_LABELS)
        algo = st.radio("Model", algos, index=algos.index(best_algo), horizontal=True,
                        format_func=cl.ALGO_LABELS.get, key="pairs_algo")
        pair_rows = cl.confusion_pairs(by_key[(fs_star, algo)]["confusion_matrix"], bundle["chords"])
        st.dataframe(pd.DataFrame(pair_rows).rename(columns={
            "pasangan": "Pasangan kunci", "pertukaran": "Jumlah pertukaran",
            "nada_bersama": "Nada bersama", "kemiripan_kosinus": "Kemiripan kosinus templat",
        }), hide_index=True)
        corr = cl.pairs_correlation(pair_rows)
        if corr is None or sum(p["pertukaran"] for p in pair_rows) < 5:
            st.caption("Kesalahan terlalu sedikit, korelasi tidak ditafsirkan.")
        else:
            st.caption(f"Spearman pertukaran vs nada bersama: rho = {corr['rho']:.3f}, p = {corr['p']:.3f}.")

    with tab_robust:
        rb = read_json_or_none(cl.ROBUST_PATH)
        if rb is None:
            st.info("Hasil ketahanan belum ada. Jalankan notebook 03.")
            return
        st.subheader("Skenario 4: lintas sumber rekaman")
        if rb["lintas_sumber"]["tersedia"]:
            st.dataframe(pd.DataFrame(rb["lintas_sumber"]["baris"]).round(4), hide_index=True)
        else:
            st.caption(rb["lintas_sumber"]["alasan"])
        st.subheader("Skenario 5: derau Gaussian")
        st.dataframe(pd.DataFrame(rb["derau"]).round(4), hide_index=True)
        st.subheader("Uji 5x2 cv, KNN vs SVM")
        t5 = rb["uji_5x2cv"]
        p_text = "p < 0.0001" if t5["p"] < 1e-4 else f"p = {t5['p']:.4f}"
        st.write(f"t = {t5['t']:.3f}, {p_text}. {t5['kesimpulan']}")


def page_history():
    st.header("Riwayat prediksi")
    try:
        rows = cl.list_history()
    except (sqlite3.Error, OSError):
        st.error("Riwayat tidak bisa dibaca.")
        return
    if not rows:
        st.info("Belum ada prediksi.")
        return
    df = pd.DataFrame(rows, columns=["Waktu", "Berkas", "Model", "Kunci prediksi", "Keyakinan"])
    df["Keyakinan"] = df["Keyakinan"].map("{:.1%}".format)
    st.dataframe(df, hide_index=True)
    confirm = st.checkbox("Hapus seluruh riwayat")
    if st.button("Hapus", disabled=not confirm):
        cl.clear_history()
        st.rerun()


st.title("Klasifikasi Kunci Gitar")

try:
    bundle = get_bundle()
except Exception:
    st.error("Berkas model rusak atau tidak kompatibel. Jalankan ulang notebook 01 dan 02.")
    st.stop()
if bundle is None:
    st.error("Model belum ada. Jalankan notebook 01 dan 02 terlebih dahulu.")
    st.stop()

for message in bundle.get("peringatan", []):
    st.warning(message)

best_key = bundle["model_terbaik"]
st.caption(
    f"{bundle['dataset_label']} | model terbaik {cl.ALGO_LABELS[best_key]} "
    f"({cl.FEATURE_LABELS[bundle['feature_set']]}), akurasi uji "
    f"{bundle['models'][best_key]['metrik_uji']['accuracy']:.1%}"
)

st.navigation(
    [
        st.Page(page_classify, title="Klasifikasi", icon=":material/music_note:", default=True),
        st.Page(page_compare, title="Perbandingan Model", icon=":material/monitoring:", url_path="perbandingan-model"),
        st.Page(page_history, title="Riwayat", icon=":material/history:", url_path="riwayat"),
    ],
    position="top",
).run()
