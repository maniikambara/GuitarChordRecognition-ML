import base64
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components

import chordlib as cl

FRONTEND = cl.BASE_DIR / "frontend" / "build"
SAMPLE_PATH = cl.ARTIFACT_DIR / "contoh" / "Am_AcusticPlug28_1.wav"
MODEL_MAP = {"auto": "terbaik", "KNN": "knn", "SVM": "svm"}
CHROMA_FRAMES = 48
# Di Streamlit Cloud semua pengunjung berbagi satu basis data, jadi riwayat dibatasi ke sesi masing-masing.
PER_SESSION_HISTORY = cl.BASE_DIR.as_posix().startswith("/mount/src")

st.set_page_config(page_title="Klasifikasi Kunci Gitar", page_icon=":material/music_note:", layout="wide",
                   initial_sidebar_state="collapsed")

# Antarmuka dibuat dari desain Figma (frontend/), Streamlit hanya menjadi wadah dan backend.
st.html("""<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], footer { display: none !important; }
.stApp, [data-testid="stMain"] { background: #f5f6fb; overflow: hidden; }
[data-testid="stMainBlockContainer"], .block-container { padding: 0 !important; max-width: 100% !important; }
[data-testid="stVerticalBlock"] { gap: 0 !important; }
iframe[title*="chord_ui"] { display: block; width: 100%; height: 100vh !important; border: 0; }
</style>""")

chord_ui = components.declare_component("chord_ui", path=str(FRONTEND))


@st.cache_resource(show_spinner=False)
def _load_bundle(path_str, mtime):
    # mtime ikut jadi kunci cache supaya model baru langsung terbaca
    bundle = cl.load_bundle(path_str)
    # prediksi percobaan memanaskan JIT librosa agar klik pertama pengguna tidak lambat
    t = np.arange(cl.SAMPLE_RATE) / cl.SAMPLE_RATE
    cl.predict_clip(bundle, (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), cl.SAMPLE_RATE)
    return bundle


def get_bundle():
    """Model tersimpan, atau None bila belum ada atau rusak."""
    try:
        return _load_bundle(str(cl.MODEL_PATH), cl.MODEL_PATH.stat().st_mtime) if cl.MODEL_PATH.exists() else None
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_sample(path_str, mtime):
    """Rekaman contoh untuk tombol demo: metadata dan data URL untuk pemutar."""
    data = Path(path_str).read_bytes()
    info = sf.info(path_str)
    return data, {
        "name": SAMPLE_PATH.name, "size": len(data), "duration": info.frames / info.samplerate,
        "url": "data:audio/wav;base64," + base64.b64encode(data).decode(),
    }


def read_json_or_none(path):
    try:
        return cl.load_json(path)
    except (OSError, ValueError):
        return None


def chroma_grid(chroma):
    """Ringkas kromagram (12 x T) menjadi 12 x 48 kolom untuk grid di antarmuka."""
    cols = np.array_split(np.arange(chroma.shape[1]), min(CHROMA_FRAMES, chroma.shape[1]))
    return np.round(np.stack([chroma[:, c].mean(axis=1) for c in cols], axis=1), 4).tolist()


def handle_request(req, bundle, sample_bytes):
    """Proses permintaan klasifikasi dari antarmuka dan kembalikan jawaban untuknya."""
    out = {"id": req["id"], "ok": False}
    if bundle is None:
        return {**out, "error": "model"}
    try:
        data = sample_bytes if req.get("sample") else base64.b64decode(req.get("data") or "")
        res = cl.classify_upload(bundle, data, req.get("name") or "rekaman.wav", MODEL_MAP.get(req.get("model"), "terbaik"))
    except cl.AudioValidationError as exc:
        return {**out, "error": exc.kind}
    except Exception:
        return {**out, "error": "rusak"}
    if res["id_riwayat"] is not None:
        st.session_state.setdefault("riwayat_id", []).append(res["id_riwayat"])
    return {**out, "ok": True, "result": {
        "chord": res["kunci"], "score": res["keyakinan"] * 100, "model": cl.ALGO_LABELS[res["model"]],
        "scores": res["skor"], "chroma": chroma_grid(res["chroma"]), "duration": len(res["klip"]) / cl.SAMPLE_RATE,
    }}


def comparison(bundle):
    """Tabel kinerja, confusion matrix, McNemar, dan pasangan tertukar dari basis data dan hasil_evaluasi.json."""
    empty = {"perf": [], "bestIndex": 0, "mcnemarP": None, "confusion": None, "pair": None}
    if bundle is None:
        return empty
    try:
        rows = cl.load_model_results()
    except (sqlite3.Error, OSError, KeyError, ValueError):
        return empty
    by_key = {(r["fitur"], r["algoritma"]): r for r in rows}
    fs_star, best_algo = bundle["feature_set"], bundle["model_terbaik"]
    if not all((fs_star, a) in by_key for a in cl.ALGO_LABELS):
        return empty

    ev = read_json_or_none(cl.EVAL_PATH) or {}
    if ev.get("fingerprint") != bundle.get("fingerprint"):
        ev = {}
    std = {(r["fitur"], r["algoritma"]): r.get("cv_f1_std") for r in ev.get("skenario", [])}

    perf = []
    dasar = (ev.get("skenario_dasar") or {}).get("uji")
    if dasar:
        perf.append({"sc": "Dasar", "model": "Templat kosinus", "feat": "Chroma", "cv": None,
                     "acc": dasar["accuracy"] * 100, "prec": dasar["precision_macro"] * 100,
                     "rec": dasar["recall_macro"] * 100, "f1": dasar["f1_macro"] * 100, "ms": None})
    for r in rows:
        s = std.get((r["fitur"], r["algoritma"]))
        perf.append({
            "sc": str(r["skenario"]), "model": cl.ALGO_LABELS[r["algoritma"]], "feat": cl.FEATURE_LABELS[r["fitur"]],
            "cv": [r["cv_f1_macro"] * 100, s * 100] if s is not None else [r["cv_f1_macro"] * 100, 0.0],
            "acc": r["accuracy"] * 100, "prec": r["precision_macro"] * 100, "rec": r["recall_macro"] * 100,
            "f1": r["f1_macro"] * 100, "ms": r["waktu_prediksi_ms"],
        })
    best_index = next(i for i, p in enumerate(perf)
                      if p["model"] == cl.ALGO_LABELS[best_algo] and p["feat"] == cl.FEATURE_LABELS[fs_star])

    pairs = cl.confusion_pairs(by_key[(fs_star, best_algo)]["confusion_matrix"], bundle["chords"])
    pair = None
    if pairs[0]["pertukaran"] > 0:
        a, b = pairs[0]["pasangan"].split(" dan ")
        corr = cl.pairs_correlation(pairs)
        pair = {"a": a, "b": b, "n": pairs[0]["pertukaran"],
                "rho": corr["rho"] if corr else None, "p": corr["p"] if corr else None}

    mc = ev.get("mcnemar")
    return {
        "perf": perf, "bestIndex": best_index, "mcnemarP": mc["p_eksak"] if mc else None,
        "confusion": {cl.ALGO_LABELS[a]: by_key[(fs_star, a)]["confusion_matrix"] for a in cl.ALGO_LABELS},
        "pair": pair,
    }


def history():
    """Riwayat prediksi dari basis data, format waktu dd/mm/yyyy HH:MM."""
    try:
        rows = cl.list_history(ids=st.session_state.get("riwayat_id", []) if PER_SESSION_HISTORY else None)
    except (sqlite3.Error, OSError):
        return []
    out = []
    for i, (waktu, nama, model, kunci, skor) in enumerate(rows):
        try:
            waktu = datetime.fromisoformat(waktu).strftime("%d/%m/%Y %H:%M")
        except ValueError:
            pass
        out.append({"id": len(rows) - i, "time": waktu, "file": nama, "model": model, "chord": kunci, "score": skor * 100})
    return out


bundle = get_bundle()
sample_bytes, sample = (load_sample(str(SAMPLE_PATH), SAMPLE_PATH.stat().st_mtime)
                        if SAMPLE_PATH.exists() else (None, None))

req = st.session_state.get("chord_ui")
if isinstance(req, dict) and req.get("action") == "classify" and req.get("id") != st.session_state.get("handled"):
    st.session_state["handled"] = req["id"]
    st.session_state["response"] = handle_request(req, bundle, sample_bytes)

chord_ui(
    key="chord_ui",
    default=None,
    ready=bundle is not None,
    history=history(),
    sample=sample,
    limits={"maxBytes": cl.MAX_UPLOAD_BYTES, "minDur": cl.MIN_DURATION, "maxDur": cl.MAX_DURATION,
            "silence": cl.SILENCE_PEAK},
    response=st.session_state.get("response"),
    **comparison(bundle),
)
