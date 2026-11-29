import json
from pathlib import Path

import numpy as np

__all__ = [
    "BASE_DIR", "DATA_RAW_DIR", "DATA_PROCESSED_DIR", "ARTIFACT_DIR",
    "FEATURES_PATH", "META_PATH", "MODEL_PATH", "EVAL_PATH", "ROBUST_PATH", "DB_PATH",
    "DATASET_LABEL", "CHORDS", "SOURCE_CHORDS", "CHORD_NOTES", "CHORD_TYPE", "PITCH_CLASSES",
    "SOURCE_REAL", "SOURCE_SYNTH", "SOURCE_UNKNOWN",
    "SAMPLE_RATE", "N_FFT", "HOP_LENGTH", "TOP_DB", "N_MFCC", "N_CHROMA", "FEATURE_DIM",
    "FEATURE_SETS", "FEATURE_LABELS", "FEATURE_SCENARIO",
    "MIN_DURATION", "MAX_DURATION", "MAX_CLIP_DURATION", "DEFAULT_CLIP_DURATION", "MAX_UPLOAD_BYTES", "SILENCE_PEAK",
    "RANDOM_STATE", "TEST_SIZE", "CV_FOLDS", "TIE_TOLERANCE", "ALGO_LABELS",
    "REQUIRED_VERSIONS", "check_versions", "config_rows", "config_dict", "save_json", "load_json",
]

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
ARTIFACT_DIR = BASE_DIR / "artifacts"

FEATURES_PATH = DATA_PROCESSED_DIR / "fitur.npz"
META_PATH = DATA_PROCESSED_DIR / "meta.json"
MODEL_PATH = ARTIFACT_DIR / "chord_classifier.joblib"
EVAL_PATH = ARTIFACT_DIR / "hasil_evaluasi.json"
ROBUST_PATH = ARTIFACT_DIR / "hasil_ketahanan.json"
DB_PATH = ARTIFACT_DIR / "klasifikasi_kunci.db"

DATASET_LABEL = "Kaggle Guitar Chords V3 (Fabiana Vinci)"
CHORDS = ["C", "Am", "G", "Em", "Dm"]
SOURCE_CHORDS = ["Am", "Bb", "Bdim", "C", "Dm", "Em", "F", "G"]
CHORD_NOTES = {
    "C": ["C", "E", "G"],
    "Am": ["A", "C", "E"],
    "G": ["G", "B", "D"],
    "Em": ["E", "G", "B"],
    "Dm": ["D", "F", "A"],
}
CHORD_TYPE = {"C": "mayor", "Am": "minor", "G": "mayor", "Em": "minor", "Dm": "minor"}
PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

SOURCE_REAL, SOURCE_SYNTH, SOURCE_UNKNOWN = "asli", "sintetis", "tidak diketahui"

# Tabel 5 laporan
SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512
TOP_DB = 30
N_MFCC = 13
N_CHROMA = 12
FEATURE_DIM = 2 * N_CHROMA + 2 * N_MFCC

# kolom vektor 50 dimensi: chroma mean | chroma std | mfcc mean | mfcc std
FEATURE_SETS = {
    "chroma": (0, 2 * N_CHROMA),
    "mfcc": (2 * N_CHROMA, FEATURE_DIM),
    "gabungan": (0, FEATURE_DIM),
}
FEATURE_LABELS = {"chroma": "Chroma", "mfcc": "MFCC", "gabungan": "Chroma + MFCC"}
FEATURE_SCENARIO = {"chroma": 1, "mfcc": 2, "gabungan": 3}

MIN_DURATION = 0.5
MAX_DURATION = 30.0
MAX_CLIP_DURATION = 10.0
DEFAULT_CLIP_DURATION = 2.0
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SILENCE_PEAK = 1e-4

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
TIE_TOLERANCE = 0.01

ALGO_LABELS = {"knn": "KNN", "svm": "SVM"}


# versi yang menghasilkan angka resmi; versi lain (mis. scikit-learn 1.9) memberi susunan gitar uji berbeda
REQUIRED_VERSIONS = {"numpy": "2.2.6", "scipy": "1.15.3", "sklearn": "1.7.2", "librosa": "0.11.0"}


def check_versions(strict=True):
    """Bandingkan versi pustaka dengan REQUIRED_VERSIONS; error (strict) atau kembalikan daftar selisihnya."""
    from importlib import import_module

    beda = [f"{name} {import_module(name).__version__} (seharusnya {want})"
            for name, want in REQUIRED_VERSIONS.items() if import_module(name).__version__ != want]
    if beda and strict:
        raise RuntimeError("Versi pustaka tidak sesuai requirements.txt: " + ", ".join(beda)
                           + ". Pilih kernel dari lingkungan yang benar.")
    return beda


def config_rows(clip_duration=None):
    """Baris Tabel 5 laporan untuk ditampilkan di notebook 01."""
    sr_text = f"{SAMPLE_RATE:,}".replace(",", ".")
    durasi = f"{clip_duration:.2f} detik" if clip_duration else "median durasi klip"
    return [
        ("Pemuatan", "Laju sampel dan kanal", f"{sr_text} Hz, mono"),
        ("Normalisasi", "Metode", "Amplitudo puncak"),
        ("Pemotongan senyap", "top_db", f"{TOP_DB} dB"),
        ("Durasi seragam", "Panjang klip", durasi),
        ("STFT", "n_fft, hop_length", f"{N_FFT}, {HOP_LENGTH}"),
        ("Chroma", "Kelas nada; ringkasan", f"{N_CHROMA}; mean dan std ({2 * N_CHROMA} dimensi)"),
        ("MFCC", "Koefisien; ringkasan", f"{N_MFCC}; mean dan std ({2 * N_MFCC} dimensi)"),
        ("Gabungan", "Chroma dan MFCC", f"{FEATURE_DIM} dimensi"),
        ("Standardisasi", "Metode", "Z-score dari data latih"),
        ("Reprodusibilitas", "random_state", str(RANDOM_STATE)),
    ]


def config_dict(clip_duration):
    """Konfigurasi yang disimpan bersama model supaya aplikasi memakai nilai yang sama."""
    return {
        "sample_rate": SAMPLE_RATE,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "top_db": TOP_DB,
        "n_mfcc": N_MFCC,
        "n_chroma": N_CHROMA,
        "clip_duration": float(clip_duration),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
    }


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Tipe {type(o).__name__} tidak bisa disimpan ke JSON")


def save_json(obj, path):
    """Simpan objek ke JSON, termasuk tipe numpy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def load_json(path):
    """Baca berkas JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
