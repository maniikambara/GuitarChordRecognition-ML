"""Konfigurasi proyek, jalur berkas, dan utilitas berkas JSON.

Nilai pra pemrosesan dan ekstraksi fitur mengikuti Tabel 5 laporan.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = [
    "BASE_DIR", "DATA_RAW_DIR", "DATA_PROCESSED_DIR", "ARTIFACT_DIR",
    "FEATURES_PATH", "META_PATH", "MODEL_PATH", "EVAL_PATH", "ROBUST_PATH", "DB_PATH",
    "CHORDS", "SOURCE_CHORDS", "CHORD_NOTES", "CHORD_TYPE", "PITCH_CLASSES",
    "SAMPLE_RATE", "N_FFT", "HOP_LENGTH", "TOP_DB", "N_MFCC", "N_CHROMA", "FEATURE_DIM",
    "FEATURE_SETS", "FEATURE_LABELS", "FEATURE_SCENARIO",
    "MIN_DURATION", "MAX_CLIP_DURATION", "DEFAULT_CLIP_DURATION", "MAX_UPLOAD_BYTES", "SILENCE_PEAK",
    "RANDOM_STATE", "TEST_SIZE", "CV_FOLDS", "TIE_TOLERANCE",
    "ALGO_LABELS", "SOURCE_REAL", "SOURCE_SYNTH", "SOURCE_UNKNOWN", "DATASET_LABEL",
    "config_rows", "config_dict", "save_json", "load_json",
]

# ---------------------------------------------------------------------------
# Jalur berkas
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Kelas kunci (Tabel 2 laporan)
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Pra pemrosesan dan ekstraksi fitur (Tabel 5 laporan)
# ---------------------------------------------------------------------------

SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512
TOP_DB = 30
N_MFCC = 13
N_CHROMA = 12
FEATURE_DIM = 2 * N_CHROMA + 2 * N_MFCC

# Rentang kolom setiap kombinasi fitur pada vektor 50 dimensi:
# [chroma rerata 12 | chroma simpangan baku 12 | MFCC rerata 13 | MFCC simpangan baku 13]
FEATURE_SETS = {
    "chroma": (0, 2 * N_CHROMA),
    "mfcc": (2 * N_CHROMA, FEATURE_DIM),
    "gabungan": (0, FEATURE_DIM),
}
FEATURE_LABELS = {"chroma": "Chroma", "mfcc": "MFCC", "gabungan": "Chroma + MFCC"}
FEATURE_SCENARIO = {"chroma": 1, "mfcc": 2, "gabungan": 3}

# ---------------------------------------------------------------------------
# Validasi unggahan (Tabel 9 laporan) dan evaluasi (bagian 3.5.2 laporan)
# ---------------------------------------------------------------------------

MIN_DURATION = 0.5
MAX_CLIP_DURATION = 10.0
DEFAULT_CLIP_DURATION = 2.0
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SILENCE_PEAK = 1e-4

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
TIE_TOLERANCE = 0.01

ALGO_LABELS = {"knn": "KNN", "svm": "SVM"}


def config_rows(clip_duration=None):
    """Konfigurasi pra pemrosesan dan ekstraksi fitur (Tabel 5 laporan)."""
    sr_text = f"{SAMPLE_RATE:,}".replace(",", ".")
    durasi = (
        f"{clip_duration:.2f} detik (median durasi klip)"
        if clip_duration
        else "Median durasi klip setelah pemotongan senyap"
    )
    return [
        ("Pemuatan", "Laju sampel dan kanal", f"{sr_text} Hz, mono"),
        ("Normalisasi", "Metode", "Normalisasi amplitudo puncak"),
        ("Pemotongan senyap", "Ambang top_db", f"{TOP_DB} dB"),
        ("Durasi seragam", "Panjang klip", durasi),
        ("STFT", "n_fft, hop_length", f"{N_FFT}, {HOP_LENGTH}"),
        ("Chroma", "Jumlah kelas nada; ringkasan", f"{N_CHROMA}; rerata dan simpangan baku ({2 * N_CHROMA} dimensi)"),
        ("MFCC", "Jumlah koefisien; ringkasan", f"{N_MFCC}; rerata dan simpangan baku ({2 * N_MFCC} dimensi)"),
        ("Gabungan", "Chroma dan MFCC", f"{FEATURE_DIM} dimensi"),
        ("Standardisasi", "Metode", "Z-score (dipelajari dari data latih)"),
        ("Reprodusibilitas", "random_state", str(RANDOM_STATE)),
    ]


def config_dict(clip_duration):
    """Konfigurasi yang disimpan bersama model agar aplikasi memakai nilai yang sama."""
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


def save_json(obj, path):
    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"Tipe {type(o).__name__} tidak dapat diserialisasi ke JSON")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=default), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
