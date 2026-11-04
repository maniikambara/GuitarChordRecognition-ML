"""Ekstraksi fitur chroma dan MFCC (FR-03, Tabel 5 laporan)."""

from __future__ import annotations

import librosa
import numpy as np

from .config import CHORD_NOTES, CHORDS, FEATURE_DIM, FEATURE_SETS, HOP_LENGTH, N_CHROMA, N_FFT, N_MFCC, PITCH_CLASSES, SAMPLE_RATE
from .preprocessing import finalize_clip

__all__ = [
    "chromagram", "mfcc_matrix", "summarize", "extract_features", "build_feature_matrix",
    "feature_names", "select_features", "pitch_class_template", "shared_notes_matrix",
]


def chromagram(y, sr=SAMPLE_RATE):
    """Kromagram 12 kelas nada (librosa.feature.chroma_stft)."""
    return librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_chroma=N_CHROMA)


def mfcc_matrix(y, sr=SAMPLE_RATE):
    """Matriks MFCC (librosa.feature.mfcc)."""
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)


def summarize(matrix):
    """Ringkasan per baris: rerata dan simpangan baku sepanjang waktu."""
    return np.concatenate([np.mean(matrix, axis=1), np.std(matrix, axis=1)])


def extract_features(y, sr=SAMPLE_RATE, return_chroma=False):
    """Vektor fitur 50 dimensi satu klip: chroma (24) diikuti MFCC (26)."""
    chroma = chromagram(y, sr)
    mfcc = mfcc_matrix(y, sr)
    vec = np.concatenate([summarize(chroma), summarize(mfcc)]).astype(np.float32)
    if vec.shape[0] != FEATURE_DIM:
        raise RuntimeError(f"Dimensi fitur {vec.shape[0]} tidak sesuai harapan {FEATURE_DIM}.")
    return (vec, chroma) if return_chroma else vec


def build_feature_matrix(signals, sr, clip_duration):
    """Matriks fitur (n_klip, 50) dari daftar sinyal yang sudah dipotong senyapnya."""
    rows = [extract_features(finalize_clip(s, sr, clip_duration), sr) for s in signals]
    return np.vstack(rows)


def feature_names():
    names = [f"chroma_mean_{p}" for p in PITCH_CLASSES] + [f"chroma_std_{p}" for p in PITCH_CLASSES]
    names += [f"mfcc_mean_{i + 1}" for i in range(N_MFCC)] + [f"mfcc_std_{i + 1}" for i in range(N_MFCC)]
    return names


def select_features(X, feature_set):
    """Memilih kolom fitur sesuai skenario: chroma, mfcc, atau gabungan."""
    if feature_set not in FEATURE_SETS:
        raise KeyError(f"Kombinasi fitur tidak dikenal: {feature_set}")
    lo, hi = FEATURE_SETS[feature_set]
    return np.asarray(X)[..., lo:hi]


def pitch_class_template(chord):
    """Templat biner 12 dimensi dari nada penyusun kunci (Tabel 2 laporan)."""
    template = np.zeros(12, dtype=int)
    for note in CHORD_NOTES[chord]:
        template[PITCH_CLASSES.index(note)] = 1
    return template


def shared_notes_matrix(chords=CHORDS):
    """Jumlah nada bersama setiap pasang kunci (Tabel 3 laporan)."""
    T = np.array([pitch_class_template(c) for c in chords])
    return T @ T.T
