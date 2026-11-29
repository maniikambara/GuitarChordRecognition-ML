import librosa
import numpy as np
from joblib import Parallel, delayed

from .config import (
    CHORD_NOTES, CHORDS, FEATURE_DIM, FEATURE_SETS, HOP_LENGTH, N_CHROMA, N_FFT, N_MFCC, PITCH_CLASSES, SAMPLE_RATE,
)
from .preprocessing import finalize_clip

__all__ = [
    "power_spectrogram", "chromagram", "mfcc_matrix", "summarize", "extract_features", "extract_many",
    "build_feature_matrix", "feature_names", "select_features", "pitch_class_template", "shared_notes_matrix",
]


def power_spectrogram(y):
    """Spektrogram daya |STFT|^2."""
    return np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)) ** 2


def chromagram(y, sr=SAMPLE_RATE, S=None):
    """Matriks chroma 12 kelas nada."""
    if S is None:
        S = power_spectrogram(y)
    return librosa.feature.chroma_stft(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_chroma=N_CHROMA)


def mfcc_matrix(y, sr=SAMPLE_RATE, S=None):
    """Matriks 13 koefisien MFCC."""
    if S is None:
        S = power_spectrogram(y)
    mel = librosa.feature.melspectrogram(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return librosa.feature.mfcc(S=librosa.power_to_db(mel), sr=sr, n_mfcc=N_MFCC)


def summarize(matrix):
    """Rerata dan simpangan baku setiap baris matriks."""
    return np.concatenate([matrix.mean(axis=1), matrix.std(axis=1)])


def extract_features(y, sr=SAMPLE_RATE, return_chroma=False):
    """Vektor 50 dimensi satu klip: chroma (24) lalu MFCC (26)."""
    # satu STFT dipakai bersama untuk chroma dan MFCC
    S = power_spectrogram(y)
    chroma = chromagram(y, sr, S)
    vec = np.concatenate([summarize(chroma), summarize(mfcc_matrix(y, sr, S))]).astype(np.float32)
    if vec.shape[0] != FEATURE_DIM:
        raise RuntimeError(f"Dimensi fitur {vec.shape[0]}, seharusnya {FEATURE_DIM}.")
    return (vec, chroma) if return_chroma else vec


def extract_many(clips, sr=SAMPLE_RATE):
    """Ekstraksi fitur banyak klip secara paralel."""
    return np.vstack(Parallel(n_jobs=-1)(delayed(extract_features)(c, sr) for c in clips))


def build_feature_matrix(signals, sr, clip_duration):
    """Matriks fitur dari sinyal yang sudah dipotong senyapnya."""
    return extract_many([finalize_clip(s, sr, clip_duration) for s in signals], sr)


def feature_names():
    """Nama kolom vektor fitur."""
    names = [f"chroma_mean_{p}" for p in PITCH_CLASSES] + [f"chroma_std_{p}" for p in PITCH_CLASSES]
    names += [f"mfcc_mean_{i + 1}" for i in range(N_MFCC)] + [f"mfcc_std_{i + 1}" for i in range(N_MFCC)]
    return names


def select_features(X, feature_set):
    """Ambil kolom sesuai skenario: chroma, mfcc, atau gabungan."""
    lo, hi = FEATURE_SETS[feature_set]
    return np.asarray(X)[..., lo:hi]


def pitch_class_template(chord):
    """Templat biner 12 kelas nada untuk satu kunci (Tabel 2)."""
    template = np.zeros(12, dtype=int)
    for note in CHORD_NOTES[chord]:
        template[PITCH_CLASSES.index(note)] = 1
    return template


def shared_notes_matrix(chords=CHORDS):
    """Jumlah nada bersama setiap pasang kunci (Tabel 3)."""
    T = np.array([pitch_class_template(c) for c in chords])
    return T @ T.T
