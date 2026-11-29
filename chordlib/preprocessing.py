import librosa
import numpy as np
from joblib import Parallel, delayed

from .config import DEFAULT_CLIP_DURATION, HOP_LENGTH, MAX_CLIP_DURATION, MIN_DURATION, N_FFT, SAMPLE_RATE, TOP_DB

__all__ = [
    "load_audio_file", "load_audio_files", "normalize_amplitude", "trim_silence", "fix_duration",
    "trim_signal", "finalize_clip", "preprocess_signal", "median_clip_duration", "cut_segment",
]


def load_audio_file(path, sr=SAMPLE_RATE):
    """Baca audio sebagai mono pada laju sampel seragam."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32, copy=False)


def load_audio_files(paths, sr=SAMPLE_RATE):
    """Baca banyak berkas audio secara paralel."""
    # decode dan resample sebagian besar di luar GIL, jadi thread sudah cukup
    return Parallel(n_jobs=-1, prefer="threads")(delayed(load_audio_file)(p, sr) for p in paths)


def normalize_amplitude(y):
    """Bagi sinyal dengan amplitudo puncaknya (persamaan 1)."""
    y = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    return y if peak < 1e-8 else y / peak


def trim_silence(y, top_db=TOP_DB):
    """Buang bagian senyap di awal dan akhir klip."""
    if y.size == 0 or not np.any(y):
        return y
    trimmed, _ = librosa.effects.trim(y, top_db=top_db, frame_length=N_FFT, hop_length=HOP_LENGTH)
    return trimmed if trimmed.size else y


def fix_duration(y, sr, duration_sec):
    """Potong atau tambah nol sampai durasi acuan."""
    target = int(round(duration_sec * sr))
    if len(y) >= target:
        return y[:target]
    return np.pad(y, (0, target - len(y)))


def trim_signal(y, top_db=TOP_DB):
    """Normalisasi lalu potong senyap."""
    return trim_silence(normalize_amplitude(y), top_db)


def finalize_clip(y_trimmed, sr, clip_duration):
    """Seragamkan durasi klip yang sudah dipotong senyapnya."""
    return fix_duration(y_trimmed, sr, clip_duration)


def preprocess_signal(y, sr, clip_duration, top_db=TOP_DB):
    """Prapemrosesan lengkap untuk satu sinyal mentah."""
    return finalize_clip(trim_signal(y, top_db), sr, clip_duration)


def median_clip_duration(signals, sr=SAMPLE_RATE):
    """Durasi acuan: median durasi klip setelah potong senyap."""
    if not len(signals):
        return DEFAULT_CLIP_DURATION
    median = float(np.median([len(s) / sr for s in signals]))
    return float(np.clip(round(median, 2), MIN_DURATION, MAX_CLIP_DURATION))


def cut_segment(y, sr, start_sec, end_sec):
    """Potong manual satu kunci dari rekaman yang berisi beberapa kunci."""
    if start_sec < 0 or end_sec <= start_sec:
        raise ValueError("Rentang potong tidak valid.")
    return np.asarray(y)[int(round(start_sec * sr)):int(round(end_sec * sr))]
