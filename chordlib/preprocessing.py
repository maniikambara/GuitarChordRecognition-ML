"""Pra pemrosesan audio (FR-02, bagian 3.2.3 laporan).

Urutan: pemuatan mono pada laju sampel seragam, normalisasi amplitudo puncak,
pemotongan senyap, lalu penyeragaman durasi. Fungsi yang sama dipakai saat
pelatihan dan saat aplikasi memproses unggahan.
"""

from __future__ import annotations

import librosa
import numpy as np

from .config import DEFAULT_CLIP_DURATION, HOP_LENGTH, MAX_CLIP_DURATION, MIN_DURATION, N_FFT, SAMPLE_RATE, TOP_DB

__all__ = [
    "load_audio_file", "normalize_amplitude", "trim_silence", "fix_duration", "trim_signal",
    "finalize_clip", "preprocess_signal", "median_clip_duration", "cut_segment",
]


def load_audio_file(path, sr=SAMPLE_RATE):
    """Memuat berkas audio dari disk sebagai sinyal mono pada laju sampel seragam."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32, copy=False)


def normalize_amplitude(y):
    """Normalisasi amplitudo puncak. Sinyal yang praktis senyap dikembalikan apa adanya."""
    y = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    return y if peak < 1e-8 else y / peak


def trim_silence(y, top_db=TOP_DB):
    """Membuang bagian senyap di awal dan akhir klip dengan librosa.effects.trim."""
    if y.size == 0 or float(np.max(np.abs(y))) == 0.0:
        return y
    trimmed, _ = librosa.effects.trim(y, top_db=top_db, frame_length=N_FFT, hop_length=HOP_LENGTH)
    return trimmed if trimmed.size > 0 else y


def fix_duration(y, sr, duration_sec):
    """Menyeragamkan durasi klip dengan pemotongan di akhir atau penambahan nilai nol."""
    target = int(round(duration_sec * sr))
    if y.shape[0] >= target:
        return y[:target]
    return np.pad(y, (0, target - y.shape[0]), mode="constant")


def trim_signal(y, top_db=TOP_DB):
    """Tahap pertama pra pemrosesan: normalisasi puncak, lalu pemotongan senyap."""
    return trim_silence(normalize_amplitude(y), top_db)


def finalize_clip(y_trimmed, sr, clip_duration):
    """Tahap kedua pra pemrosesan: penyeragaman durasi klip."""
    return fix_duration(y_trimmed, sr, clip_duration)


def preprocess_signal(y, sr, clip_duration, top_db=TOP_DB):
    """Pra pemrosesan lengkap untuk satu sinyal mentah (dipakai aplikasi dan uji konsistensi)."""
    return finalize_clip(trim_signal(y, top_db), sr, clip_duration)


def median_clip_duration(signals, sr=SAMPLE_RATE):
    """Durasi klip seragam: median durasi seluruh klip setelah pemotongan senyap."""
    if not len(signals):
        return DEFAULT_CLIP_DURATION
    median = float(np.median([len(s) / sr for s in signals]))
    return float(np.clip(round(median, 2), MIN_DURATION, MAX_CLIP_DURATION))


def cut_segment(y, sr, start_sec, end_sec):
    """Pemotongan manual satu kunci dari rekaman yang memuat beberapa kunci berurutan.

    Opsi langkah 5 pada bagian 3.2.3 laporan. Tidak dijalankan pada alur utama
    karena dataset sudah berisi satu kunci per klip.
    """
    if start_sec < 0 or end_sec <= start_sec:
        raise ValueError("Rentang potong tidak valid: awal harus tidak negatif dan lebih kecil dari akhir.")
    return np.asarray(y)[int(round(start_sec * sr)):int(round(end_sec * sr))]
