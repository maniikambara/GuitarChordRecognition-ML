"""Layanan aplikasi: validasi unggahan dan layanan prediksi (FR-09 sampai FR-11).

Mengikuti lapisan layanan pada arsitektur (bagian 3.4.1) dan urutan pada
diagram urutan prediksi (Gambar 6 laporan): validasi berkas, pra pemrosesan,
ekstraksi fitur, prediksi, penyimpanan riwayat, lalu pengembalian hasil.
"""

from __future__ import annotations

import io
import sqlite3
import time

import librosa
import numpy as np

from .config import DB_PATH, MAX_UPLOAD_BYTES, MIN_DURATION, SAMPLE_RATE, SILENCE_PEAK
from .database import add_history
from .features import extract_features, select_features
from .model import resolve_model_key
from .preprocessing import preprocess_signal

__all__ = ["AudioValidationError", "decode_wav_bytes", "predict_clip", "classify_upload"]

_UNREADABLE = "Berkas WAV rusak atau tidak dapat dibaca."


class AudioValidationError(ValueError):
    """Berkas audio tidak memenuhi ketentuan masukan; pesan siap ditampilkan ke pengguna."""


def decode_wav_bytes(data, target_sr=SAMPLE_RATE):
    """Memvalidasi dan mendekode unggahan WAV menjadi sinyal mono pada target_sr.

    Validasi mengikuti Tabel 9 laporan: ukuran paling besar 10 MB, isi harus
    WAV yang valid (bukan hanya ekstensi) dan utuh, durasi minimal 0,5 detik,
    dan klip tidak boleh senyap. Setiap pelanggaran memunculkan
    AudioValidationError dengan pesan berbahasa Indonesia. Berkas didekode di
    memori dan tidak ditulis ke disk.
    """
    import soundfile as sf

    if len(data) > MAX_UPLOAD_BYTES:
        raise AudioValidationError(
            f"Ukuran berkas melebihi batas {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioValidationError("Format berkas tidak didukung. Berkas harus berformat .wav yang valid.")
    # Ukuran yang tertulis pada kepala RIFF lebih besar dari isi berkas berarti berkas terpotong.
    # Nilai 0 dan 0xFFFFFFFF dipakai perekam alir yang tidak mengetahui ukuran akhir, sehingga dilewati.
    declared = int.from_bytes(data[4:8], "little")
    if declared not in (0, 0xFFFFFFFF) and declared + 8 > len(data):
        raise AudioValidationError(_UNREADABLE)
    try:
        info = sf.info(io.BytesIO(data))
        if info.samplerate <= 0 or info.frames <= 0:
            raise AudioValidationError("Berkas WAV tidak berisi data audio.")
        duration = info.frames / info.samplerate
        if duration + 1e-9 < MIN_DURATION:
            raise AudioValidationError(
                f"Durasi klip terlalu pendek ({duration:.2f} detik). Minimal {MIN_DURATION} detik."
            )
        samples, sr0 = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except AudioValidationError:
        raise
    except Exception as exc:
        raise AudioValidationError(_UNREADABLE) from exc

    y = samples.mean(axis=1)
    if not np.all(np.isfinite(y)):
        raise AudioValidationError("Berkas WAV memuat nilai sampel yang tidak valid.")
    if float(np.max(np.abs(y))) < SILENCE_PEAK:
        raise AudioValidationError("Bunyi tidak terdeteksi. Klip tampak senyap.")
    if sr0 != target_sr:
        y = librosa.resample(y, orig_sr=sr0, target_sr=target_sr)
    return y.astype(np.float32, copy=False), target_sr


def predict_clip(bundle, y, sr, model_key="terbaik"):
    """Pipeline prediksi dari sinyal mentah: pra pemrosesan, fitur, standardisasi, klasifikasi."""
    cfg = bundle["config"]
    key = resolve_model_key(bundle, model_key)
    pipe = bundle["models"][key]["pipeline"]
    clip = preprocess_signal(y, sr, cfg["clip_duration"], cfg["top_db"])
    vec, chroma = extract_features(clip, sr, return_chroma=True)
    x = select_features(vec[None, :], bundle["feature_set"])
    chords = bundle["chords"]
    pred = int(pipe.predict(x)[0])
    proba = pipe.predict_proba(x)[0]
    scores = {chords[int(c)]: float(p) for c, p in zip(pipe.classes_, proba)}
    label = chords[pred]
    return {
        "kunci": label,
        "keyakinan": scores[label],
        "skor": scores,
        "model": key,
        "label_proba_berbeda": max(scores, key=scores.get) != label,
        "klip": clip,
        "chroma": chroma,
        "vektor_fitur": vec,
    }


def classify_upload(bundle, data, name, model_key="terbaik", db_path=DB_PATH):
    """Layanan prediksi untuk satu unggahan: validasi, prediksi, lalu pencatatan riwayat.

    Kegagalan mencatat riwayat tidak menggagalkan prediksi; hasilnya ditandai
    lewat kunci 'riwayat_gagal'.
    """
    start = time.perf_counter()
    y, sr = decode_wav_bytes(data)
    result = predict_clip(bundle, y, sr, model_key)
    result["waktu_detik"] = time.perf_counter() - start
    result["nama"] = name
    try:
        add_history(name, result["model"], bundle["feature_set"], result["kunci"], result["keyakinan"], db_path)
        result["riwayat_gagal"] = False
    except (sqlite3.Error, OSError, LookupError):
        result["riwayat_gagal"] = True
    return result
