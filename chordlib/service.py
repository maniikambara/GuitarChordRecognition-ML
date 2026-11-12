import io
import sqlite3
import time

import librosa
import numpy as np
import soundfile as sf

from .config import DB_PATH, MAX_UPLOAD_BYTES, MIN_DURATION, SAMPLE_RATE, SILENCE_PEAK
from .database import add_history
from .features import extract_features, select_features
from .model import resolve_model_key
from .preprocessing import preprocess_signal

__all__ = ["AudioValidationError", "decode_wav_bytes", "predict_clip", "classify_upload"]

_UNREADABLE = "Berkas WAV rusak atau tidak dapat dibaca."


class AudioValidationError(ValueError):
    pass


def decode_wav_bytes(data, target_sr=SAMPLE_RATE):
    """Validasi unggahan sesuai Tabel 9 laporan, lalu decode ke mono target_sr."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise AudioValidationError(f"Ukuran berkas melebihi batas {MAX_UPLOAD_BYTES // 2**20} MB.")
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioValidationError("Format berkas tidak didukung. Berkas harus .wav yang valid.")
    # ukuran di header lebih besar dari isi berarti berkas terpotong (0 dan 0xFFFFFFFF dipakai perekam streaming)
    declared = int.from_bytes(data[4:8], "little")
    if declared not in (0, 0xFFFFFFFF) and declared + 8 > len(data):
        raise AudioValidationError(_UNREADABLE)
    try:
        info = sf.info(io.BytesIO(data))
        if info.samplerate <= 0 or info.frames <= 0:
            raise AudioValidationError("Berkas WAV tidak berisi audio.")
        duration = info.frames / info.samplerate
        if duration + 1e-9 < MIN_DURATION:
            raise AudioValidationError(f"Durasi terlalu pendek ({duration:.2f} detik), minimal {MIN_DURATION} detik.")
        samples, sr0 = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except AudioValidationError:
        raise
    except Exception as exc:
        raise AudioValidationError(_UNREADABLE) from exc

    y = samples.mean(axis=1)
    if not np.all(np.isfinite(y)):
        raise AudioValidationError("Berkas WAV berisi nilai sampel yang tidak valid.")
    if float(np.max(np.abs(y))) < SILENCE_PEAK:
        raise AudioValidationError("Bunyi tidak terdeteksi, klip senyap.")
    if sr0 != target_sr:
        y = librosa.resample(y, orig_sr=sr0, target_sr=target_sr)
    return y.astype(np.float32, copy=False), target_sr


def predict_clip(bundle, y, sr, model_key="terbaik"):
    cfg = bundle["config"]
    key = resolve_model_key(bundle, model_key)
    pipe = bundle["models"][key]["pipeline"]
    clip = preprocess_signal(y, sr, cfg["clip_duration"], cfg["top_db"])
    vec, chroma = extract_features(clip, sr, return_chroma=True)
    x = select_features(vec[None, :], bundle["feature_set"])
    chords = bundle["chords"]
    label = chords[int(pipe.predict(x)[0])]
    scores = {chords[int(c)]: float(p) for c, p in zip(pipe.classes_, pipe.predict_proba(x)[0])}
    return {
        "kunci": label,
        "keyakinan": scores[label],
        "skor": scores,
        "model": key,
        # label SVM dari decision function, bisa beda dengan probabilitas tertinggi
        "label_proba_berbeda": max(scores, key=scores.get) != label,
        "klip": clip,
        "chroma": chroma,
        "vektor_fitur": vec,
    }


def classify_upload(bundle, data, name, model_key="terbaik", db_path=DB_PATH):
    start = time.perf_counter()
    y, sr = decode_wav_bytes(data)
    result = predict_clip(bundle, y, sr, model_key)
    result.update(waktu_detik=time.perf_counter() - start, nama=name, riwayat_gagal=False)
    try:
        add_history(name, result["model"], bundle["feature_set"], result["kunci"], result["keyakinan"], db_path)
    except (sqlite3.Error, OSError, LookupError):
        result["riwayat_gagal"] = True
    return result
