import copy
import io
import sqlite3
import time

import librosa
import numpy as np
import soundfile as sf
from sklearn.svm import SVC

from .config import DB_PATH, MAX_DURATION, MAX_UPLOAD_BYTES, MIN_DURATION, SAMPLE_RATE, SILENCE_PEAK
from .database import add_history
from .features import extract_features, select_features
from .model import resolve_model_key
from .preprocessing import preprocess_signal

__all__ = ["AudioValidationError", "decode_wav_bytes", "class_scores", "predict_clip", "classify_upload"]


class AudioValidationError(ValueError):
    """Unggahan tidak memenuhi syarat. kind: format, rusak, ukuran, pendek, panjang, senyap."""

    def __init__(self, message, kind="rusak"):
        super().__init__(message)
        self.kind = kind


def _unreadable():
    return AudioValidationError("Berkas WAV rusak atau tidak dapat dibaca.", "rusak")


def decode_wav_bytes(data, target_sr=SAMPLE_RATE):
    """Validasi unggahan sesuai Tabel 10 laporan, lalu decode ke mono target_sr."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise AudioValidationError(f"Ukuran berkas melebihi batas {MAX_UPLOAD_BYTES // 2**20} MB.", "ukuran")
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioValidationError("Format berkas tidak didukung. Berkas harus .wav yang valid.", "format")
    # ukuran di header lebih besar dari isi berarti berkas terpotong (0 dan 0xFFFFFFFF dipakai perekam streaming)
    declared = int.from_bytes(data[4:8], "little")
    if declared not in (0, 0xFFFFFFFF) and declared + 8 > len(data):
        raise _unreadable()
    try:
        info = sf.info(io.BytesIO(data))
        if info.samplerate <= 0 or info.frames <= 0:
            raise _unreadable()
        duration = info.frames / info.samplerate
        if duration + 1e-9 < MIN_DURATION:
            raise AudioValidationError(
                f"Durasi terlalu pendek ({duration:.2f} detik), minimal {MIN_DURATION} detik.", "pendek")
        if duration - 1e-9 > MAX_DURATION:
            raise AudioValidationError(
                f"Durasi terlalu panjang ({duration:.2f} detik), maksimal {MAX_DURATION:g} detik.", "panjang")
        samples, sr0 = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except AudioValidationError:
        raise
    except Exception as exc:
        raise _unreadable() from exc

    y = samples.mean(axis=1)
    if not np.all(np.isfinite(y)):
        raise _unreadable()
    if float(np.max(np.abs(y))) < SILENCE_PEAK:
        raise AudioValidationError("Bunyi tidak terdeteksi, klip senyap.", "senyap")
    if sr0 != target_sr:
        y = librosa.resample(y, orig_sr=sr0, target_sr=target_sr)
    return y.astype(np.float32, copy=False), target_sr


def class_scores(pipe, x):
    """Skor setiap kelas: KNN = proporsi bobot tetangga (pers. 24), SVM = suara one-vs-one / (N - 1) (pers. 33)."""
    clf = pipe[-1]
    if not isinstance(clf, SVC):
        return pipe.predict_proba(x)[0]
    ovo = copy.copy(clf)
    ovo.decision_function_shape = "ovo"
    dec = ovo.decision_function(pipe[:-1].transform(x))[0]
    n = len(clf.classes_)
    votes = np.zeros(n)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for (i, j), d in zip(pairs, dec):
        votes[i if d > 0 else j] += 1
    return votes / (n - 1)


def predict_clip(bundle, y, sr, model_key="terbaik"):
    """Prapemrosesan, ekstraksi fitur, dan prediksi satu sinyal."""
    cfg = bundle["config"]
    key = resolve_model_key(bundle, model_key)
    pipe = bundle["models"][key]["pipeline"]
    clip = preprocess_signal(y, sr, cfg["clip_duration"], cfg["top_db"])
    vec, chroma = extract_features(clip, sr, return_chroma=True)
    x = select_features(vec[None, :], bundle["feature_set"])
    chords = bundle["chords"]
    label = chords[int(pipe.predict(x)[0])]
    scores = {chords[int(c)]: float(s) for c, s in zip(pipe.classes_, class_scores(pipe, x))}
    return {
        "kunci": label,
        "keyakinan": scores[label],
        "skor": scores,
        "model": key,
        "klip": clip,
        "chroma": chroma,
        "vektor_fitur": vec,
    }


def classify_upload(bundle, data, name, model_key="terbaik", db_path=DB_PATH):
    """Validasi, prediksi, dan pencatatan riwayat untuk satu unggahan."""
    start = time.perf_counter()
    y, sr = decode_wav_bytes(data)
    result = predict_clip(bundle, y, sr, model_key)
    result.update(waktu_detik=time.perf_counter() - start, nama=name, id_riwayat=None, riwayat_gagal=False)
    try:
        result["id_riwayat"] = add_history(
            name, result["model"], bundle["feature_set"], result["kunci"], result["keyakinan"], db_path)
    except (sqlite3.Error, OSError, LookupError):
        result["riwayat_gagal"] = True
    return result
