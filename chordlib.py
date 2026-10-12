"""chordlib.py

Pustaka inti proyek Klasifikasi Kunci Gitar (KNN dan SVM pada fitur Chroma
dan MFCC). Seluruh notebook dan aplikasi Streamlit mengimpor modul ini agar
pra pemrosesan, ekstraksi fitur, dan prediksi memakai kode yang sama persis
pada saat pelatihan maupun pada saat aplikasi dijalankan.

Isi modul, berurutan:
    1. Konfigurasi dan jalur berkas
    2. Pra pemrosesan audio dan validasi unggahan
    3. Ekstraksi fitur
    4. Pemuatan dataset Kaggle Guitar Chords V3
    5. Pembagian data dan pengodean label
    6. Model, pencarian hiperparameter, dan evaluasi
    7. Uji ketahanan dan uji statistik
    8. Penyimpanan model dan layanan prediksi
    9. Riwayat prediksi (SQLite)
   10. Fungsi visualisasi

Catatan keamanan: berkas model disimpan dengan joblib (format pickle).
Muat hanya berkas model yang dihasilkan sendiri oleh notebook 02.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path

import joblib
import librosa
import numpy as np
import sklearn
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------------------
# 1. Konfigurasi dan jalur berkas
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
ARTIFACT_DIR = BASE_DIR / "artifacts"

FEATURES_PATH = DATA_PROCESSED_DIR / "fitur.npz"
META_PATH = DATA_PROCESSED_DIR / "meta.json"
MODEL_PATH = ARTIFACT_DIR / "chord_classifier.joblib"
EVAL_PATH = ARTIFACT_DIR / "hasil_evaluasi.json"
ROBUST_PATH = ARTIFACT_DIR / "hasil_ketahanan.json"
HISTORY_DB_PATH = ARTIFACT_DIR / "riwayat_prediksi.db"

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


# ---------------------------------------------------------------------------
# 2. Pra pemrosesan audio dan validasi unggahan
# ---------------------------------------------------------------------------

class AudioValidationError(ValueError):
    """Berkas audio tidak memenuhi ketentuan masukan; pesan siap ditampilkan ke pengguna."""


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


def decode_wav_bytes(data, target_sr=SAMPLE_RATE):
    """Memvalidasi dan mendekode unggahan WAV menjadi sinyal mono pada target_sr.

    Validasi mengikuti rancangan pengujian laporan: ukuran paling besar 10 MB,
    isi harus WAV yang valid (bukan hanya ekstensi), durasi minimal 0,5 detik,
    dan klip tidak boleh senyap. Setiap pelanggaran memunculkan
    AudioValidationError dengan pesan berbahasa Indonesia.
    """
    import soundfile as sf

    if len(data) > MAX_UPLOAD_BYTES:
        raise AudioValidationError(
            f"Ukuran berkas melebihi batas {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioValidationError("Format berkas tidak didukung. Berkas harus berformat .wav yang valid.")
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
        raise AudioValidationError("Berkas WAV rusak atau tidak dapat dibaca.") from exc

    y = samples.mean(axis=1)
    if not np.all(np.isfinite(y)):
        raise AudioValidationError("Berkas WAV memuat nilai sampel yang tidak valid.")
    if float(np.max(np.abs(y))) < SILENCE_PEAK:
        raise AudioValidationError("Bunyi tidak terdeteksi. Klip tampak senyap.")
    if sr0 != target_sr:
        y = librosa.resample(y, orig_sr=sr0, target_sr=target_sr)
    return y.astype(np.float32, copy=False), target_sr


# ---------------------------------------------------------------------------
# 3. Ekstraksi fitur
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# 4. Pemuatan dataset Kaggle Guitar Chords V3
# ---------------------------------------------------------------------------

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3"}
DATASET_LABEL = "Kaggle Guitar Chords V3 (Fabiana Vinci)"
_KNOWN_LABELS = {c.lower(): c for c in SOURCE_CHORDS}
_SYNTH_TOKENS = {"synthetic", "synth", "sintetis", "sintetik", "artificial", "midi", "virtual"}
_REAL_TOKENS = {"real", "asli", "acoustic", "akustik", "electric", "elektrik", "recorded", "human"}
_OTHER, _AMBIGUOUS = "__kunci_lain__", "__ambigu__"
_MAX_EXAMPLES = 5


def _tokens(text):
    return [t for t in re.split(r"[^A-Za-z]+", text) if t]


def parse_label(path, root, chords=CHORDS):
    """Menentukan label kunci dari nama folder atau nama berkas.

    Urutan pencarian: folder terdalam, nama berkas, lalu folder di atasnya.
    Pencocokan memakai token utuh (tidak peka huruf besar kecil) terhadap
    kedelapan nama kunci dataset. Bagian yang memuat lebih dari satu nama kunci
    dianggap ambigu dan berkasnya dilewati. Mengembalikan label, _OTHER (kunci
    di luar kelima kelas), _AMBIGUOUS, atau None bila tidak ada nama kunci.
    """
    rel = Path(path).relative_to(root)
    folders = list(reversed(rel.parts[:-1]))
    order = folders[:1] + [rel.stem] + folders[1:]
    for part in order:
        found = {_KNOWN_LABELS[t.lower()] for t in _tokens(part) if t.lower() in _KNOWN_LABELS}
        if len(found) == 1:
            label = next(iter(found))
            return label if label in chords else _OTHER
        if len(found) > 1:
            return _AMBIGUOUS
    return None


def infer_source(path, root):
    """Menduga sumber rekaman (asli atau sintetis) dari kata kunci pada jalur berkas.

    Dataset Guitar Chords V3 memuat rekaman gitar asli dan gitar sintetis. Bila
    jalur berkas tidak memuat kata kunci yang dikenal, hasilnya "tidak diketahui"
    dan skenario 4 (lintas sumber) dilewati.
    """
    tokens = {t.lower() for part in Path(path).relative_to(root).parts for t in _tokens(Path(part).stem)}
    is_synth, is_real = bool(tokens & _SYNTH_TOKENS), bool(tokens & _REAL_TOKENS)
    if is_synth and not is_real:
        return "sintetis"
    if is_real and not is_synth:
        return "asli"
    return "tidak diketahui"


def describe_directory(root, max_items=12):
    """Ringkasan isi folder untuk membantu mendiagnosis struktur dataset yang tidak dikenali."""
    root = Path(root)
    if not root.exists():
        return f"Folder {root} tidak ada."
    audio = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)
    others = sum(1 for p in root.rglob("*") if p.is_file()) - len(audio)
    lines = [f"Folder {root}: {len(audio)} berkas audio, {others} berkas lain."]
    top = sorted(p for p in root.iterdir())[:max_items]
    for p in top:
        n = sum(1 for q in audio if p == q or p in q.parents)
        lines.append(f"  {p.name}{'/' if p.is_dir() else ''}: {n} berkas audio")
    if audio:
        lines.append("Contoh jalur berkas audio:")
        lines += [f"  {q.relative_to(root)}" for q in audio[:_MAX_EXAMPLES]]
    return "\n".join(lines)


def discover_audio_files(root, chords=CHORDS):
    """Menelusuri root secara rekursif. Mengembalikan (daftar rekaman, laporan penyaringan)."""
    root = Path(root)
    report = {
        "total_audio": 0, "dipakai": 0, "kunci_lain": 0, "ambigu": 0, "tanpa_label": 0,
        "contoh_ambigu": [], "contoh_tanpa_label": [],
    }
    records = []
    if not root.exists():
        return records, report
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS):
        report["total_audio"] += 1
        label = parse_label(path, root, chords)
        rel = str(path.relative_to(root))
        if label is None:
            report["tanpa_label"] += 1
            if len(report["contoh_tanpa_label"]) < _MAX_EXAMPLES:
                report["contoh_tanpa_label"].append(rel)
        elif label == _OTHER:
            report["kunci_lain"] += 1
        elif label == _AMBIGUOUS:
            report["ambigu"] += 1
            if len(report["contoh_ambigu"]) < _MAX_EXAMPLES:
                report["contoh_ambigu"].append(rel)
        else:
            records.append({"path": path, "label": label, "source": infer_source(path, root)})
            report["dipakai"] += 1
    return records, report


@dataclass
class Dataset:
    """Klip dataset yang sudah dinormalisasi dan dipotong senyapnya, beserta metadata."""

    signals: list
    labels: np.ndarray
    sources: np.ndarray
    names: np.ndarray
    paths: np.ndarray
    root: str
    dataset_label: str
    report: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.labels)

    @property
    def fingerprint(self):
        """Sidik jari dataset untuk memastikan notebook berikutnya memakai data yang sama."""
        digest = hashlib.sha1()
        for name, label, source, sig in zip(self.names, self.labels, self.sources, self.signals):
            digest.update(f"{name}|{label}|{source}|{len(sig)};".encode())
        return digest.hexdigest()

    def get_raw(self, i):
        """Sinyal mentah klip ke-i (sebelum normalisasi dan pemotongan senyap)."""
        return load_audio_file(self.paths[i], SAMPLE_RATE)


def load_dataset(root=DATA_RAW_DIR, chords=CHORDS, top_db=TOP_DB, verbose=True):
    """Memuat dataset Kaggle yang sudah diunduh ke folder root (bawaan: data/raw/).

    Tidak ada pengunduhan otomatis dan tidak ada data pengganti. Bila folder
    kosong, label tidak dapat dikenali, atau suatu kelas hampir kosong, fungsi
    ini berhenti dengan keterangan struktur folder agar penyebabnya mudah dicari.
    """
    root = Path(root)
    records, report = discover_audio_files(root, chords)
    if not records:
        raise FileNotFoundError(
            f"Tidak ada berkas audio berlabel pada {root}.\n{describe_directory(root)}\n"
            f"Contoh berkas tanpa label: {report['contoh_tanpa_label']}\n"
            "Letakkan dataset Guitar Chords V3 yang sudah diunduh pada folder tersebut. "
            "Nama folder atau nama berkas harus memuat nama kunci (Am, Bb, Bdim, C, Dm, Em, F, G)."
        )
    signals, kept, gagal = [], [], []
    for n, rec in enumerate(records, start=1):
        if verbose and n % 500 == 0:
            print(f"Memuat berkas {n} dari {len(records)}")
        try:
            y = load_audio_file(rec["path"], SAMPLE_RATE)
        except Exception as exc:
            gagal.append(f"{rec['path']} ({type(exc).__name__})")
            continue
        if y.size == 0 or not np.all(np.isfinite(y)) or float(np.max(np.abs(y))) < SILENCE_PEAK:
            gagal.append(f"{rec['path']} (senyap atau tidak valid)")
            continue
        signals.append(trim_signal(y, top_db))
        kept.append(rec)
    report = dict(report, gagal_dimuat=len(gagal), contoh_gagal=gagal[:_MAX_EXAMPLES])

    labels = np.array([r["label"] for r in kept])
    counts = class_counts(labels, chords)
    if min(counts.values()) < 10:
        raise ValueError(
            f"Setiap kelas memerlukan minimal 10 klip yang berhasil dimuat, tetapi diperoleh {counts}.\n"
            f"{describe_directory(root)}\nLaporan penyaringan: {report}"
        )
    return Dataset(
        signals=signals,
        labels=labels,
        sources=np.array([r["source"] for r in kept]),
        names=np.array([str(Path(r["path"]).relative_to(root)) for r in kept]),
        paths=np.array([str(r["path"]) for r in kept]),
        root=str(root),
        dataset_label=DATASET_LABEL,
        report=report,
    )


def class_counts(labels, chords=CHORDS):
    return {c: int(np.sum(np.asarray(labels) == c)) for c in chords}


# ---------------------------------------------------------------------------
# 5. Pembagian data dan pengodean label
# ---------------------------------------------------------------------------

def encode_labels(labels, chords=CHORDS):
    index = {c: i for i, c in enumerate(chords)}
    return np.array([index[str(label)] for label in labels], dtype=int)


def decode_labels(codes, chords=CHORDS):
    return np.array([chords[int(c)] for c in codes])


def split_indices(y_encoded, test_size=TEST_SIZE, seed=RANDOM_STATE):
    """Pembagian latih dan uji berstrata (80 : 20) dengan random_state tetap."""
    idx = np.arange(len(y_encoded))
    return train_test_split(idx, test_size=test_size, random_state=seed, stratify=y_encoded)


def cv_splitter(n_splits=CV_FOLDS, seed=RANDOM_STATE):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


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


def save_features(ds, X, clip_duration):
    """Menyimpan matriks fitur (tanpa pickle) dan metadata dataset."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FEATURES_PATH,
        X=np.asarray(X, dtype=np.float32),
        y=np.asarray(ds.labels, dtype=str),
        sumber=np.asarray(ds.sources, dtype=str),
        nama=np.asarray(ds.names, dtype=str),
    )
    meta = {
        "dataset_label": ds.dataset_label,
        "data_dir": ds.root,
        "fingerprint": ds.fingerprint,
        "n_sampel": int(len(ds)),
        "jumlah_per_kelas": class_counts(ds.labels),
        "jumlah_per_sumber": {str(s): int(np.sum(ds.sources == s)) for s in np.unique(ds.sources)},
        "clip_duration": float(clip_duration),
        "dimensi_fitur": int(np.asarray(X).shape[1]),
        "laporan_penyaringan": ds.report,
        "versi": {"librosa": librosa.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
    }
    save_json(meta, META_PATH)
    return meta


def load_features():
    """Memuat fitur dan metadata yang dihasilkan notebook 01."""
    if not FEATURES_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("Berkas fitur belum ada. Jalankan notebook 01_data_dan_fitur.ipynb terlebih dahulu.")
    with np.load(FEATURES_PATH, allow_pickle=False) as z:
        X, y, sumber, nama = z["X"], z["y"], z["sumber"], z["nama"]
    return X, y, sumber, nama, load_json(META_PATH)


# ---------------------------------------------------------------------------
# 6. Model, pencarian hiperparameter, dan evaluasi
# ---------------------------------------------------------------------------

KNN_GRID = {
    "clf__n_neighbors": [1, 3, 5, 7, 9, 11],
    "clf__weights": ["uniform", "distance"],
    "clf__metric": ["euclidean", "manhattan", "cosine"],
}
_C_VALUES = [0.1, 1, 10, 100]
_GAMMA_VALUES = ["scale", 0.01, 0.1, 1]
SVM_GRID = [
    {"clf__kernel": ["linear"], "clf__C": _C_VALUES},
    {"clf__kernel": ["rbf"], "clf__C": _C_VALUES, "clf__gamma": _GAMMA_VALUES},
    {"clf__kernel": ["poly"], "clf__C": _C_VALUES, "clf__gamma": _GAMMA_VALUES},
]


def make_pipeline(algo, params=None, probability=False):
    """Pipeline standardisasi z-score diikuti KNN atau SVM.

    Scaler berada di dalam Pipeline sehingga parameternya dipelajari hanya dari
    data latih pada setiap lipatan validasi silang (tanpa kebocoran data uji).
    """
    if algo == "knn":
        clf = KNeighborsClassifier()
    elif algo == "svm":
        clf = SVC(probability=probability, random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Algoritma tidak dikenal: {algo}")
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    if params:
        pipe.set_params(**params)
    return pipe


def grid_search(algo, X_train, y_train, n_jobs=-1):
    """GridSearchCV dengan validasi silang berstrata lima lipatan dan skor F1 macro.

    Pencarian SVM memakai probability=False agar jauh lebih cepat. Estimasi
    probabilitas dilatih terpisah pada model akhir (lihat notebook 02), dan
    tidak mengubah label prediksi karena predict() memakai fungsi keputusan.
    """
    grid = KNN_GRID if algo == "knn" else SVM_GRID
    search = GridSearchCV(
        make_pipeline(algo),
        grid,
        scoring="f1_macro",
        cv=cv_splitter(),
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


def evaluate_model(model, X_test, y_test, chords=CHORDS):
    """Akurasi, precision, recall, F1 per kelas dan macro, confusion matrix, serta waktu prediksi."""
    labels = list(range(len(chords)))
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    elapsed = time.perf_counter() - t0
    p, r, f, s = precision_recall_fscore_support(y_test, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(np.mean(p)),
        "recall_macro": float(np.mean(r)),
        "f1_macro": float(np.mean(f)),
        "per_kelas": {
            c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(chords)
        },
        "confusion_matrix": cm.tolist(),
        "waktu_prediksi_ms": 1000.0 * elapsed / max(len(y_test), 1),
    }


def confusion_pairs(cm, chords=CHORDS):
    """Pasangan kunci terurut menurut jumlah pertukaran n_ij + n_ji, beserta nada bersamanya."""
    cm = np.asarray(cm)
    shared = shared_notes_matrix(chords)
    rows = []
    for i, j in combinations(range(len(chords)), 2):
        rows.append(
            {
                "pasangan": f"{chords[i]} dan {chords[j]}",
                "pertukaran": int(cm[i, j] + cm[j, i]),
                "nada_bersama": int(shared[i, j]),
                "kemiripan_kosinus": round(float(shared[i, j]) / 3.0, 2),
            }
        )
    return sorted(rows, key=lambda r: (-r["pertukaran"], -r["nada_bersama"], r["pasangan"]))


def pairs_correlation(pairs):
    """Korelasi Spearman antara jumlah pertukaran dan jumlah nada bersama. None bila tidak terdefinisi."""
    x = [p["nada_bersama"] for p in pairs]
    y = [p["pertukaran"] for p in pairs]
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rho, pval = stats.spearmanr(x, y)
    return {"rho": float(rho), "p": float(pval)}


def select_best(candidates, tol=TIE_TOLERANCE):
    """Kriteria pemilihan model terbaik sesuai laporan (bagian 3.5.2).

    1. F1 macro validasi silang tertinggi.
    2. Bila selisihnya tidak lebih dari tol, akurasi uji yang lebih tinggi.
    3. Bila masih setara, waktu prediksi yang lebih singkat.
    Mengembalikan (kandidat terpilih, alasan).
    """
    top = max(c["cv_f1_macro"] for c in candidates)
    pool = [c for c in candidates if top - c["cv_f1_macro"] <= tol]
    if len(pool) == 1:
        return pool[0], "F1 macro validasi silang tertinggi."
    best_acc = max(c["accuracy"] for c in pool)
    pool2 = [c for c in pool if best_acc - c["accuracy"] <= 1e-9]
    if len(pool2) == 1:
        return pool2[0], f"F1 macro validasi silang setara (selisih paling besar {tol}); dipilih akurasi uji tertinggi."
    best = min(pool2, key=lambda c: c["waktu_prediksi_ms"])
    return best, "F1 macro validasi silang dan akurasi uji setara; dipilih waktu prediksi tersingkat."


# ---------------------------------------------------------------------------
# 7. Uji ketahanan dan uji statistik
# ---------------------------------------------------------------------------

def add_gaussian_noise(y, snr_db, rng):
    """Menambah derau Gaussian pada rasio sinyal terhadap derau (SNR) tertentu."""
    power = float(np.mean(np.square(y, dtype=np.float64)))
    if power <= 0.0:
        return y
    noise_power = power / (10.0 ** (snr_db / 10.0))
    return (y + rng.normal(0.0, np.sqrt(noise_power), size=y.shape)).astype(np.float32)


def five_by_two_cv_ttest(make_a, make_b, X, y, n_repeats=5, seed=RANDOM_STATE):
    """Uji t berpasangan 5x2 cv (Dietterich) untuk membandingkan dua pengklasifikasi pada akurasi.

    make_a dan make_b adalah fungsi tanpa argumen yang mengembalikan estimator baru.
    """
    diffs = np.zeros((n_repeats, 2))
    for i in range(n_repeats):
        for j, (a, b) in enumerate(StratifiedKFold(2, shuffle=True, random_state=seed + i).split(X, y)):
            acc = []
            for make in (make_a, make_b):
                model = make().fit(X[a], y[a])
                acc.append(accuracy_score(y[b], model.predict(X[b])))
            diffs[i, j] = acc[0] - acc[1]
    variances = ((diffs - diffs.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    denom = float(np.sqrt(variances.mean()))
    if denom < 1e-12:
        t_stat = 0.0 if abs(diffs[0, 0]) < 1e-12 else float(np.sign(diffs[0, 0]) * np.inf)
        p_value = 1.0 if t_stat == 0.0 else 0.0
    else:
        t_stat = float(diffs[0, 0] / denom)
        p_value = float(2.0 * stats.t.sf(abs(t_stat), df=n_repeats))
    return {"t": t_stat, "p": p_value, "selisih_rerata": float(diffs.mean()), "derajat_bebas": n_repeats}


# ---------------------------------------------------------------------------
# 8. Penyimpanan model dan layanan prediksi
# ---------------------------------------------------------------------------

_BUNDLE_KEYS = {"models", "model_terbaik", "feature_set", "config", "chords", "dataset_label", "versi"}


def build_bundle(models, best_key, feature_set, clip_duration, dataset_label, fingerprint):
    return {
        "models": models,
        "model_terbaik": best_key,
        "feature_set": feature_set,
        "config": config_dict(clip_duration),
        "chords": list(CHORDS),
        "dataset_label": dataset_label,
        "fingerprint": fingerprint,
        "versi": {"librosa": librosa.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
    }


def save_bundle(bundle, path=MODEL_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path=MODEL_PATH):
    """Memuat model terlatih. Menambahkan kunci 'peringatan' bila versi pustaka berbeda."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Berkas model tidak ditemukan: {path.name}. Jalankan notebook 01 dan 02 terlebih dahulu.")
    bundle = joblib.load(path)
    missing = _BUNDLE_KEYS - set(bundle)
    if missing:
        raise ValueError(f"Berkas model tidak lengkap, kunci hilang: {sorted(missing)}. Latih ulang lewat notebook 02.")
    warnings_out = []
    saved = bundle["versi"].get("sklearn", "")
    if saved.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        warnings_out.append(
            f"Model dilatih dengan scikit-learn {saved}, sedangkan lingkungan ini memakai {sklearn.__version__}. "
            "Latih ulang lewat notebook 02 bila hasil tampak janggal."
        )
    bundle["peringatan"] = warnings_out
    return bundle


def resolve_model_key(bundle, model_key):
    return bundle["model_terbaik"] if model_key == "terbaik" else model_key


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


# ---------------------------------------------------------------------------
# 9. Riwayat prediksi (SQLite)
# ---------------------------------------------------------------------------

def _clean_name(name):
    cleaned = "".join(ch for ch in str(name) if ch.isprintable())
    return cleaned[:120] or "tanpa_nama"


def init_history(path=HISTORY_DB_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as con, con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS prediksi ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, waktu TEXT NOT NULL, nama_berkas TEXT NOT NULL, "
            "model TEXT NOT NULL, kunci TEXT NOT NULL, keyakinan REAL NOT NULL)"
        )


def add_history(nama_berkas, model, kunci, keyakinan, path=HISTORY_DB_PATH):
    init_history(path)
    with closing(sqlite3.connect(path)) as con, con:
        con.execute(
            "INSERT INTO prediksi (waktu, nama_berkas, model, kunci, keyakinan) VALUES (?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), _clean_name(nama_berkas), str(model), str(kunci), float(keyakinan)),
        )


def list_history(limit=200, path=HISTORY_DB_PATH):
    init_history(path)
    with closing(sqlite3.connect(path)) as con:
        cur = con.execute(
            "SELECT waktu, nama_berkas, model, kunci, keyakinan FROM prediksi ORDER BY id DESC LIMIT ?",
            (int(limit),),
        )
        return cur.fetchall()


def clear_history(path=HISTORY_DB_PATH):
    init_history(path)
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("DELETE FROM prediksi")


# ---------------------------------------------------------------------------
# 10. Fungsi visualisasi (hanya memakai objek Axes matplotlib)
# ---------------------------------------------------------------------------

def plot_waveform(ax, y, sr=SAMPLE_RATE, title="Waveform"):
    ax.plot(np.arange(len(y)) / sr, y, linewidth=0.6)
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitudo")
    ax.set_title(title)


def plot_chromagram(ax, chroma, sr=SAMPLE_RATE, title="Chromagram"):
    duration = chroma.shape[1] * HOP_LENGTH / sr
    ax.imshow(chroma, origin="lower", aspect="auto", extent=[0, duration, -0.5, 11.5], cmap="magma", vmin=0, vmax=1)
    ax.set_yticks(range(12))
    ax.set_yticklabels(PITCH_CLASSES, fontsize=7)
    ax.set_xlabel("Waktu (detik)")
    ax.set_title(title)


def plot_confusion_matrix(ax, cm, chords=CHORDS, title="Confusion matrix"):
    cm = np.asarray(cm)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(chords)))
    ax.set_yticks(range(len(chords)))
    ax.set_xticklabels(chords)
    ax.set_yticklabels(chords)
    ax.set_xlabel("Kelas prediksi")
    ax.set_ylabel("Kelas aktual")
    ax.set_title(title)
    threshold = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="white" if cm[i, j] > threshold else "black")

