import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import sklearn
from joblib import Parallel, delayed

from .config import (
    CHORDS, DATA_PROCESSED_DIR, DATA_RAW_DIR, DATASET_LABEL, FEATURES_PATH, META_PATH, SAMPLE_RATE,
    SILENCE_PEAK, SOURCE_CHORDS, SOURCE_REAL, SOURCE_SYNTH, SOURCE_UNKNOWN, TOP_DB, load_json, save_json,
)
from .preprocessing import load_audio_file, trim_signal

__all__ = [
    "AUDIO_EXTENSIONS", "parse_label", "parse_session", "infer_source", "describe_directory",
    "discover_audio_files", "Dataset", "load_dataset", "class_counts", "save_features", "load_features",
]

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3"}
_KNOWN_LABELS = {c.lower(): c for c in SOURCE_CHORDS}
_OTHER, _AMBIGUOUS = "__kunci_lain__", "__ambigu__"
_MAX_EXAMPLES = 5

# nama berkas: <kunci>_<gitar>_<nomor cara petik>.wav
_TAKE_SUFFIX = re.compile(r"[_\-. ]*\d+[_\-. ]*$")
# salah ketik nama gitar di dataset
_SESSION_TYPOS = {"acusticbgjo": "acusticgbjo", "classiccleangb": "classiccleangbjo"}
# gitar sintetis dibuat dengan GarageBand (GB) dan plugin (Plug)
_SYNTH_SESSION = re.compile(r"plug\d*$|gb(jo)?$")
_SYNTH_TOKENS = {"synthetic", "synth", "sintetis", "sintetik", "artificial", "midi", "virtual"}


def _tokens(text):
    return [t for t in re.split(r"[^A-Za-z]+", text) if t]


def parse_label(path, root, chords=CHORDS):
    """Label dari folder terdalam, lalu nama berkas, lalu folder di atasnya."""
    rel = Path(path).relative_to(root)
    folders = list(reversed(rel.parts[:-1]))
    for part in folders[:1] + [rel.stem] + folders[1:]:
        found = {_KNOWN_LABELS[t.lower()] for t in _tokens(part) if t.lower() in _KNOWN_LABELS}
        if len(found) == 1:
            label = found.pop()
            return label if label in chords else _OTHER
        if len(found) > 1:
            return _AMBIGUOUS
    return None


def parse_session(path, label):
    """Nama gitar yang sudah dinormalkan, atau None bila pola nama tidak cocok."""
    match = re.match(rf"{re.escape(label)}[_\- ]+(.+)$", Path(path).stem, flags=re.IGNORECASE)
    if not match:
        return None
    rest, n_take = _TAKE_SUFFIX.subn("", match.group(1))
    key = re.sub(r"[^a-z0-9]", "", rest.lower()).replace("acustiic", "acustic")
    if not n_take or not key:
        return None
    return _SESSION_TYPOS.get(key, key)


def infer_source(path, root, session=None):
    """Sumber rekaman: asli, sintetis, atau tidak diketahui."""
    tokens = {t.lower() for part in Path(path).relative_to(root).parts for t in _tokens(Path(part).stem)}
    if tokens & _SYNTH_TOKENS:
        return SOURCE_SYNTH
    if session is None:
        return SOURCE_UNKNOWN
    return SOURCE_SYNTH if _SYNTH_SESSION.search(session) else SOURCE_REAL


def describe_directory(root, max_items=12):
    """Ringkasan isi folder untuk pesan error saat dataset tidak dikenali."""
    root = Path(root)
    if not root.exists():
        return f"Folder {root} tidak ada."
    files = [p for p in root.rglob("*") if p.is_file()]
    audio = sorted(p for p in files if p.suffix.lower() in AUDIO_EXTENSIONS)
    lines = [f"Folder {root}: {len(audio)} berkas audio, {len(files) - len(audio)} berkas lain."]
    for p in sorted(root.iterdir())[:max_items]:
        n = sum(1 for q in audio if p == q or p in q.parents)
        lines.append(f"  {p.name}{'/' if p.is_dir() else ''}: {n} berkas audio")
    if audio:
        lines.append("Contoh:")
        lines += [f"  {q.relative_to(root)}" for q in audio[:_MAX_EXAMPLES]]
    return "\n".join(lines)


def _note(report, key, value):
    report[key] += 1
    examples = report[f"contoh_{key}"]
    if len(examples) < _MAX_EXAMPLES:
        examples.append(value)


def discover_audio_files(root, chords=CHORDS):
    """Cari berkas audio berlabel di root. Mengembalikan (rekaman, laporan penyaringan)."""
    root = Path(root)
    report = {"total_audio": 0, "dipakai": 0, "kunci_lain": 0, "ambigu": 0, "tanpa_label": 0, "tanpa_sesi": 0,
              "contoh_ambigu": [], "contoh_tanpa_label": [], "contoh_tanpa_sesi": []}
    records = []
    if not root.exists():
        return records, report
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS):
        report["total_audio"] += 1
        label = parse_label(path, root, chords)
        rel = path.relative_to(root).as_posix()
        if label is None:
            _note(report, "tanpa_label", rel)
        elif label == _OTHER:
            report["kunci_lain"] += 1
        elif label == _AMBIGUOUS:
            _note(report, "ambigu", rel)
        else:
            session = parse_session(path, label)
            if session is None:
                _note(report, "tanpa_sesi", rel)
            records.append({
                "path": path, "name": rel, "label": label,
                # berkas tanpa sesi dijadikan kelompok sendiri
                "session": session or f"berkas:{rel}",
                "source": infer_source(path, root, session),
            })
            report["dipakai"] += 1
    return records, report


@dataclass
class Dataset:
    """Klip yang sudah dinormalisasi dan dipotong senyapnya beserta metadatanya."""
    signals: list
    labels: np.ndarray
    sources: np.ndarray
    sessions: np.ndarray
    names: np.ndarray
    paths: np.ndarray
    durations: np.ndarray
    sample_rates: np.ndarray
    root: str
    dataset_label: str
    report: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.labels)

    @property
    def fingerprint(self):
        digest = hashlib.sha1()
        for row in zip(self.names, self.labels, self.sources, self.sessions, self.signals):
            digest.update(f"{row[0]}|{row[1]}|{row[2]}|{row[3]}|{len(row[4])};".encode())
        return digest.hexdigest()

    def get_raw(self, i):
        return load_audio_file(self.paths[i], SAMPLE_RATE)


def _read(path, top_db):
    try:
        rate = int(librosa.get_samplerate(str(path)))
        y = load_audio_file(path, SAMPLE_RATE)
    except Exception as exc:
        return None, type(exc).__name__
    if y.size == 0 or not np.all(np.isfinite(y)) or float(np.max(np.abs(y))) < SILENCE_PEAK:
        return None, "senyap atau tidak valid"
    return (rate, len(y) / SAMPLE_RATE, trim_signal(y, top_db)), None


def load_dataset(root=DATA_RAW_DIR, chords=CHORDS, top_db=TOP_DB, verbose=True):
    """Muat dataset dari data/raw dan saring lima kelas."""
    root = Path(root)
    records, report = discover_audio_files(root, chords)
    if not records:
        raise FileNotFoundError(
            f"Tidak ada berkas audio berlabel di {root}.\n{describe_directory(root)}\n"
            "Nama folder atau berkas harus memuat nama kunci (Am, Bb, Bdim, C, Dm, Em, F, G)."
        )
    if verbose:
        print(f"Memuat {len(records)} berkas")
    results = Parallel(n_jobs=-1, prefer="threads")(delayed(_read)(r["path"], top_db) for r in records)

    kept, loaded, gagal = [], [], []
    for rec, (data, err) in zip(records, results):
        if data is None:
            gagal.append(f"{rec['name']} ({err})")
        else:
            kept.append(rec)
            loaded.append(data)
    report.update(gagal_dimuat=len(gagal), contoh_gagal=gagal[:_MAX_EXAMPLES])

    labels = np.array([r["label"] for r in kept])
    counts = class_counts(labels, chords)
    if min(counts.values()) < 10:
        raise ValueError(f"Setiap kelas butuh minimal 10 klip, didapat {counts}.\n{describe_directory(root)}")
    return Dataset(
        signals=[d[2] for d in loaded],
        labels=labels,
        sources=np.array([r["source"] for r in kept]),
        sessions=np.array([r["session"] for r in kept]),
        names=np.array([r["name"] for r in kept]),
        paths=np.array([str(r["path"]) for r in kept]),
        durations=np.array([d[1] for d in loaded], dtype=float),
        sample_rates=np.array([d[0] for d in loaded], dtype=int),
        root=str(root),
        dataset_label=DATASET_LABEL,
        report=report,
    )


def class_counts(labels, chords=CHORDS):
    """Jumlah klip per kelas."""
    labels = np.asarray(labels)
    return {c: int(np.sum(labels == c)) for c in chords}


def save_features(ds, X, clip_duration):
    """Simpan matriks fitur ke fitur.npz dan metadata ke meta.json."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FEATURES_PATH,
        X=np.asarray(X, dtype=np.float32),
        y=np.asarray(ds.labels, dtype=str),
        sumber=np.asarray(ds.sources, dtype=str),
        sesi=np.asarray(ds.sessions, dtype=str),
        nama=np.asarray(ds.names, dtype=str),
    )
    sources = np.unique(ds.sources)
    meta = {
        "dataset_label": ds.dataset_label,
        "data_dir": ds.root,
        "fingerprint": ds.fingerprint,
        "n_sampel": len(ds),
        "jumlah_per_kelas": class_counts(ds.labels),
        "jumlah_per_sumber": {str(s): int(np.sum(ds.sources == s)) for s in sources},
        "jumlah_sesi": int(len(np.unique(ds.sessions))),
        "jumlah_sesi_per_sumber": {str(s): int(len(np.unique(ds.sessions[ds.sources == s]))) for s in sources},
        "clip_duration": float(clip_duration),
        "dimensi_fitur": int(np.asarray(X).shape[1]),
        "laporan_penyaringan": ds.report,
        "versi": {"librosa": librosa.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
    }
    save_json(meta, META_PATH)
    return meta


def load_features():
    """Mengembalikan (X, label, sumber, sesi, nama, meta) dari notebook 01."""
    if not FEATURES_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("Fitur belum ada, jalankan notebook 01 dulu.")
    with np.load(FEATURES_PATH, allow_pickle=False) as z:
        if "sesi" not in z.files:
            raise ValueError("fitur.npz versi lama, jalankan ulang notebook 01.")
        X, y, sumber, sesi, nama = (z[k] for k in ("X", "y", "sumber", "sesi", "nama"))
    return X, y, sumber, sesi, nama, load_json(META_PATH)
