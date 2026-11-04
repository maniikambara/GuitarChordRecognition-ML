"""Pemuatan dataset Kaggle Guitar Chords V3 (FR-01, bagian 3.2 laporan).

Label kunci, sesi rekaman, dan sumber rekaman ditentukan dari nama folder dan
nama berkas. Berkas dataset berpola <kunci>_<gitar>_<nomor cara petik>.wav,
sehingga satu sesi rekaman sama dengan satu gitar yang memainkan setiap kunci
dengan empat cara petik. Sesi dipakai untuk membagi data per kelompok (bagian
3.2.4 laporan) dan sumber dipakai pada skenario 4 (Tabel 10 laporan).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import sklearn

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

# Nomor cara petik di akhir nama berkas, misalnya "_1", "_-01", atau "_1.".
_TAKE_SUFFIX = re.compile(r"[_\-. ]*\d+[_\-. ]*$")
# Salah ketik nama gitar pada dataset yang membuat satu gitar bernama berbeda di kunci tertentu.
_SESSION_TYPOS = {"acusticbgjo": "acusticgbjo", "classiccleangb": "classiccleangbjo"}
# Halaman dataset menyebut bagian sintetis dibuat dengan GarageBand (GB) dan sebuah plugin (Plug).
_SYNTH_SESSION = re.compile(r"plug\d*$|gb(jo)?$")
_SYNTH_TOKENS = {"synthetic", "synth", "sintetis", "sintetik", "artificial", "midi", "virtual"}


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


def parse_session(path, label):
    """Nama sesi rekaman (satu gitar) dari nama berkas berpola <kunci>_<gitar>_<nomor cara petik>.

    Nama dinormalkan (huruf kecil, hanya huruf dan angka) dan salah ketik yang
    diketahui diperbaiki, sehingga satu gitar memperoleh satu nama pada semua
    kunci. Mengembalikan None bila pola nama berkas tidak dikenali.
    """
    match = re.match(rf"{re.escape(label)}[_\- ]+(.+)$", Path(path).stem, flags=re.IGNORECASE)
    if not match:
        return None
    rest, n_take = _TAKE_SUFFIX.subn("", match.group(1))
    key = re.sub(r"[^a-z0-9]", "", rest.lower()).replace("acustiic", "acustic")
    if not n_take or not key:
        return None
    return _SESSION_TYPOS.get(key, key)


def infer_source(path, root, session=None):
    """Sumber rekaman: gitar asli atau gitar sintetis.

    Sesi yang namanya berakhiran Plug atau GB adalah gitar sintetis, sesi lain
    adalah gitar asli (sesuai keterangan halaman dataset: 35 gitar sintetis dan
    20 gitar asli). Bila sesi tidak dikenali dan jalur berkas tidak memuat kata
    kunci sintetis, hasilnya "tidak diketahui".
    """
    tokens = {t.lower() for part in Path(path).relative_to(root).parts for t in _tokens(Path(part).stem)}
    if tokens & _SYNTH_TOKENS:
        return SOURCE_SYNTH
    if session is None:
        return SOURCE_UNKNOWN
    return SOURCE_SYNTH if _SYNTH_SESSION.search(session) else SOURCE_REAL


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
        "total_audio": 0, "dipakai": 0, "kunci_lain": 0, "ambigu": 0, "tanpa_label": 0, "tanpa_sesi": 0,
        "contoh_ambigu": [], "contoh_tanpa_label": [], "contoh_tanpa_sesi": [],
    }
    records = []
    if not root.exists():
        return records, report
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS):
        report["total_audio"] += 1
        label = parse_label(path, root, chords)
        rel = path.relative_to(root).as_posix()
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
            session = parse_session(path, label)
            if session is None:
                report["tanpa_sesi"] += 1
                if len(report["contoh_tanpa_sesi"]) < _MAX_EXAMPLES:
                    report["contoh_tanpa_sesi"].append(rel)
            records.append({
                "path": path, "name": rel, "label": label,
                # Berkas tanpa sesi menjadi kelompok tersendiri agar tetap dapat dibagi per kelompok.
                "session": session if session is not None else f"berkas:{rel}",
                "source": infer_source(path, root, session),
            })
            report["dipakai"] += 1
    return records, report


@dataclass
class Dataset:
    """Klip dataset yang sudah dinormalisasi dan dipotong senyapnya, beserta metadata."""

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
        """Sidik jari dataset untuk memastikan notebook berikutnya memakai data yang sama."""
        digest = hashlib.sha1()
        for name, label, source, session, sig in zip(self.names, self.labels, self.sources, self.sessions, self.signals):
            digest.update(f"{name}|{label}|{source}|{session}|{len(sig)};".encode())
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
    signals, kept, rates, gagal = [], [], [], []
    for n, rec in enumerate(records, start=1):
        if verbose and n % 500 == 0:
            print(f"Memuat berkas {n} dari {len(records)}")
        try:
            rate = int(librosa.get_samplerate(str(rec["path"])))
            y = load_audio_file(rec["path"], SAMPLE_RATE)
        except Exception as exc:
            gagal.append(f"{rec['name']} ({type(exc).__name__})")
            continue
        if y.size == 0 or not np.all(np.isfinite(y)) or float(np.max(np.abs(y))) < SILENCE_PEAK:
            gagal.append(f"{rec['name']} (senyap atau tidak valid)")
            continue
        rec["duration"] = len(y) / SAMPLE_RATE
        signals.append(trim_signal(y, top_db))
        kept.append(rec)
        rates.append(rate)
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
        sessions=np.array([r["session"] for r in kept]),
        names=np.array([r["name"] for r in kept]),
        paths=np.array([str(r["path"]) for r in kept]),
        durations=np.array([r["duration"] for r in kept], dtype=float),
        sample_rates=np.array(rates, dtype=int),
        root=str(root),
        dataset_label=DATASET_LABEL,
        report=report,
    )


def class_counts(labels, chords=CHORDS):
    return {c: int(np.sum(np.asarray(labels) == c)) for c in chords}


def save_features(ds, X, clip_duration):
    """Menyimpan matriks fitur (tanpa pickle) dan metadata dataset."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FEATURES_PATH,
        X=np.asarray(X, dtype=np.float32),
        y=np.asarray(ds.labels, dtype=str),
        sumber=np.asarray(ds.sources, dtype=str),
        sesi=np.asarray(ds.sessions, dtype=str),
        nama=np.asarray(ds.names, dtype=str),
    )
    sesi_per_sumber = {
        str(s): int(len(np.unique(ds.sessions[ds.sources == s]))) for s in np.unique(ds.sources)
    }
    meta = {
        "dataset_label": ds.dataset_label,
        "data_dir": ds.root,
        "fingerprint": ds.fingerprint,
        "n_sampel": int(len(ds)),
        "jumlah_per_kelas": class_counts(ds.labels),
        "jumlah_per_sumber": {str(s): int(np.sum(ds.sources == s)) for s in np.unique(ds.sources)},
        "jumlah_sesi": int(len(np.unique(ds.sessions))),
        "jumlah_sesi_per_sumber": sesi_per_sumber,
        "clip_duration": float(clip_duration),
        "dimensi_fitur": int(np.asarray(X).shape[1]),
        "laporan_penyaringan": ds.report,
        "versi": {"librosa": librosa.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
    }
    save_json(meta, META_PATH)
    return meta


def load_features():
    """Memuat fitur dan metadata yang dihasilkan notebook 01.

    Mengembalikan (X, label, sumber, sesi, nama, metadata).
    """
    if not FEATURES_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("Berkas fitur belum ada. Jalankan notebook 01_data_dan_fitur.ipynb terlebih dahulu.")
    with np.load(FEATURES_PATH, allow_pickle=False) as z:
        if "sesi" not in z.files:
            raise ValueError("Berkas fitur belum memuat sesi rekaman. Jalankan ulang notebook 01_data_dan_fitur.ipynb.")
        X, y, sumber, sesi, nama = z["X"], z["y"], z["sumber"], z["sesi"], z["nama"]
    return X, y, sumber, sesi, nama, load_json(META_PATH)
