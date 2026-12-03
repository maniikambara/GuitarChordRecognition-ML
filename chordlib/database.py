"""SQLite sesuai ERD laporan (Gambar 7, Tabel 8). Entitas SKENARIO digabung ke model_klasifikasi.jenis_fitur."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import ALGO_LABELS, BASE_DIR, CHORD_TYPE, CHORDS, DB_PATH, FEATURE_SCENARIO, FEATURE_SETS, MODEL_PATH
from .features import pitch_class_template

__all__ = [
    "save_dataset_records", "save_subsets", "subset_counts", "save_model_results",
    "load_model_results", "add_history", "list_history",
]

# waktu_latih dalam detik, hasil_evaluasi.waktu_prediksi dalam ms per klip,
# prediksi.waktu_prediksi berupa timestamp ISO. Kolom TEXT berisi JSON.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS kelas_kunci (
    id_kelas       INTEGER PRIMARY KEY,
    nama_kunci     TEXT NOT NULL UNIQUE,
    tipe_kunci     TEXT NOT NULL CHECK (tipe_kunci IN ('mayor', 'minor')),
    templat_chroma TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sampel_audio (
    id_sampel      INTEGER PRIMARY KEY,
    id_kelas       INTEGER NOT NULL REFERENCES kelas_kunci (id_kelas),
    nama_gitar     TEXT NOT NULL,
    path_berkas    TEXT NOT NULL UNIQUE,
    sumber_rekaman TEXT NOT NULL,
    durasi_detik   REAL NOT NULL,
    sample_rate    INTEGER NOT NULL,
    subset_data    TEXT CHECK (subset_data IN ('latih', 'uji'))
);
CREATE TABLE IF NOT EXISTS fitur_audio (
    id_fitur     INTEGER PRIMARY KEY,
    id_sampel    INTEGER NOT NULL REFERENCES sampel_audio (id_sampel) ON DELETE CASCADE,
    jenis_fitur  TEXT NOT NULL CHECK (jenis_fitur IN ('chroma', 'mfcc', 'gabungan')),
    dimensi      INTEGER NOT NULL,
    vektor_fitur TEXT NOT NULL,
    UNIQUE (id_sampel, jenis_fitur)
);
CREATE TABLE IF NOT EXISTS model_klasifikasi (
    id_model       INTEGER PRIMARY KEY,
    algoritma      TEXT NOT NULL CHECK (algoritma IN ('knn', 'svm')),
    jenis_fitur    TEXT NOT NULL CHECK (jenis_fitur IN ('chroma', 'mfcc', 'gabungan')),
    hiperparameter TEXT NOT NULL,
    f1_cv          REAL NOT NULL,
    path_model     TEXT,
    UNIQUE (algoritma, jenis_fitur)
);
CREATE TABLE IF NOT EXISTS hasil_evaluasi (
    id_evaluasi      INTEGER PRIMARY KEY,
    id_model         INTEGER NOT NULL UNIQUE REFERENCES model_klasifikasi (id_model) ON DELETE CASCADE,
    akurasi          REAL NOT NULL,
    presisi_makro    REAL NOT NULL,
    recall_makro     REAL NOT NULL,
    f1_makro         REAL NOT NULL,
    metrik_per_kelas TEXT NOT NULL,
    confusion_matrix TEXT NOT NULL,
    waktu_latih      REAL NOT NULL,
    waktu_prediksi   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS prediksi (
    id_prediksi    INTEGER PRIMARY KEY AUTOINCREMENT,
    id_model       INTEGER NOT NULL REFERENCES model_klasifikasi (id_model),
    id_kelas       INTEGER NOT NULL REFERENCES kelas_kunci (id_kelas),
    nama_berkas    TEXT NOT NULL,
    skor_keyakinan REAL NOT NULL,
    waktu_prediksi TEXT NOT NULL
);
"""
_SCHEMA_VERSION = 2
_ready = set()  # basis data yang skemanya sudah dicek di proses ini


def _connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def _db(path):
    """Koneksi ke basis data yang skemanya sudah dibuat."""
    key = str(Path(path).resolve())
    ada = Path(path).exists()
    con = _connect(path)
    if ada and key in _ready:
        return con
    version = con.execute("PRAGMA user_version").fetchone()[0]
    has_tables = con.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0]
    if has_tables and version != _SCHEMA_VERSION:
        con.close()
        raise sqlite3.DatabaseError(f"Skema {Path(path).name} versi lama. Hapus berkasnya lalu jalankan ulang notebook 01 dan 02.")
    con.executescript(_SCHEMA)
    con.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
    con.executemany(
        "INSERT INTO kelas_kunci (nama_kunci, tipe_kunci, templat_chroma) VALUES (?, ?, ?) "
        "ON CONFLICT (nama_kunci) DO UPDATE SET tipe_kunci = excluded.tipe_kunci, templat_chroma = excluded.templat_chroma",
        [(c, CHORD_TYPE[c], "".join(map(str, pitch_class_template(c)))) for c in CHORDS],
    )
    con.commit()
    _ready.add(key)
    return con


def _to_json(obj):
    return json.dumps(obj, ensure_ascii=False, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))


def save_dataset_records(ds, X, path=DB_PATH):
    """Isi ulang sampel_audio dan fitur_audio. subset_data diisi notebook 02."""
    X = np.asarray(X)
    with closing(_db(path)) as con, con:
        kelas = dict(con.execute("SELECT nama_kunci, id_kelas FROM kelas_kunci"))
        con.execute("DELETE FROM sampel_audio")
        con.executemany(
            "INSERT INTO sampel_audio (id_kelas, nama_gitar, path_berkas, sumber_rekaman, durasi_detik, sample_rate) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [(kelas[str(lab)], str(gitar), str(name), str(src), round(float(dur), 4), int(sr))
             for lab, gitar, name, src, dur, sr
             in zip(ds.labels, ds.sessions, ds.names, ds.sources, ds.durations, ds.sample_rates)],
        )
        ids = dict(con.execute("SELECT path_berkas, id_sampel FROM sampel_audio"))
        con.executemany(
            "INSERT INTO fitur_audio (id_sampel, jenis_fitur, dimensi, vektor_fitur) VALUES (?, ?, ?, ?)",
            [(ids[str(name)], fs, hi - lo, _to_json(np.round(X[i, lo:hi].astype(float), 6).tolist()))
             for i, name in enumerate(ds.names) for fs, (lo, hi) in FEATURE_SETS.items()],
        )
    return len(ds)


def save_subsets(names, train_idx, test_idx, path=DB_PATH):
    """Tandai setiap sampel sebagai latih atau uji."""
    names = np.asarray(names)
    rows = [("latih", str(names[i])) for i in train_idx] + [("uji", str(names[i])) for i in test_idx]
    with closing(_db(path)) as con, con:
        updated = con.executemany("UPDATE sampel_audio SET subset_data = ? WHERE path_berkas = ?", rows).rowcount
    if updated != len(rows):
        raise ValueError(f"Hanya {updated} dari {len(rows)} klip ada di basis data, jalankan ulang notebook 01.")


def subset_counts(path=DB_PATH):
    """Jumlah sampel latih dan uji di basis data."""
    with closing(_db(path)) as con:
        found = dict(con.execute(
            "SELECT subset_data, COUNT(*) FROM sampel_audio WHERE subset_data IS NOT NULL GROUP BY subset_data"
        ))
    return {"latih": found.get("latih", 0), "uji": found.get("uji", 0)}


def _relative_path(path):
    try:
        return Path(path).resolve().relative_to(BASE_DIR).as_posix()
    except ValueError:
        return str(path)


def save_model_results(rows, saved_feature_set, model_path=MODEL_PATH, path=DB_PATH):
    """Simpan 6 kombinasi algoritma x fitur. id_model tetap saat dilatih ulang agar riwayat tetap terhubung."""
    with closing(_db(path)) as con, con:
        for r in rows:
            params = {k.replace("clf__", ""): v for k, v in r["best_params"].items()}
            (id_model,) = con.execute(
                "INSERT INTO model_klasifikasi (algoritma, jenis_fitur, hiperparameter, f1_cv, path_model) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT (algoritma, jenis_fitur) DO UPDATE SET "
                "hiperparameter = excluded.hiperparameter, f1_cv = excluded.f1_cv, path_model = excluded.path_model "
                "RETURNING id_model",
                (r["algoritma"], r["fitur"], _to_json(params), float(r["cv_f1_macro"]),
                 _relative_path(model_path) if r["fitur"] == saved_feature_set else None),
            ).fetchone()
            con.execute("DELETE FROM hasil_evaluasi WHERE id_model = ?", (id_model,))
            con.execute(
                "INSERT INTO hasil_evaluasi (id_model, akurasi, presisi_makro, recall_makro, f1_makro, "
                "metrik_per_kelas, confusion_matrix, waktu_latih, waktu_prediksi) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (id_model, r["accuracy"], r["precision_macro"], r["recall_macro"], r["f1_macro"],
                 _to_json(r["per_kelas"]), _to_json(r["confusion_matrix"]), r["waktu_latih_detik"],
                 r["waktu_prediksi_ms"]),
            )


def load_model_results(path=DB_PATH):
    """Hasil evaluasi setiap model, urut per skenario."""
    with closing(_db(path)) as con:
        found = con.execute(
            "SELECT m.algoritma, m.jenis_fitur, m.hiperparameter, m.f1_cv, m.path_model, e.akurasi, "
            "e.presisi_makro, e.recall_makro, e.f1_makro, e.metrik_per_kelas, e.confusion_matrix, "
            "e.waktu_latih, e.waktu_prediksi FROM model_klasifikasi m JOIN hasil_evaluasi e USING (id_model)"
        ).fetchall()
    rows = []
    for algo, fs, params, cv, model_path, acc, prec, rec, f1, per_kelas, cm, t_latih, t_pred in found:
        lo, hi = FEATURE_SETS[fs]
        rows.append({
            "skenario": FEATURE_SCENARIO[fs], "fitur": fs, "dimensi": hi - lo, "algoritma": algo,
            "cv_f1_macro": cv, "best_params": json.loads(params), "path_model": model_path,
            "accuracy": acc, "precision_macro": prec, "recall_macro": rec, "f1_macro": f1,
            "per_kelas": json.loads(per_kelas), "confusion_matrix": json.loads(cm),
            "waktu_latih_detik": t_latih, "waktu_prediksi_ms": t_pred,
        })
    return sorted(rows, key=lambda r: (r["skenario"], r["algoritma"]))


def _clean_name(name):
    cleaned = "".join(ch for ch in str(name) if ch.isprintable())
    return cleaned[:120] or "tanpa_nama"


def add_history(nama_berkas, algoritma, jenis_fitur, kunci, keyakinan, path=DB_PATH):
    """Catat satu prediksi pengguna dan kembalikan id_prediksi-nya."""
    with closing(_db(path)) as con, con:
        model = con.execute(
            "SELECT id_model FROM model_klasifikasi WHERE algoritma = ? AND jenis_fitur = ?",
            (str(algoritma), str(jenis_fitur)),
        ).fetchone()
        kelas = con.execute("SELECT id_kelas FROM kelas_kunci WHERE nama_kunci = ?", (str(kunci),)).fetchone()
        if model is None or kelas is None:
            raise LookupError("Model atau kunci belum terdaftar, jalankan notebook 02.")
        return con.execute(
            "INSERT INTO prediksi (id_model, id_kelas, nama_berkas, skor_keyakinan, waktu_prediksi) "
            "VALUES (?, ?, ?, ?, ?)",
            (model[0], kelas[0], _clean_name(nama_berkas), float(keyakinan),
             datetime.now().isoformat(sep=" ", timespec="seconds")),
        ).lastrowid


def list_history(limit=200, ids=None, path=DB_PATH):
    """Riwayat prediksi, terbaru di atas. Dengan ids, hanya prediksi bernomor itu."""
    if ids is not None and not ids:
        return []
    where = f"WHERE p.id_prediksi IN ({','.join('?' * len(ids))}) " if ids is not None else ""
    with closing(_db(path)) as con:
        found = con.execute(
            "SELECT p.waktu_prediksi, p.nama_berkas, m.algoritma, k.nama_kunci, p.skor_keyakinan "
            "FROM prediksi p JOIN model_klasifikasi m USING (id_model) JOIN kelas_kunci k USING (id_kelas) "
            + where + "ORDER BY p.id_prediksi DESC LIMIT ?",
            [*map(int, ids or []), int(limit)],
        ).fetchall()
    return [(w, n, ALGO_LABELS.get(a, a), k, s) for w, n, a, k, s in found]
