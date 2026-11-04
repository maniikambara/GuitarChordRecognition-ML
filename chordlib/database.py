"""Basis data SQLite sesuai rancangan ERD (bagian 3.4.3, Gambar 7, dan Tabel 8 laporan).

Enam entitas dengan relasi satu ke banyak:

    KELAS_KUNCI        1 : N  SAMPEL_AUDIO
    KELAS_KUNCI        1 : N  PREDIKSI
    SAMPEL_AUDIO       1 : N  FITUR_AUDIO
    MODEL_KLASIFIKASI  1 : N  PREDIKSI
    MODEL_KLASIFIKASI  1 : N  HASIL_EVALUASI

Notebook 01 mengisi KELAS_KUNCI, SAMPEL_AUDIO, dan FITUR_AUDIO. Notebook 02
mengisi subset_data, MODEL_KLASIFIKASI, dan HASIL_EVALUASI. Aplikasi mengisi
PREDIKSI. Seluruh kueri memakai parameter, bukan penyusunan teks SQL.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import (
    ALGO_LABELS, BASE_DIR, CHORD_NOTES, CHORD_TYPE, CHORDS, DB_PATH, FEATURE_SCENARIO, FEATURE_SETS, MODEL_PATH,
)

__all__ = [
    "init_db", "save_dataset_records", "save_subsets", "subset_counts", "save_model_results",
    "load_model_results", "add_history", "list_history", "clear_history",
]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kelas_kunci (
    id_kelas      INTEGER PRIMARY KEY,
    nama_kunci    TEXT NOT NULL UNIQUE,
    tipe_kunci    TEXT NOT NULL CHECK (tipe_kunci IN ('mayor', 'minor')),
    nada_penyusun TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sampel_audio (
    id_sampel      INTEGER PRIMARY KEY,
    id_kelas       INTEGER NOT NULL REFERENCES kelas_kunci (id_kelas),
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
    hyperparameter TEXT NOT NULL,
    skor_cv        REAL NOT NULL,
    path_model     TEXT,
    UNIQUE (algoritma, jenis_fitur)
);
CREATE TABLE IF NOT EXISTS hasil_evaluasi (
    id_evaluasi      INTEGER PRIMARY KEY,
    id_model         INTEGER NOT NULL REFERENCES model_klasifikasi (id_model) ON DELETE CASCADE,
    akurasi          REAL NOT NULL,
    presisi_makro    REAL NOT NULL,
    recall_makro     REAL NOT NULL,
    f1_makro         REAL NOT NULL,
    confusion_matrix TEXT NOT NULL,
    waktu_latih      REAL NOT NULL,
    waktu_prediksi   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS prediksi (
    id_prediksi          INTEGER PRIMARY KEY AUTOINCREMENT,
    id_model             INTEGER NOT NULL REFERENCES model_klasifikasi (id_model),
    id_kelas             INTEGER NOT NULL REFERENCES kelas_kunci (id_kelas),
    nama_berkas_unggahan TEXT NOT NULL,
    skor_keyakinan       REAL NOT NULL,
    waktu_prediksi       TEXT NOT NULL
);
"""
# Satuan: hasil_evaluasi.waktu_latih dalam detik, hasil_evaluasi.waktu_prediksi dalam milidetik per klip,
# prediksi.waktu_prediksi berupa cap waktu ISO 8601. vektor_fitur, hyperparameter, dan confusion_matrix
# disimpan sebagai teks JSON.


def _connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def _to_json(obj):
    return json.dumps(obj, ensure_ascii=False, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))


def init_db(path=DB_PATH):
    """Membuat keenam tabel bila belum ada dan mengisi KELAS_KUNCI dari Tabel 2 laporan."""
    with closing(_connect(path)) as con, con:
        con.executescript(_SCHEMA)
        con.executemany(
            "INSERT INTO kelas_kunci (nama_kunci, tipe_kunci, nada_penyusun) VALUES (?, ?, ?) "
            "ON CONFLICT (nama_kunci) DO UPDATE SET tipe_kunci = excluded.tipe_kunci, "
            "nada_penyusun = excluded.nada_penyusun",
            [(c, CHORD_TYPE[c], ", ".join(CHORD_NOTES[c])) for c in CHORDS],
        )


# ---------------------------------------------------------------------------
# SAMPEL_AUDIO dan FITUR_AUDIO (notebook 01 dan 02)
# ---------------------------------------------------------------------------

def save_dataset_records(ds, X, path=DB_PATH):
    """Menyimpan metadata setiap klip dataset dan vektor fiturnya (chroma, MFCC, gabungan).

    Isi lama SAMPEL_AUDIO dan FITUR_AUDIO diganti seluruhnya. subset_data
    dikosongkan sampai pembagian data dilakukan pada notebook 02.
    """
    X = np.asarray(X)
    init_db(path)
    with closing(_connect(path)) as con, con:
        kelas = dict(con.execute("SELECT nama_kunci, id_kelas FROM kelas_kunci"))
        con.execute("DELETE FROM sampel_audio")
        for i in range(len(ds)):
            cur = con.execute(
                "INSERT INTO sampel_audio (id_kelas, path_berkas, sumber_rekaman, durasi_detik, sample_rate) "
                "VALUES (?, ?, ?, ?, ?)",
                (kelas[str(ds.labels[i])], str(ds.names[i]), str(ds.sources[i]),
                 round(float(ds.durations[i]), 4), int(ds.sample_rates[i])),
            )
            con.executemany(
                "INSERT INTO fitur_audio (id_sampel, jenis_fitur, dimensi, vektor_fitur) VALUES (?, ?, ?, ?)",
                [(cur.lastrowid, fs, hi - lo, _to_json([round(float(v), 6) for v in X[i, lo:hi]]))
                 for fs, (lo, hi) in FEATURE_SETS.items()],
            )
    return len(ds)


def save_subsets(names, train_idx, test_idx, path=DB_PATH):
    """Mencatat hasil pembagian data (latih atau uji) pada SAMPEL_AUDIO."""
    names = np.asarray(names)
    rows = [("latih", str(names[i])) for i in train_idx] + [("uji", str(names[i])) for i in test_idx]
    init_db(path)
    with closing(_connect(path)) as con, con:
        updated = con.executemany("UPDATE sampel_audio SET subset_data = ? WHERE path_berkas = ?", rows).rowcount
        if updated != len(rows):
            raise ValueError(
                f"Hanya {updated} dari {len(rows)} klip ditemukan pada basis data. "
                "Jalankan ulang notebook 01_data_dan_fitur.ipynb."
            )


def subset_counts(path=DB_PATH):
    """Jumlah klip latih dan uji yang tercatat pada SAMPEL_AUDIO."""
    init_db(path)
    with closing(_connect(path)) as con:
        found = dict(con.execute(
            "SELECT subset_data, COUNT(*) FROM sampel_audio WHERE subset_data IS NOT NULL GROUP BY subset_data"
        ))
    return {"latih": int(found.get("latih", 0)), "uji": int(found.get("uji", 0))}


# ---------------------------------------------------------------------------
# MODEL_KLASIFIKASI dan HASIL_EVALUASI (notebook 02)
# ---------------------------------------------------------------------------

def _relative_path(path):
    try:
        return Path(path).resolve().relative_to(BASE_DIR).as_posix()
    except ValueError:
        return str(path)


def save_model_results(rows, saved_feature_set, model_path=MODEL_PATH, path=DB_PATH):
    """Menyimpan setiap kombinasi algoritma dan fitur beserta hasil evaluasinya pada data uji.

    rows adalah daftar hasil skenario 1 sampai 3 dari notebook 02. path_model
    hanya diisi untuk model pada kombinasi fitur terbaik, yaitu yang disimpan
    ke berkas model. id_model dipertahankan saat model dilatih ulang agar
    riwayat prediksi tetap merujuk ke model yang sama.
    """
    init_db(path)
    with closing(_connect(path)) as con, con:
        for r in rows:
            params = {k.replace("clf__", ""): v for k, v in r["best_params"].items()}
            con.execute(
                "INSERT INTO model_klasifikasi (algoritma, jenis_fitur, hyperparameter, skor_cv, path_model) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT (algoritma, jenis_fitur) DO UPDATE SET "
                "hyperparameter = excluded.hyperparameter, skor_cv = excluded.skor_cv, path_model = excluded.path_model",
                (r["algoritma"], r["fitur"], _to_json(params), float(r["cv_f1_macro"]),
                 _relative_path(model_path) if r["fitur"] == saved_feature_set else None),
            )
            (id_model,) = con.execute(
                "SELECT id_model FROM model_klasifikasi WHERE algoritma = ? AND jenis_fitur = ?",
                (r["algoritma"], r["fitur"]),
            ).fetchone()
            con.execute("DELETE FROM hasil_evaluasi WHERE id_model = ?", (id_model,))
            con.execute(
                "INSERT INTO hasil_evaluasi (id_model, akurasi, presisi_makro, recall_makro, f1_makro, "
                "confusion_matrix, waktu_latih, waktu_prediksi) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (id_model, float(r["accuracy"]), float(r["precision_macro"]), float(r["recall_macro"]),
                 float(r["f1_macro"]), _to_json(r["confusion_matrix"]), float(r["waktu_latih_detik"]),
                 float(r["waktu_prediksi_ms"])),
            )


def load_model_results(path=DB_PATH):
    """Hasil evaluasi terbaru setiap model, terurut menurut skenario lalu algoritma."""
    init_db(path)
    with closing(_connect(path)) as con:
        found = con.execute(
            "SELECT m.algoritma, m.jenis_fitur, m.hyperparameter, m.skor_cv, m.path_model, e.akurasi, "
            "e.presisi_makro, e.recall_makro, e.f1_makro, e.confusion_matrix, e.waktu_latih, e.waktu_prediksi "
            "FROM model_klasifikasi m JOIN hasil_evaluasi e USING (id_model) ORDER BY e.id_evaluasi"
        ).fetchall()
    latest = {}
    for algo, fs, params, cv, model_path, acc, prec, rec, f1, cm, t_latih, t_pred in found:
        lo, hi = FEATURE_SETS[fs]
        latest[(fs, algo)] = {
            "skenario": FEATURE_SCENARIO[fs], "fitur": fs, "dimensi": hi - lo, "algoritma": algo,
            "cv_f1_macro": cv, "best_params": json.loads(params), "path_model": model_path,
            "accuracy": acc, "precision_macro": prec, "recall_macro": rec, "f1_macro": f1,
            "confusion_matrix": json.loads(cm), "waktu_latih_detik": t_latih, "waktu_prediksi_ms": t_pred,
        }
    return sorted(latest.values(), key=lambda r: (r["skenario"], r["algoritma"]))


# ---------------------------------------------------------------------------
# PREDIKSI (aplikasi)
# ---------------------------------------------------------------------------

def _clean_name(name):
    cleaned = "".join(ch for ch in str(name) if ch.isprintable())
    return cleaned[:120] or "tanpa_nama"


def add_history(nama_berkas, algoritma, jenis_fitur, kunci, keyakinan, path=DB_PATH):
    """Mencatat satu prediksi. Memunculkan LookupError bila model atau kunci belum terdaftar."""
    init_db(path)
    with closing(_connect(path)) as con, con:
        model = con.execute(
            "SELECT id_model FROM model_klasifikasi WHERE algoritma = ? AND jenis_fitur = ?",
            (str(algoritma), str(jenis_fitur)),
        ).fetchone()
        kelas = con.execute("SELECT id_kelas FROM kelas_kunci WHERE nama_kunci = ?", (str(kunci),)).fetchone()
        if model is None or kelas is None:
            raise LookupError("Model atau kunci belum terdaftar pada basis data. Jalankan notebook 02.")
        con.execute(
            "INSERT INTO prediksi (id_model, id_kelas, nama_berkas_unggahan, skor_keyakinan, waktu_prediksi) "
            "VALUES (?, ?, ?, ?, ?)",
            (model[0], kelas[0], _clean_name(nama_berkas), float(keyakinan),
             datetime.now().isoformat(timespec="seconds")),
        )


def list_history(limit=200, path=DB_PATH):
    """Riwayat prediksi dari yang terbaru: (waktu, nama berkas, model, kunci, skor keyakinan)."""
    init_db(path)
    with closing(_connect(path)) as con:
        found = con.execute(
            "SELECT p.waktu_prediksi, p.nama_berkas_unggahan, m.algoritma, k.nama_kunci, p.skor_keyakinan "
            "FROM prediksi p JOIN model_klasifikasi m USING (id_model) JOIN kelas_kunci k USING (id_kelas) "
            "ORDER BY p.id_prediksi DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [(waktu, nama, ALGO_LABELS.get(algo, algo), kunci, skor) for waktu, nama, algo, kunci, skor in found]


def clear_history(path=DB_PATH):
    init_db(path)
    with closing(_connect(path)) as con, con:
        con.execute("DELETE FROM prediksi")
