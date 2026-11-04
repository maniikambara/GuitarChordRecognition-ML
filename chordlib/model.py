"""Pembagian data, model KNN dan SVM, pencarian hiperparameter, dan berkas model.

Memenuhi FR-04, FR-05, dan FR-13. Ruang pencarian mengikuti Tabel 11 laporan.

Catatan keamanan: berkas model disimpan dengan joblib (format pickle).
Muat hanya berkas model yang dihasilkan sendiri oleh notebook 02.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import librosa
import numpy as np
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import CHORDS, CV_FOLDS, MODEL_PATH, RANDOM_STATE, TEST_SIZE, config_dict

__all__ = [
    "encode_labels", "decode_labels", "split_indices", "cv_splitter", "KNN_GRID", "SVM_GRID",
    "make_pipeline", "grid_search", "build_bundle", "save_bundle", "load_bundle", "resolve_model_key",
]

# ---------------------------------------------------------------------------
# Pengodean label dan pembagian data
# ---------------------------------------------------------------------------

def encode_labels(labels, chords=CHORDS):
    index = {c: i for i, c in enumerate(chords)}
    return np.array([index[str(label)] for label in labels], dtype=int)


def decode_labels(codes, chords=CHORDS):
    return np.array([chords[int(c)] for c in codes])


def split_indices(y_encoded, groups=None, test_size=TEST_SIZE, seed=RANDOM_STATE):
    """Pembagian latih dan uji berstrata (80 : 20) dengan random_state tetap.

    Bila groups (sesi rekaman) diberikan, pembagian dilakukan per kelompok:
    seluruh klip dari satu sesi masuk ke data latih atau ke data uji, tidak
    keduanya (bagian 3.2.4 laporan). Satu lipatan dari StratifiedGroupKFold
    dengan 1 / test_size lipatan dipakai sebagai data uji.
    """
    idx = np.arange(len(y_encoded))
    if groups is None:
        return train_test_split(idx, test_size=test_size, random_state=seed, stratify=y_encoded)
    splitter = StratifiedGroupKFold(n_splits=int(round(1.0 / test_size)), shuffle=True, random_state=seed)
    train_idx, test_idx = next(splitter.split(idx, y_encoded, groups))
    return train_idx, test_idx


def cv_splitter(groups=None, n_splits=CV_FOLDS, seed=RANDOM_STATE):
    """Validasi silang berstrata; per kelompok bila sesi rekaman tersedia."""
    if groups is None:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


# ---------------------------------------------------------------------------
# Model dan pencarian hiperparameter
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


def grid_search(algo, X_train, y_train, groups=None, n_jobs=-1):
    """GridSearchCV dengan validasi silang berstrata lima lipatan dan skor F1 macro.

    Bila groups diberikan, setiap lipatan memisahkan sesi rekaman sehingga skor
    validasi mengukur kinerja pada gitar yang tidak ada di lipatan latih.

    Pencarian SVM memakai probability=False agar jauh lebih cepat. Estimasi
    probabilitas dilatih terpisah pada model akhir (lihat notebook 02), dan
    tidak mengubah label prediksi karena predict() memakai fungsi keputusan.
    """
    grid = KNN_GRID if algo == "knn" else SVM_GRID
    search = GridSearchCV(
        make_pipeline(algo),
        grid,
        scoring="f1_macro",
        cv=cv_splitter(groups),
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(X_train, y_train, groups=groups)
    return search


# ---------------------------------------------------------------------------
# Penyimpanan dan pemuatan model
# ---------------------------------------------------------------------------

_BUNDLE_KEYS = {"models", "model_terbaik", "feature_set", "config", "chords", "dataset_label", "versi"}


def build_bundle(models, best_key, feature_set, clip_duration, dataset_label, fingerprint, alasan=""):
    return {
        "models": models,
        "model_terbaik": best_key,
        "alasan": alasan,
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
