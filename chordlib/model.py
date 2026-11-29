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


def encode_labels(labels, chords=CHORDS):
    """Nama kunci ke indeks (C = 0, Am = 1, G = 2, Em = 3, Dm = 4)."""
    index = {c: i for i, c in enumerate(chords)}
    return np.array([index[str(label)] for label in labels], dtype=int)


def decode_labels(codes, chords=CHORDS):
    """Indeks ke nama kunci."""
    return np.array([chords[int(c)] for c in codes])


def split_indices(y_encoded, groups=None, test_size=TEST_SIZE, seed=RANDOM_STATE):
    """Split latih/uji berstrata. Dengan groups, satu sesi rekaman tidak terbagi dua."""
    idx = np.arange(len(y_encoded))
    if groups is None:
        return train_test_split(idx, test_size=test_size, random_state=seed, stratify=y_encoded)
    splitter = StratifiedGroupKFold(n_splits=round(1 / test_size), shuffle=True, random_state=seed)
    return next(splitter.split(idx, y_encoded, groups))


def cv_splitter(groups=None, n_splits=CV_FOLDS, seed=RANDOM_STATE):
    """StratifiedGroupKFold bila groups ada, StratifiedKFold bila tidak."""
    cls = StratifiedKFold if groups is None else StratifiedGroupKFold
    return cls(n_splits=n_splits, shuffle=True, random_state=seed)


# Tabel 11 laporan, 36 kombinasi per algoritma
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
    """Pipeline StandardScaler lalu KNN atau SVM."""
    if algo == "knn":
        clf = KNeighborsClassifier()
    elif algo == "svm":
        clf = SVC(probability=probability, random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Algoritma tidak dikenal: {algo}")
    # scaler di dalam pipeline supaya hanya dipelajari dari lipatan latih
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    return pipe.set_params(**params) if params else pipe


def grid_search(algo, X_train, y_train, groups=None, n_jobs=-1):
    # SVM dicari tanpa probability (lebih cepat); probabilitas dilatih di model akhir
    """GridSearchCV dengan skor F1 macro dan lipatan per gitar."""
    search = GridSearchCV(
        make_pipeline(algo),
        KNN_GRID if algo == "knn" else SVM_GRID,
        scoring="f1_macro",
        cv=cv_splitter(groups),
        n_jobs=n_jobs,
    )
    return search.fit(X_train, y_train, groups=groups)


_BUNDLE_KEYS = {"models", "model_terbaik", "feature_set", "config", "chords", "dataset_label", "versi"}


def build_bundle(models, best_key, feature_set, clip_duration, dataset_label, fingerprint, alasan=""):
    """Kumpulkan model, konfigurasi, dan metadata menjadi satu berkas model."""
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
    """Simpan berkas model dengan joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path=MODEL_PATH):
    # joblib = pickle, hanya muat model hasil notebook 02 sendiri
    """Muat berkas model dan beri peringatan bila versi scikit-learn berbeda."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} belum ada, jalankan notebook 01 dan 02.")
    bundle = joblib.load(path)
    missing = _BUNDLE_KEYS - set(bundle)
    if missing:
        raise ValueError(f"Berkas model tidak lengkap: {sorted(missing)}")
    saved = bundle["versi"].get("sklearn", "")
    bundle["peringatan"] = []
    if saved.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        bundle["peringatan"].append(
            f"Model dilatih dengan scikit-learn {saved}, lingkungan ini {sklearn.__version__}. "
            "Latih ulang lewat notebook 02 bila hasil janggal."
        )
    return bundle


def resolve_model_key(bundle, model_key):
    """Terjemahkan pilihan 'terbaik' ke knn atau svm."""
    return bundle["model_terbaik"] if model_key == "terbaik" else model_key
