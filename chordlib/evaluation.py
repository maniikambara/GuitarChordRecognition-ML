"""Evaluasi model, pemilihan model terbaik, uji ketahanan, dan uji statistik.

Memenuhi FR-06 sampai FR-08 dan rancangan bagian 3.5.2 laporan.
"""

from __future__ import annotations

import time
from itertools import combinations

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import CHORDS, RANDOM_STATE, TIE_TOLERANCE
from .features import shared_notes_matrix

__all__ = [
    "evaluate_model", "confusion_pairs", "pairs_correlation", "select_best",
    "add_gaussian_noise", "five_by_two_cv_ttest",
]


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


def add_gaussian_noise(y, snr_db, rng):
    """Menambah derau Gaussian pada rasio sinyal terhadap derau (SNR) tertentu."""
    power = float(np.mean(np.square(y, dtype=np.float64)))
    if power <= 0.0:
        return y
    noise_power = power / (10.0 ** (snr_db / 10.0))
    return (y + rng.normal(0.0, np.sqrt(noise_power), size=y.shape)).astype(np.float32)


def five_by_two_cv_ttest(make_a, make_b, X, y, groups=None, n_repeats=5, seed=RANDOM_STATE):
    """Uji t berpasangan 5x2 cv (Dietterich) untuk membandingkan dua pengklasifikasi pada akurasi.

    make_a dan make_b adalah fungsi tanpa argumen yang mengembalikan estimator baru.
    Bila groups diberikan, kedua lipatan memisahkan sesi rekaman.
    """
    diffs = np.zeros((n_repeats, 2))
    for i in range(n_repeats):
        if groups is None:
            folds = StratifiedKFold(2, shuffle=True, random_state=seed + i).split(X, y)
        else:
            folds = StratifiedGroupKFold(2, shuffle=True, random_state=seed + i).split(X, y, groups)
        for j, (a, b) in enumerate(folds):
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
