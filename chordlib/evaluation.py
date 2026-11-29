import time
from itertools import combinations

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import CHORDS, RANDOM_STATE, TIE_TOLERANCE
from .features import pitch_class_template, shared_notes_matrix

__all__ = [
    "evaluate_model", "confusion_pairs", "pairs_correlation", "select_best", "template_baseline",
    "mcnemar_test", "add_gaussian_noise", "five_by_two_cv_ttest",
]


def evaluate_model(model, X_test, y_test, chords=CHORDS):
    """Akurasi, precision, recall, F1 per kelas dan macro, confusion matrix, waktu prediksi."""
    labels = list(range(len(chords)))
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    elapsed = time.perf_counter() - t0
    p, r, f, s = precision_recall_fscore_support(y_test, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(p.mean()),
        "recall_macro": float(r.mean()),
        "f1_macro": float(f.mean()),
        "per_kelas": {
            c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(chords)
        },
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        "waktu_prediksi_ms": 1000.0 * elapsed / max(len(y_test), 1),
    }


def confusion_pairs(cm, chords=CHORDS):
    """Pasangan kunci diurutkan dari jumlah pertukaran n_ij + n_ji terbanyak."""
    cm = np.asarray(cm)
    shared = shared_notes_matrix(chords)
    rows = [
        {
            "pasangan": f"{chords[i]} dan {chords[j]}",
            "pertukaran": int(cm[i, j] + cm[j, i]),
            "nada_bersama": int(shared[i, j]),
            "kemiripan_kosinus": round(shared[i, j] / 3.0, 2),
        }
        for i, j in combinations(range(len(chords)), 2)
    ]
    return sorted(rows, key=lambda r: (-r["pertukaran"], -r["nada_bersama"], r["pasangan"]))


def pairs_correlation(pairs):
    """Korelasi Spearman jumlah pertukaran vs nada bersama; None bila tidak terdefinisi."""
    x = [p["nada_bersama"] for p in pairs]
    y = [p["pertukaran"] for p in pairs]
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rho, pval = stats.spearmanr(x, y)
    return {"rho": float(rho), "p": float(pval)}


def select_best(candidates, tol=TIE_TOLERANCE):
    """F1 macro CV tertinggi; bila selisih <= tol, simpangan baku CV terkecil. Data uji tidak dipakai."""
    top = max(c["cv_f1_macro"] for c in candidates)
    pool = [c for c in candidates if top - c["cv_f1_macro"] <= tol]
    if len(pool) == 1:
        return pool[0], "F1 macro validasi silang tertinggi."
    # pemutus seri harus deterministik: SB CV lebih kecil, lalu F1 CV, lalu urutan skenario
    best = min(pool, key=lambda c: (c["cv_f1_std"], -c["cv_f1_macro"], c["skenario"], c["algoritma"]))
    return best, f"F1 macro validasi silang selisih <= {tol}, dipilih yang paling stabil antarlipatan."


def template_baseline(X, chords=CHORDS):
    """Skenario dasar: kunci dengan templat (Tabel 2) paling mirip rerata chroma, kemiripan kosinus."""
    chroma = np.asarray(X, dtype=float)[:, :12]
    T = np.array([pitch_class_template(c) for c in chords], dtype=float)
    norms = np.maximum(np.linalg.norm(chroma, axis=1, keepdims=True), 1e-12)
    return ((chroma / norms) @ (T / np.linalg.norm(T, axis=1, keepdims=True)).T).argmax(axis=1)


def mcnemar_test(y_true, pred_a, pred_b):
    """Uji McNemar dengan koreksi kontinuitas dan uji binomial eksak (persamaan 36)."""
    ok_a, ok_b = np.asarray(pred_a) == y_true, np.asarray(pred_b) == y_true
    n01, n10 = int(np.sum(~ok_a & ok_b)), int(np.sum(ok_a & ~ok_b))
    n = n01 + n10
    chi2 = 0.0 if n == 0 else max(abs(n01 - n10) - 1, 0) ** 2 / n
    return {
        "a_benar_b_benar": int(np.sum(ok_a & ok_b)), "a_benar_b_salah": n10,
        "a_salah_b_benar": n01, "a_salah_b_salah": int(np.sum(~ok_a & ~ok_b)),
        "chi2": float(chi2),
        "p": 1.0 if n == 0 else float(stats.chi2.sf(chi2, df=1)),
        "p_eksak": 1.0 if n == 0 else float(stats.binomtest(min(n01, n10), n, 0.5).pvalue),
    }


def add_gaussian_noise(y, snr_db, rng):
    """Tambahkan derau Gaussian dengan SNR tertentu (dB)."""
    power = float(np.mean(np.square(y, dtype=np.float64)))
    if power <= 0.0:
        return y
    noise = rng.normal(0.0, np.sqrt(power / 10.0 ** (snr_db / 10.0)), size=y.shape)
    return (y + noise).astype(np.float32)


def five_by_two_cv_ttest(model_a, model_b, X, y, groups=None, n_repeats=5, seed=RANDOM_STATE):
    """Uji t berpasangan 5x2 cv (Dietterich) pada akurasi."""
    diffs = np.zeros((n_repeats, 2))
    for i in range(n_repeats):
        if groups is None:
            folds = StratifiedKFold(2, shuffle=True, random_state=seed + i).split(X, y)
        else:
            folds = StratifiedGroupKFold(2, shuffle=True, random_state=seed + i).split(X, y, groups)
        for j, (a, b) in enumerate(folds):
            acc = [accuracy_score(y[b], clone(m).fit(X[a], y[a]).predict(X[b])) for m in (model_a, model_b)]
            diffs[i, j] = acc[0] - acc[1]
    denom = float(np.sqrt(((diffs - diffs.mean(axis=1, keepdims=True)) ** 2).sum(axis=1).mean()))
    if denom < 1e-12:
        t_stat = 0.0 if abs(diffs[0, 0]) < 1e-12 else float(np.sign(diffs[0, 0]) * np.inf)
        p_value = 1.0 if t_stat == 0.0 else 0.0
    else:
        t_stat = float(diffs[0, 0] / denom)
        p_value = float(2.0 * stats.t.sf(abs(t_stat), df=n_repeats))
    return {"t": t_stat, "p": p_value, "selisih_rerata": float(diffs.mean()), "derajat_bebas": n_repeats}
