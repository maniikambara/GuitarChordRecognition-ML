"""Fungsi visualisasi (hanya memakai objek Axes matplotlib)."""

from __future__ import annotations

import numpy as np

from .config import CHORDS, HOP_LENGTH, PITCH_CLASSES, SAMPLE_RATE

__all__ = ["plot_waveform", "plot_chromagram", "plot_confusion_matrix"]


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
