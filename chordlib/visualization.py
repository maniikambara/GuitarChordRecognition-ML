import numpy as np

from .config import CHORDS, HOP_LENGTH, PITCH_CLASSES, SAMPLE_RATE

__all__ = ["plot_waveform", "plot_chromagram", "plot_confusion_matrix"]


def plot_waveform(ax, y, sr=SAMPLE_RATE, title="Waveform"):
    """Grafik waveform."""
    ax.plot(np.arange(len(y)) / sr, y, linewidth=0.6)
    ax.set(xlabel="Waktu (detik)", ylabel="Amplitudo", title=title)


def plot_chromagram(ax, chroma, sr=SAMPLE_RATE, title="Chromagram"):
    """Grafik kromagram."""
    duration = chroma.shape[1] * HOP_LENGTH / sr
    ax.imshow(chroma, origin="lower", aspect="auto", extent=[0, duration, -0.5, 11.5], cmap="magma", vmin=0, vmax=1)
    ax.set_yticks(range(12))
    ax.set_yticklabels(PITCH_CLASSES, fontsize=7)
    ax.set(xlabel="Waktu (detik)", title=title)


def plot_confusion_matrix(ax, cm, chords=CHORDS, title="Confusion matrix"):
    """Confusion matrix dengan angka di setiap sel."""
    cm = np.asarray(cm)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(chords)), chords)
    ax.set_yticks(range(len(chords)), chords)
    ax.set(xlabel="Kelas prediksi", ylabel="Kelas aktual", title=title)
    threshold = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="white" if cm[i, j] > threshold else "black")
