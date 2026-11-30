"""Fungsi evaluasi: metrik, confusion matrix, dan tabel kesalahan."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
LABEL_NAMES = ["Bukan HS", "HS"]


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Hitung metrik utama. Kelas 'positif' = ujaran kebencian (HS = 1)."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_hs": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_hs": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_hs": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }


def plot_confusion_matrix(y_true, y_pred, title: str, save_path: Path | str | None = None):
    """Gambar confusion matrix; simpan ke file jika save_path diberikan."""
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], LABEL_NAMES)
    ax.set_yticks([0, 1], LABEL_NAMES)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            warna = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color=warna)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def error_table(df: pd.DataFrame, y_pred, y_prob=None, target: str = "HS") -> pd.DataFrame:
    """Daftar tweet yang salah diprediksi, untuk analisis kesalahan.

    Kolom 'jenis': False Positive (model bilang HS padahal bukan) atau
    False Negative (model melewatkan HS)."""
    out = df[["text_clean", target]].copy().rename(columns={target: "label_asli"})
    out["prediksi"] = np.asarray(y_pred)
    if y_prob is not None:
        out["prob_hs"] = np.round(np.asarray(y_prob), 3)
    out = out[out["label_asli"] != out["prediksi"]].copy()
    out["jenis"] = np.where(out["prediksi"] == 1, "False Positive", "False Negative")
    return out.reset_index(drop=True)


def save_metrics(name: str, metrics: dict, results_dir: Path | str = RESULTS_DIR) -> Path:
    """Simpan metrik ke results/<name>_metrics.json."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{name}_metrics.json"
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
