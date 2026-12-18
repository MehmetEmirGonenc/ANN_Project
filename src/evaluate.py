"""Metrics, decision-threshold selection and figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)



def tune_threshold(y_val, p_val) -> float:
    """Pick the threshold that maximises macro-F1 on the VALIDATION set.
    The test set is never used for this."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_val, p_val >= t, average="macro") for t in grid]
    return float(grid[int(np.argmax(scores))])


def compute_metrics(y, p, threshold) -> dict:
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    has_both = len(np.unique(y)) == 2
    is_scored = len(np.unique(p)) > 2  # baselines output only 0/1
    return {
        "threshold": threshold,
        "ROC_AUC": roc_auc_score(y, p) if has_both and is_scored else np.nan,
        "PR_AUC": average_precision_score(y, p) if has_both and is_scored else np.nan,
        "macro_F1": f1_score(y, yhat, average="macro", zero_division=0),
        "precision_rain": precision_score(y, yhat, zero_division=0),
        "recall_rain": recall_score(y, yhat, zero_division=0),
        "accuracy": accuracy_score(y, yhat),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "n": len(y), "rain_rate": float(np.mean(y)),
    }


def grouped_metrics(frame, y, p, threshold, by: str) -> pd.DataFrame:
    rows = []
    for key, idx in frame.groupby(by).indices.items():
        m = compute_metrics(y[idx], p[idx], threshold)
        m[by] = key
        rows.append(m)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def plot_loss_curves(histories: dict, path):
    fig, axes = plt.subplots(1, len(histories), figsize=(5 * len(histories), 4),
                             squeeze=False)
    for ax, (name, h) in zip(axes[0], histories.items()):
        ax.plot(h["loss"], label="train")
        ax.plot(h["val_loss"], label="validation")
        best = int(np.argmin(h["val_loss"]))
        ax.axvline(best, ls="--", c="grey", lw=1, label=f"best epoch {best + 1}")
        ax.set_title(f"{name} - weighted BCE loss")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_pr(y, probs: dict, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        a2.plot(rec, prec, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    a1.plot([0, 1], [0, 1], "k:", lw=1)
    a1.set(title="ROC - test set", xlabel="False positive rate",
           ylabel="True positive rate")
    a2.axhline(np.mean(y), c="k", ls=":", lw=1, label="no-skill")
    a2.set(title="Precision-Recall - test set", xlabel="Recall (rain)",
           ylabel="Precision (rain)")
    a1.legend(fontsize=8)
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(y, preds: dict, path):
    n = len(preds)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows),
                             squeeze=False)
    for ax, (name, yhat) in zip(axes.flat, preds.items()):
        ConfusionMatrixDisplay(confusion_matrix(y, yhat, labels=[0, 1]),
                               display_labels=["No rain", "Rain"]).plot(
            ax=ax, colorbar=False, values_format="d")
        ax.set_title(name)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_grouped_bar(df: pd.DataFrame, by: str, metric: str, path, order=None):
    pivot = df.pivot(index=by, columns="model", values=metric)
    if order is not None:
        pivot = pivot.reindex([o for o in order if o in pivot.index])
    ax = pivot.plot(kind="bar", figsize=(max(7, 0.9 * len(pivot)), 4.2))
    ax.set_ylabel(metric)
    ax.set_title(f"Test {metric} by {by}")
    ax.legend(fontsize=8)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
