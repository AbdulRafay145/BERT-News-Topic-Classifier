"""
metrics.py
==========
Evaluation utilities: accuracy, precision, recall, F1-score,
confusion matrix, and classification report.
"""

import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend for servers
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Tuple, Dict, Optional

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

logger = logging.getLogger(__name__)

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


# ── Core metric calculation ───────────────────────────────────────────────────

def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
) -> Dict[str, float]:
    """
    Calculate accuracy, macro-averaged precision, recall, and F1-score.

    Returns a flat dict suitable for logging / JSON serialisation.
    """
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    metrics = {
        "accuracy":  round(float(acc),       4),
        "precision": round(float(precision), 4),
        "recall":    round(float(recall),    4),
        "f1":        round(float(f1),        4),
    }
    logger.info(
        "Metrics — Acc: %.4f | Prec: %.4f | Rec: %.4f | F1: %.4f",
        acc, precision, recall, f1,
    )
    return metrics


def compute_per_class_metrics(
    y_true: List[int],
    y_pred: List[int],
) -> Dict[str, Dict]:
    """
    Per-class precision, recall, F1, and support.

    Returns a dict keyed by class name.
    """
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(len(LABEL_NAMES))),
        zero_division=0,
    )
    result = {}
    for i, name in enumerate(LABEL_NAMES):
        result[name] = {
            "precision": round(float(precision[i]), 4),
            "recall":    round(float(recall[i]),    4),
            "f1":        round(float(f1[i]),        4),
            "support":   int(support[i]),
        }
    return result


def get_classification_report(
    y_true: List[int],
    y_pred: List[int],
) -> str:
    """
    Full scikit-learn classification report string.
    """
    return classification_report(
        y_true, y_pred,
        target_names=LABEL_NAMES,
        zero_division=0,
    )


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    save_path: Optional[str] = None,
) -> str:
    """
    Plot and optionally save a confusion matrix heatmap.

    Returns the save path.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABEL_NAMES))))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label",      fontsize=12)
    ax.set_title("Normalised Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path is None:
        save_path = "outputs/confusion_matrix.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrix saved to %s", save_path)
    return save_path


def plot_training_history(
    train_losses: List[float],
    val_losses:   List[float],
    train_accs:   List[float],
    val_accs:     List[float],
    save_path: Optional[str] = None,
) -> str:
    """
    Plot loss and accuracy curves over epochs.

    Returns the save path.
    """
    epochs = list(range(1, len(train_losses) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # ── Loss ──────────────────────────────────────────────────────────────────
    ax1.plot(epochs, train_losses, "o-", label="Train Loss",      color="#4f46e5")
    ax1.plot(epochs, val_losses,   "s--", label="Validation Loss", color="#ec4899")
    ax1.set_xlabel("Epoch");  ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss", fontweight="bold")
    ax1.legend();  ax1.grid(True, alpha=0.3)

    # ── Accuracy ───────────────────────────────────────────────────────────────
    ax2.plot(epochs, train_accs, "o-", label="Train Accuracy",      color="#10b981")
    ax2.plot(epochs, val_accs,   "s--", label="Validation Accuracy", color="#f59e0b")
    ax2.set_xlabel("Epoch");  ax2.set_ylabel("Accuracy")
    ax2.set_title("Training & Validation Accuracy", fontweight="bold")
    ax2.legend();  ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])

    plt.suptitle("BERT Fine-tuning — AG News", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path is None:
        save_path = "outputs/training_history.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Training history plot saved to %s", save_path)
    return save_path


def plot_per_class_f1(
    y_true: List[int],
    y_pred: List[int],
    save_path: Optional[str] = None,
) -> str:
    """Bar chart of per-class F1 scores."""
    _, _, f1s, _ = precision_recall_fscore_support(
        y_true, y_pred,
        average=None,
        labels=list(range(len(LABEL_NAMES))),
        zero_division=0,
    )

    colors = ["#4f46e5", "#10b981", "#f59e0b", "#ec4899"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(LABEL_NAMES, f1s, color=colors, edgecolor="white", linewidth=0.8)

    for bar, score in zip(bars, f1s):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f"{score:.3f}",
            ha="center", va="bottom", fontweight="bold",
        )

    ax.set_ylim([0, 1.1])
    ax.set_xlabel("Category", fontsize=12)
    ax.set_ylabel("F1 Score",  fontsize=12)
    ax.set_title("Per-Class F1 Scores — AG News BERT", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path is None:
        save_path = "outputs/per_class_f1.png"

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Per-class F1 bar chart saved to %s", save_path)
    return save_path
