"""
evaluate.py
Evaluation helpers: metrics, confusion matrices, ROC / PR curves,
feature importance and the fairness audit used for Task 3.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from config import FIG_DIR, RANDOM_STATE

sns.set_theme(style="whitegrid", palette="Set2")


def compute_metrics(model, X, y) -> dict:
    """All evaluation metrics from the Week 01 module content list."""
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def plot_confusion_matrices(models: dict, X, y, fname: str, title: str):
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.2))
    for ax, (name, m) in zip(np.atleast_1d(axes), models.items()):
        cm = confusion_matrix(y, m.predict(X))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Stay (0)", "Churn (1)"], yticklabels=["Stay (0)", "Churn (1)"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name)
    fig.suptitle(title, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr(models: dict, X, y, fname: str, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, m in models.items():
        prob = m.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, prob)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, prob):.3f})")
        prec, rec, _ = precision_recall_curve(y, prob)
        axes[1].plot(rec, prec, label=f"{name} (AP={average_precision_score(y, prob):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="random")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate (recall)")
    axes[0].set_title("ROC curve")
    axes[0].legend(loc="lower right")
    axes[1].axhline(y.mean(), ls="--", color="k", lw=1, label=f"baseline ({y.mean():.2f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall curve")
    axes[1].legend(loc="upper right")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
