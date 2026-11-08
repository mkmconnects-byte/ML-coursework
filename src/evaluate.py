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
from sklearn.inspection import permutation_importance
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


def plot_setting_comparison(results: pd.DataFrame, fname: str):
    """Grouped bar chart: default vs tuned for each model and metric."""
    metrics = ["precision", "recall", "f1", "roc_auc"]
    df = results[results["metric_set"] == "test"].melt(
        id_vars=["model", "setting"], value_vars=metrics, var_name="metric", value_name="score")
    g = sns.catplot(data=df, x="metric", y="score", hue="setting", col="model", kind="bar",
                    height=4, aspect=1.1, palette=["#9DB4C0", "#2F6690"])
    for ax in g.axes.flat:
        ax.set_ylim(0, 1)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.2f", fontsize=8)
    g.figure.suptitle("Test-set metrics: default vs tuned hyper-parameters", y=1.05)
    g.savefig(FIG_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(g.figure)


def _label(v) -> str:
    """Readable text for a grid value (None / NaN -> 'None')."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "None"
    return str(v)


def plot_tuning_curves(searches: dict, fname: str):
    """Train vs CV F1 for the most important hyper-parameter of each model
    (shows under-fitting / over-fitting as in the Week 02 lecture)."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
    # KNN: k (best other params held fixed)
    for ax, (name, key, fixed_keys) in zip(axes, [
            ("KNN", "param_clf__n_neighbors", ["param_clf__weights", "param_clf__p", "param_pca"]),
            ("LogisticRegression", "param_clf__C", ["param_clf__penalty"]),
            ("RandomForest", "param_clf__max_depth", ["param_clf__n_estimators",
                                                      "param_clf__min_samples_leaf",
                                                      "param_clf__max_features"])]):
        s = searches[name]
        cv = pd.DataFrame(s.cv_results_)
        best = cv.loc[s.best_index_]
        mask = np.ones(len(cv), dtype=bool)
        for k in fixed_keys:
            mask &= cv[k].map(_label) == _label(best[k])
        sub = cv[mask].copy()
        sub["x"] = sub[key].map(_label)
        # numeric order; None (= unlimited depth) goes last
        sub["order"] = sub[key].map(lambda v: 1e9 if _label(v) == "None" else float(v))
        sub = sub.sort_values("order")
        ax.plot(sub["x"], sub["mean_train_score"], marker="o", label="train F1")
        ax.plot(sub["x"], sub["mean_test_score"], marker="s", label="5-fold CV F1")
        ax.fill_between(sub["x"], sub["mean_test_score"] - sub["std_test_score"],
                        sub["mean_test_score"] + sub["std_test_score"], alpha=0.2)
        ax.set_title(f"{name}: {key.replace('param_clf__', '')}")
        ax.set_ylabel("F1")
        ax.legend()
        if name == "LogisticRegression":
            ax.set_xlabel("C (log scale positions)")
    fig.suptitle("Hyper-parameter tuning curves (other parameters fixed at best value)", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def lr_coefficients(lr_pipe) -> pd.DataFrame:
    names = lr_pipe.named_steps["prep"].get_feature_names_out()
    coef = lr_pipe.named_steps["clf"].coef_.ravel()
    return (pd.DataFrame({"feature": names, "coefficient": coef, "odds_ratio": np.exp(coef)})
              .sort_values("coefficient", key=np.abs, ascending=False))


def plot_feature_importance(rf_pipe, lr_pipe, X_test, y_test, fname: str):
    perm = permutation_importance(rf_pipe, X_test, y_test, scoring="roc_auc",
                                  n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    perm_df = (pd.DataFrame({"feature": X_test.columns, "importance": perm.importances_mean,
                             "std": perm.importances_std})
                 .sort_values("importance", ascending=False))
    coef_df = lr_coefficients(lr_pipe)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    top = perm_df.head(12)[::-1]
    axes[0].barh(top["feature"], top["importance"], xerr=top["std"], color="#2F6690")
    axes[0].set_title("Random Forest - permutation importance (drop in ROC-AUC)")
    topc = coef_df.head(12)[::-1]
    axes[1].barh(topc["feature"], topc["coefficient"],
                 color=["#DD8452" if v > 0 else "#4C72B0" for v in topc["coefficient"]])
    axes[1].axvline(0, color="k", lw=0.8)
    axes[1].set_title("Logistic Regression - standardised coefficients\n(orange = raises churn odds)")
    fig.suptitle("Model explainability", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return perm_df, coef_df


def fairness_audit(model, X_test, y_test, group_cols=("gender", "SeniorCitizen")) -> pd.DataFrame:
    """Group-wise error rates. Large gaps would indicate disparate impact."""
    pred = pd.Series(model.predict(X_test), index=X_test.index)
    rows = []
    labels = {"gender": {0: "Male", 1: "Female"}, "SeniorCitizen": {0: "Non-senior", 1: "Senior"}}
    for g in group_cols:
        for val in sorted(X_test[g].unique()):
            idx = X_test[g] == val
            yt, yp = y_test[idx], pred[idx]
            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            rows.append({
                "attribute": g, "group": labels[g][val], "n": int(idx.sum()),
                "actual_churn_rate": yt.mean(), "predicted_churn_rate": yp.mean(),
                "recall_TPR": tp / (tp + fn) if tp + fn else np.nan,
                "FPR": fp / (fp + tn) if fp + tn else np.nan,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "f1": f1_score(yt, yp, zero_division=0),
            })
    return pd.DataFrame(rows)
