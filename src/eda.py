"""
eda.py
Task 1 - Exploratory Data Analysis and visualisation.
Every figure is saved to outputs/figures and the key numbers are written
to outputs/results/eda_summary.json so they can be quoted in the report.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config import FIG_DIR, RESULTS_DIR, TARGET
from data_prep import (clean, data_quality_report, encode_binary, engineer_features,
                       iqr_outlier_counts, load_raw)

sns.set_theme(style="whitegrid", palette="Set2")
CHURN_COLORS = {"No": "#4C72B0", "Yes": "#DD8452"}


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_class_balance(df):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[TARGET].value_counts()
    ax.bar(counts.index, counts.values, color=[CHURN_COLORS[k] for k in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 60, f"{v} ({v / counts.sum():.1%})", ha="center")
    ax.set_title("Class distribution of Churn")
    ax.set_ylabel("Number of customers")
    _save(fig, "01_class_balance.png")


def plot_numeric_distributions(df):
    cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for i, c in enumerate(cols):
        sns.histplot(data=df, x=c, hue=TARGET, kde=True, ax=axes[0, i],
                     palette=CHURN_COLORS, element="step", stat="density", common_norm=False)
        axes[0, i].set_title(f"{c} distribution by churn")
        sns.boxplot(data=df, x=TARGET, y=c, ax=axes[1, i], palette=CHURN_COLORS,
                    hue=TARGET, legend=False)
        axes[1, i].set_title(f"{c} boxplot by churn")
    fig.suptitle("Numeric features vs churn", y=1.02)
    _save(fig, "02_numeric_distributions.png")


def plot_categorical_churn_rates(df):
    cols = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling",
            "TechSupport", "OnlineSecurity", "SeniorCitizen", "Partner",
            "Dependents", "gender"]
    fig, axes = plt.subplots(2, 5, figsize=(22, 8))
    overall = (df[TARGET] == "Yes").mean()
    for ax, c in zip(axes.ravel(), cols):
        rate = df.groupby(c, observed=True)[TARGET].apply(lambda s: (s == "Yes").mean()).sort_values()
        ax.barh(rate.index.astype(str), rate.values, color="#DD8452")
        ax.axvline(overall, ls="--", color="grey", label=f"overall {overall:.1%}")
        for y, v in enumerate(rate.values):
            ax.text(v + 0.005, y, f"{v:.0%}", va="center", fontsize=9)
        ax.set_title(c)
        ax.set_xlim(0, 0.6)
        ax.set_xlabel("churn rate")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Churn rate per category", y=1.01, fontsize=14)
    _save(fig, "03_categorical_churn_rates.png")


def plot_tenure_contract(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    rate = (df.groupby(["tenure_band", "Contract"], observed=True)[TARGET]
              .apply(lambda s: (s == "Yes").mean()).unstack())
    rate.plot(kind="bar", ax=axes[0], rot=0)
    axes[0].set_title("Churn rate by tenure band and contract")
    axes[0].set_ylabel("churn rate")
    sns.scatterplot(data=df.sample(2500, random_state=1), x="tenure", y="MonthlyCharges",
                    hue=TARGET, palette=CHURN_COLORS, alpha=0.6, s=18, ax=axes[1])
    axes[1].set_title("Tenure vs MonthlyCharges (sample of 2,500)")
    fig.suptitle("Interaction of tenure, contract and price", y=1.03)
    _save(fig, "04_tenure_contract.png")


def plot_correlation(df_enc):
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "num_addon_services",
            "avg_monthly_spend", "SeniorCitizen", "Partner", "Dependents",
            "PaperlessBilling", "OnlineSecurity", "TechSupport", TARGET]
    corr = df_enc[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                mask=np.triu(np.ones_like(corr, dtype=bool), k=1))
    ax.set_title("Pearson correlation matrix (encoded features)")
    _save(fig, "05_correlation.png")
    return corr


def plot_pca(df_enc):
    """2-D PCA projection (Week 02 lecture) to see how separable the classes are."""
    X = pd.get_dummies(df_enc.drop(columns=[TARGET, "tenure_band"]), drop_first=True).astype(float)
    Xs = StandardScaler().fit_transform(X)
    pca = PCA().fit(Xs)
    comp = pca.transform(Xs)[:, :2]
    cum = np.cumsum(pca.explained_variance_ratio_)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(range(1, len(cum) + 1), cum, marker="o")
    axes[0].axhline(0.95, ls="--", color="red")
    axes[0].set_xlabel("number of components")
    axes[0].set_ylabel("cumulative explained variance")
    axes[0].set_title("PCA explained variance")
    sc = axes[1].scatter(comp[:, 0], comp[:, 1], c=df_enc[TARGET], cmap="coolwarm", s=6, alpha=0.5)
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].set_title("First two principal components (red = churn)")
    fig.suptitle("PCA of the encoded feature space", y=1.03)
    _save(fig, "06_pca.png")
    return int(np.argmax(cum >= 0.95) + 1), X.shape[1], pca.explained_variance_ratio_[:2].tolist()


def statistical_tests(df):
    """Chi-square for categoricals and Mann-Whitney U for numerics vs churn."""
    rows = []
    cat_cols = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
                "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
                "Contract", "PaperlessBilling", "PaymentMethod"]
    for c in cat_cols:
        chi2, p, _, _ = chi2_contingency(pd.crosstab(df[c], df[TARGET]))
        rows.append({"feature": c, "test": "chi-square", "statistic": round(chi2, 2), "p_value": p})
    for c in ["tenure", "MonthlyCharges", "TotalCharges"]:
        u, p = mannwhitneyu(df.loc[df[TARGET] == "Yes", c], df.loc[df[TARGET] == "No", c])
        rows.append({"feature": c, "test": "Mann-Whitney U", "statistic": round(u, 1), "p_value": p})
    out = pd.DataFrame(rows).sort_values("p_value")
    out["significant_0.05"] = out["p_value"] < 0.05
    return out


def run_eda():
    raw = load_raw()
    quality = data_quality_report(raw)
    df = engineer_features(clean(raw))          # readable labels for charts
    df_enc = encode_binary(df)                  # numeric version for correlation / PCA

    plot_class_balance(df)
    plot_numeric_distributions(df)
    plot_categorical_churn_rates(df)
    plot_tenure_contract(df)
    corr = plot_correlation(df_enc)
    n95, n_feat, pc_var = plot_pca(df_enc)
    tests = statistical_tests(df)
    tests.to_csv(RESULTS_DIR / "eda_statistical_tests.csv", index=False)

    churn_by = lambda c: df.groupby(c, observed=True)[TARGET].apply(lambda s: round((s == "Yes").mean(), 4)).to_dict()
    summary = {
        "data_quality": quality,
        "iqr_outliers": iqr_outlier_counts(df, ["tenure", "MonthlyCharges", "TotalCharges"]).to_dict(),
        "numeric_describe": df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2).to_dict(),
        "median_by_churn": df.groupby(TARGET)[["tenure", "MonthlyCharges", "TotalCharges"]].median().to_dict(),
        "churn_rate_by": {c: churn_by(c) for c in ["Contract", "InternetService", "PaymentMethod",
                                                    "PaperlessBilling", "TechSupport", "OnlineSecurity",
                                                    "SeniorCitizen", "gender", "Partner", "Dependents",
                                                    "tenure_band", "num_addon_services"]},
        "corr_with_target": corr[TARGET].drop(TARGET).round(3).to_dict(),
        "corr_tenure_totalcharges": round(float(corr.loc["tenure", "TotalCharges"]), 3),
        "pca_components_for_95pct": n95,
        "pca_total_features": n_feat,
        "pca_first_two_var": [round(v, 3) for v in pc_var],
        "gender_chi2_p": float(tests.set_index("feature").loc["gender", "p_value"]),
    }
    with open(RESULTS_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("EDA finished - figures saved to", FIG_DIR)
    return summary


if __name__ == "__main__":
    run_eda()
