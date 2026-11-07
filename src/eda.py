"""
eda.py
Task 1 - Exploratory Data Analysis and visualisation.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import FIG_DIR, TARGET
from data_prep import clean, engineer_features, load_raw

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
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    import numpy as np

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
