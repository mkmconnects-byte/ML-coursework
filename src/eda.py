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
