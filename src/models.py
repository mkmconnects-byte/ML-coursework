"""
models.py
Task 2 - model pipelines and hyper-parameter grids for
K-Nearest Neighbours, Logistic Regression and Random Forest.
"""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from config import RANDOM_STATE
from data_prep import build_preprocessor

MODEL_NAMES = ["KNN", "LogisticRegression", "RandomForest"]


def make_pipeline(name: str, use_smote: bool = True, include_sensitive: bool = False) -> Pipeline:
    """Build the default (un-tuned) pipeline for a model name."""
    steps = []
    if name == "KNN":
        steps.append(("prep", build_preprocessor(scale=True, include_sensitive=include_sensitive)))
        steps.append(("pca", "passthrough"))
        clf = KNeighborsClassifier()
    elif name == "LogisticRegression":
        steps.append(("prep", build_preprocessor(scale=True, include_sensitive=include_sensitive)))
        clf = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
    elif name == "RandomForest":
        steps.append(("prep", build_preprocessor(scale=False, include_sensitive=include_sensitive)))
        clf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    else:
        raise ValueError(name)

    steps.append(("smote", SMOTE(random_state=RANDOM_STATE) if use_smote else "passthrough"))
    steps.append(("clf", clf))
    return Pipeline(steps)
