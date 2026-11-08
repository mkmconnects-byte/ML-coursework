"""
models.py
Task 2 - model pipelines and hyper-parameter grids for
K-Nearest Neighbours, Logistic Regression and Random Forest.

Every model is wrapped in an imbalanced-learn Pipeline:
    preprocessing -> (optional PCA) -> SMOTE -> classifier
so that scaling, encoding and over-sampling are fitted ONLY on the
training folds during cross-validation. Over-sampling before the split
would leak synthetic copies of test customers into training.
"""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from config import RANDOM_STATE
from data_prep import build_preprocessor


def make_pipeline(name: str, use_smote: bool = True, include_sensitive: bool = False) -> Pipeline:
    """Build the default (un-tuned) pipeline for a model name."""
    steps = []
    if name == "KNN":
        # distance based -> features MUST be on the same scale
        steps.append(("prep", build_preprocessor(scale=True, include_sensitive=include_sensitive)))
        steps.append(("pca", "passthrough"))          # PCA is tried in the grid
        clf = KNeighborsClassifier()                  # default k = 5, uniform, euclidean
    elif name == "LogisticRegression":
        # gradient based + regularised -> scaling makes the penalty fair across features
        steps.append(("prep", build_preprocessor(scale=True, include_sensitive=include_sensitive)))
        clf = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)   # default C = 1, L2
    elif name == "RandomForest":
        # tree splits are threshold based -> scaling is not needed
        steps.append(("prep", build_preprocessor(scale=False, include_sensitive=include_sensitive)))
        clf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)   # 100 trees, full depth
    else:
        raise ValueError(name)

    steps.append(("smote", SMOTE(random_state=RANDOM_STATE) if use_smote else "passthrough"))
    steps.append(("clf", clf))
    return Pipeline(steps)


def param_grid(name: str) -> dict:
    """Search spaces used by GridSearchCV (keys use pipeline step prefixes)."""
    if name == "KNN":
        return {
            "pca": ["passthrough", PCA(n_components=0.95, random_state=RANDOM_STATE)],
            "clf__n_neighbors": list(range(3, 52, 4)),        # 3, 7, ..., 51 (odd -> no ties)
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2],                                 # 1 = Manhattan, 2 = Euclidean
        }
    if name == "LogisticRegression":
        return {
            "clf__C": [0.001, 0.01, 0.1, 0.5, 1, 10, 100],    # inverse regularisation strength
            "clf__penalty": ["l1", "l2"],
            "clf__solver": ["liblinear"],                     # supports both l1 and l2
        }
    if name == "RandomForest":
        return {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [None, 6, 10, 14],
            "clf__min_samples_leaf": [1, 3, 5],
            "clf__max_features": ["sqrt", 0.3],
        }
    raise ValueError(name)


MODEL_NAMES = ["KNN", "LogisticRegression", "RandomForest"]
