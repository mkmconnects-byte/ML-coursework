"""
main.py
Runs the whole coursework end to end:
    Task 1 -> EDA
    Task 2 -> preprocessing, default models, GridSearchCV tuning, evaluation
    Task 3 -> fairness audit + sensitive-attribute experiment
Results are written to outputs/results, figures to outputs/figures and the
tuned models to outputs/models.

Usage:  python src/main.py
"""
import json
import time
import warnings

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from config import CV_FOLDS, MODEL_DIR, RANDOM_STATE, RESULTS_DIR, SENSITIVE_COLS
from data_prep import get_feature_lists, prepare_dataset
from eda import run_eda
from evaluate import (compute_metrics, fairness_audit, plot_confusion_matrices,
                      plot_feature_importance, plot_roc_pr, plot_setting_comparison,
                      plot_tuning_curves)
from models import MODEL_NAMES, make_pipeline, param_grid

warnings.filterwarnings("ignore")
SCORING = "f1"   # primary optimisation metric (see report section 4)


def main():
    t0 = time.time()
    # ---------------- Task 1 ----------------
    run_eda()

    # ---------------- corpus preparation ----------------
    X_train, X_test, y_train, y_test, df = prepare_dataset()
    numeric, binary, nominal = get_feature_lists()
    split_info = {
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_churn_rate": float(y_train.mean()), "test_churn_rate": float(y_test.mean()),
        "n_input_features": len(numeric) + len(binary) + len(nominal),
        "n_model_features_after_ohe": None,
    }
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    rows, default_models, tuned_models, searches, best_params = [], {}, {}, {}, {}

    for name in MODEL_NAMES:
        # ---------- Setting 1: default hyper-parameters ----------
        base = make_pipeline(name)
        cv_f1 = cross_val_score(base, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
        base.fit(X_train, y_train)
        default_models[name] = base
        for set_name, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
            rows.append({"model": name, "setting": "Default", "metric_set": set_name,
                         "cv_f1_mean": cv_f1.mean(), "cv_f1_std": cv_f1.std(),
                         **compute_metrics(base, X, y)})

        # ---------- Setting 2: GridSearchCV tuned ----------
        start = time.time()
        gs = GridSearchCV(make_pipeline(name), param_grid(name), scoring=SCORING, cv=cv,
                          n_jobs=-1, refit=True, return_train_score=True)
        gs.fit(X_train, y_train)
        searches[name] = gs
        tuned = gs.best_estimator_
        tuned_models[name] = tuned
        best_params[name] = {k: str(v) for k, v in gs.best_params_.items()}
        best_params[name]["n_candidates"] = len(gs.cv_results_["params"])
        best_params[name]["search_seconds"] = round(time.time() - start, 1)
        cv_std = gs.cv_results_["std_test_score"][gs.best_index_]
        for set_name, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
            rows.append({"model": name, "setting": "Tuned", "metric_set": set_name,
                         "cv_f1_mean": gs.best_score_, "cv_f1_std": cv_std,
                         **compute_metrics(tuned, X, y)})
        joblib.dump(tuned, MODEL_DIR / f"{name}_tuned.joblib")
        print(f"{name}: best CV F1 = {gs.best_score_:.4f}  params = {gs.best_params_}")

    split_info["n_model_features_after_ohe"] = len(
        tuned_models["LogisticRegression"].named_steps["prep"].get_feature_names_out())

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "model_results.csv", index=False)

    # ---------------- figures ----------------
    plot_confusion_matrices(default_models, X_test, y_test, "07a_confusion_default.png",
                            "Confusion matrices - default hyper-parameters (test set)")
    plot_confusion_matrices(tuned_models, X_test, y_test, "07b_confusion_tuned.png",
                            "Confusion matrices - tuned hyper-parameters (test set)")
    plot_tuning_curves(searches, "08_tuning_curves.png")
    plot_setting_comparison(results, "09_default_vs_tuned.png")
    plot_roc_pr(tuned_models, X_test, y_test, "11_roc_pr_tuned.png",
                "ROC and Precision-Recall curves - tuned models (test set)")
    perm_df, coef_df = plot_feature_importance(tuned_models["RandomForest"],
                                               tuned_models["LogisticRegression"],
                                               X_test, y_test, "10_feature_importance.png")
    perm_df[~perm_df["feature"].isin(SENSITIVE_COLS)].to_csv(
        RESULTS_DIR / "rf_permutation_importance.csv", index=False)
    coef_df.to_csv(RESULTS_DIR / "lr_coefficients.csv", index=False)

    # ---------------- ablation: is SMOTE helping? ----------------
    ablation = []
    for name in MODEL_NAMES:
        no_smote = make_pipeline(name, use_smote=False)
        no_smote.set_params(**searches[name].best_params_)
        no_smote.fit(X_train, y_train)
        ablation.append({"model": name, "imbalance_handling": "none",
                         **compute_metrics(no_smote, X_test, y_test)})
        ablation.append({"model": name, "imbalance_handling": "SMOTE (train folds only)",
                         **compute_metrics(tuned_models[name], X_test, y_test)})
    pd.DataFrame(ablation).to_csv(RESULTS_DIR / "smote_ablation.csv", index=False)

    # ---------------- Task 3: ethics experiments ----------------
    fair = []
    for name, m in tuned_models.items():
        f = fairness_audit(m, X_test, y_test)
        f.insert(0, "model", name)
        fair.append(f)
    pd.concat(fair).to_csv(RESULTS_DIR / "fairness_audit.csv", index=False)

    # does adding gender / SeniorCitizen as inputs change anything?
    sens = []
    for name in MODEL_NAMES:
        with_s = make_pipeline(name, include_sensitive=True)
        with_s.set_params(**searches[name].best_params_)
        with_s.fit(X_train, y_train)
        sens.append({"model": name, "features": "with gender + SeniorCitizen",
                     **compute_metrics(with_s, X_test, y_test)})
        sens.append({"model": name, "features": "without (submitted)",
                     **compute_metrics(tuned_models[name], X_test, y_test)})
    pd.DataFrame(sens).to_csv(RESULTS_DIR / "sensitive_feature_experiment.csv", index=False)

    with open(RESULTS_DIR / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    with open(RESULTS_DIR / "split_info.json", "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"Finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
