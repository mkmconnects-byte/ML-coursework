"""
data_prep.py
Loading, cleaning and feature engineering for the Telco Customer Churn data.
Steps follow the data-cleaning process from the Week 02 lecture:
  1. remove duplicate / irrelevant observations
  2. fix structural errors
  3. check outliers
  4. handle missing data
  5. validate
followed by feature engineering, encoding and the train/test split.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (BINARY_COLS, DATA_PATH, ID_COL, NOMINAL_COLS, NUMERIC_COLS,
                    RANDOM_STATE, SENSITIVE_COLS, SERVICE_COLS, TARGET, TEST_SIZE)


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Read the raw csv exactly as downloaded from Kaggle / IBM."""
    return pd.read_csv(path)


def data_quality_report(df: pd.DataFrame) -> dict:
    """Small summary used in the report (corpus preparation section)."""
    tc_numeric = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df[ID_COL].duplicated().sum()),
        "null_cells": int(df.isna().sum().sum()),
        "blank_TotalCharges": int(tc_numeric.isna().sum()),
        "blank_TotalCharges_tenure_values": sorted(
            df.loc[tc_numeric.isna(), "tenure"].unique().tolist()),
        "churn_rate": float((df[TARGET] == "Yes").mean()),
    }


def iqr_outlier_counts(df: pd.DataFrame, cols) -> pd.Series:
    """Count values outside 1.5*IQR for each numeric column."""
    counts = {}
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        counts[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    return pd.Series(counts, name="iqr_outliers")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw data (still human readable)."""
    df = df.copy()

    # Step 1 - duplicates / irrelevant columns
    df = df.drop_duplicates()
    df = df.drop(columns=[ID_COL])          # an ID carries no predictive meaning

    # Step 2 - structural errors
    # TotalCharges is stored as text because 11 rows contain a blank " "
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    # "No internet service" / "No phone service" = "No" for the add-on columns.
    # This info is already held by InternetService / PhoneService, so keeping
    # it would only add redundant (perfectly collinear) dummy columns.
    for c in SERVICE_COLS:
        df[c] = df[c].replace({"No internet service": "No", "No phone service": "No"})

    # Step 4 - missing values
    # All 11 blank TotalCharges rows have tenure = 0 (brand new customers who
    # have not been billed yet), so the correct value is 0, not the mean.
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Step 5 - validation checks
    assert df.isna().sum().sum() == 0, "missing values remain"
    assert (df["MonthlyCharges"] > 0).all()
    assert df["tenure"].between(0, 72).all()
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new features from existing ones (lecture: 'create new features')."""
    df = df.copy()
    addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
              "StreamingTV", "StreamingMovies"]
    # how many optional services a customer pays for (engagement / stickiness)
    df["num_addon_services"] = (df[addons] == "Yes").sum(axis=1)
    # average amount actually billed per month over the customer lifetime
    # (tenure 0 -> use the current monthly charge)
    df["avg_monthly_spend"] = np.where(df["tenure"] > 0,
                                       df["TotalCharges"] / df["tenure"].replace(0, 1),
                                       df["MonthlyCharges"])
    # tenure bands, only used for EDA charts (not a model input)
    df["tenure_band"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                               labels=["0-12m", "13-24m", "25-48m", "49-72m"])
    return df


def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Map Yes/No columns and the target to 1/0."""
    df = df.copy()
    yes_no = {"Yes": 1, "No": 0}
    for c in BINARY_COLS + SERVICE_COLS + [TARGET]:
        df[c] = df[c].map(yes_no).astype(int)
    df["gender"] = (df["gender"] == "Female").astype(int)   # only kept for auditing
    return df


def get_feature_lists(include_sensitive: bool = False):
    """Return (numeric, binary, nominal) feature names used by the models.

    By default gender and SeniorCitizen are *not* given to the models
    (fairness-through-unawareness). They are kept aside for the fairness audit.
    """
    binary = BINARY_COLS + SERVICE_COLS
    if include_sensitive:
        binary = binary + SENSITIVE_COLS
    return list(NUMERIC_COLS), binary, list(NOMINAL_COLS)


def build_preprocessor(scale: bool = True, include_sensitive: bool = False) -> ColumnTransformer:
    """ColumnTransformer that is fitted only on training folds (no leakage).

    scale=True  -> z-score standardisation of numeric features (KNN, LR)
    scale=False -> numeric features passed through (Random Forest is
                   scale invariant because it splits on thresholds)
    """
    numeric, binary, nominal = get_feature_lists(include_sensitive)
    num_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_step, numeric),
            ("bin", "passthrough", binary),
            # drop='first' avoids the dummy-variable trap (multicollinearity)
            ("nom", OneHotEncoder(drop="first", handle_unknown="ignore"), nominal),
        ],
        verbose_feature_names_out=False,
    )


def prepare_dataset():
    """Full corpus-preparation pipeline. Returns X_train, X_test, y_train, y_test, df."""
    raw = load_raw()
    df = encode_binary(engineer_features(clean(raw)))
    X = df.drop(columns=[TARGET, "tenure_band"])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    return X_train, X_test, y_train, y_test, df
