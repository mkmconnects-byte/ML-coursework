"""
data_prep.py
Loading, cleaning and feature engineering for the Telco Customer Churn data.
"""
import numpy as np
import pandas as pd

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
