"""
config.py
Central place for file paths, column groups and constants so every
script in the project uses the same settings.
CM2604 Machine Learning - Telco Customer Churn coursework
"""
from pathlib import Path

# ---------- paths ----------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "Telco-Customer-Churn.csv"
FIG_DIR = ROOT_DIR / "outputs" / "figures"
RESULTS_DIR = ROOT_DIR / "outputs" / "results"
MODEL_DIR = ROOT_DIR / "outputs" / "models"

for d in (FIG_DIR, RESULTS_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------- reproducibility ----------
RANDOM_STATE = 42
TEST_SIZE = 0.20      # 80 / 20 stratified hold-out split
CV_FOLDS = 5          # stratified k-fold used inside GridSearchCV

# ---------- target ----------
TARGET = "Churn"
ID_COL = "customerID"

# ---------- raw column groups ----------
# Yes/No style columns that become 0/1
BINARY_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]

# Add-on service columns. "No internet service" / "No phone service"
# mean the same thing as "No" for these columns, so they are merged.
SERVICE_COLS = [
    "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

# nominal columns with more than two categories -> one-hot encoded
NOMINAL_COLS = ["InternetService", "Contract", "PaymentMethod"]

# continuous numeric columns -> scaled for KNN and Logistic Regression
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges",
                "num_addon_services", "avg_monthly_spend"]

# sensitive / protected attributes (used for the fairness audit)
SENSITIVE_COLS = ["gender", "SeniorCitizen"]
