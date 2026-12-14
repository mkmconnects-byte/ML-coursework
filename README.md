# CM2604 Machine Learning – Coursework Part 01
## Telco Customer Churn Prediction (KNN · Logistic Regression · Random Forest)

Binary classification of customer churn on the IBM / Kaggle **Telco Customer Churn** dataset
(7,043 customers, 21 columns, 26.5 % churn).

| Task | What is done | Where |
|---|---|---|
| Task 1 | Exploratory data analysis, statistical tests, PCA, 6 figures | `src/eda.py`, notebook §1 |
| Task 2 | Cleaning, feature engineering, encoding, scaling, SMOTE, KNN / LR / RF in two settings (default vs GridSearchCV-tuned), evaluation | `src/data_prep.py`, `src/models.py`, `src/evaluate.py`, `src/main.py` |
| Task 3 | Fairness audit, sensitive-attribute experiment, ethics and post-deployment plan | `src/evaluate.py`, report §6 |

### Results (test set, tuned models)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| KNN (k = 27, Manhattan) | 0.472 | 0.799 | 0.593 | 0.818 |
| Logistic Regression (C = 0.5, L2) | 0.498 | 0.797 | 0.613 | 0.840 |
| Random Forest (400 trees, depth 6) | 0.561 | 0.687 | 0.618 | 0.838 |

Logistic Regression is recommended (best ROC-AUC, recall 0.797 close to KNN's 0.799 with better precision, F1 close to RF, interpretable).

### Project structure
```
coursework/
├── data/Telco-Customer-Churn.csv        raw dataset
├── src/
│   ├── config.py                        paths, column groups, constants
│   ├── data_prep.py                     cleaning, feature engineering, preprocessing
│   ├── eda.py                           Task 1 – EDA figures + statistics
│   ├── models.py                        pipelines + hyper-parameter grids
│   ├── evaluate.py                      metrics, plots, explainability, fairness audit
│   └── main.py                          runs everything end to end
├── notebooks/Telco_Churn_Classification.ipynb   step-by-step walkthrough with outputs
├── outputs/
│   ├── figures/                         all charts used in the report
│   └── results/                         csv / json results
├── report/CM2604_Coursework_Report.docx final report (code in Appendix B)
└── requirements.txt
```

### How to run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
python src/main.py              # ~6 minutes, regenerates outputs/
jupyter notebook notebooks/Telco_Churn_Classification.ipynb
```

### Dataset
BlastChar (2018) *Telco Customer Churn*, Kaggle – https://www.kaggle.com/datasets/blastchar/telco-customer-churn
(original IBM sample data).
