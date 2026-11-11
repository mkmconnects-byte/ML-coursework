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

Logistic Regression is recommended (best recall and ROC-AUC, same F1 as RF, interpretable).
