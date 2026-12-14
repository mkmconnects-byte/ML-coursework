# ML Coursework - Telco Customer Churn

CM2604 Machine Learning coursework (Part 01).

The goal is to predict whether a telecom customer will churn (leave the company) using the Telco Customer Churn dataset from Kaggle. I compared three models: K-Nearest Neighbours, Logistic Regression and Random Forest.

## What's in here

- `data/` - the dataset (Telco-Customer-Churn.csv)
- `src/` - the Python code
  - `config.py` - file paths and settings
  - `data_prep.py` - cleaning, feature engineering and preprocessing
  - `eda.py` - exploratory data analysis and charts
  - `models.py` - the three models and their tuning grids
  - `evaluate.py` - metrics, plots and the fairness check
  - `main.py` - runs everything
- `notebooks/` - Jupyter notebook that walks through the same steps
- `outputs/` - saved charts and results

## How to run

```
pip install -r requirements.txt
python src/main.py
```

It takes about 5-6 minutes and saves all the charts and results into `outputs/`.

## Results

| Model | F1 | Recall | ROC-AUC |
|---|---|---|---|
| KNN | 0.593 | 0.799 | 0.818 |
| Logistic Regression | 0.613 | 0.797 | 0.840 |
| Random Forest | 0.618 | 0.687 | 0.838 |

Logistic Regression and Random Forest performed about the same, and both did better than KNN. I chose Logistic Regression as the final model because it has the best ROC-AUC, catches about 80% of churners and is easy to explain.

## Dataset

Telco Customer Churn - https://www.kaggle.com/datasets/blastchar/telco-customer-churn
