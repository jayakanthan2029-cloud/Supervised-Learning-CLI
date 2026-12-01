# Supervised Learning: Telecom Churn

A simple supervised-learning example that predicts customer churn with
Logistic Regression. The script encodes categorical columns, scales numeric
features, selects the 20 features most correlated with churn, evaluates the
model on a held-out test set, and saves the trained model.

## Requirements

- Python 3.9 or newer
- The packages listed in `requirements.txt`
- A `telecol_data.csv` file placed beside `final.py`

The dataset is not included in this repository. Use a dataset you are allowed
to access that has the same columns, including a `Churn` column with `Yes` and
`No` values.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python final.py
```

The script prints accuracy, ROC AUC, and a classification report. It writes the
trained model and preprocessing details to `churn_model.joblib` beside the
script.
