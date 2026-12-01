from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "telecol_data.csv")

data = data.drop(columns=["customerID"], errors="ignore")
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

y = data["Churn"].map({"No": 0, "Yes": 1})
X = data.drop(columns=["Churn"])

# Keep test data separate while encoding and scaling the features.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

X_train = pd.get_dummies(X_train, drop_first=True, dtype=float)
X_test = pd.get_dummies(X_test, drop_first=True, dtype=float)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# Fill missing values using training data only.
fill_values = X_train.median()
X_train = X_train.fillna(fill_values)
X_test = X_test.fillna(fill_values)

# Scale using the training data's average and standard deviation.
averages = X_train.mean()
scales = X_train.std(ddof=0).replace(0, 1) 
X_train = (X_train - averages) / scales
X_test = (X_test - averages) / scales

# Select the 20 features most strongly correlated with churn.
correlations = X_train.corrwith(y_train).abs().sort_values(ascending=False)
selected_features = correlations.head(20).index.tolist()

# Train the Logistic Regression model.
model = LogisticRegression(max_iter=2000, random_state=42)
model.fit(X_train[selected_features], y_train)

predictions = model.predict(X_test[selected_features])
probabilities = model.predict_proba(X_test[selected_features])[:, 1]

print("Selected features:", ", ".join(selected_features))
print("Test accuracy:", round(accuracy_score(y_test, predictions), 3))
print("Test ROC AUC:", round(roc_auc_score(y_test, probabilities), 3))
print(
    classification_report(
        y_test,
        predictions,
        target_names=["No churn", "Churn"],
        zero_division=0,
    )
)

# Save the model together with the values needed to prepare new rows.
joblib.dump(
    {
        "model": model,
        "columns": X_train.columns.tolist(),
        "selected_features": selected_features,
        "fill_values": fill_values,
        "averages": averages,
        "scales": scales,
    },
    "churn_model.joblib",
)
