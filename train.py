"""Assess logistic regression using held-out predictions for every Cleveland record."""
from pathlib import Path
import json

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent


def load_data():
    rows = np.genfromtxt(ROOT / "data/processed.cleveland.data", delimiter=",",
                         missing_values="?", filling_values=np.nan)
    if rows.shape != (303, 14) or not np.isin(rows[:, -1], range(5)).all():
        raise ValueError("Expected the original 303 Cleveland records with labels 0 to 4.")
    return rows[:, :-1], (rows[:, -1] > 0).astype(int)


def evaluate(X, y):
    # Age, resting blood pressure, cholesterol, max heart rate and ST depression.
    numeric = [0, 3, 4, 7, 9]
    categorical = [1, 2, 5, 6, 8, 10, 11, 12]
    transform = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
        ("codes", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore")), categorical)
    ])
    # Fit preprocessing inside each training fold to prevent leakage.
    model = make_pipeline(transform, LogisticRegression(max_iter=2000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=43)
    scores = cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
    assert np.isfinite(scores).all() and len(scores) == len(y)
    return scores


def main():
    X, y = load_data()
    scores = evaluate(X, y)
    predicted = scores >= 0.5
    baseline = max(y.mean(), 1 - y.mean())
    print(f"Rows: {len(y)} | Missing cells: {np.isnan(X).sum()}")
    print(f"Majority baseline: {baseline:.1%} | Accuracy: {accuracy_score(y, predicted):.1%}")
    print(confusion_matrix(y, predicted))
    template = (ROOT / "dashboard.html").read_text(encoding="utf-8")
    result = (template.replace("RECORDS_JSON", json.dumps(list(zip(y.tolist(), scores.tolist()))))
              .replace("AUC_VALUE", f"{roc_auc_score(y, scores):.3f}")
              .replace("BASE_VALUE", f"{baseline:.1%}"))
    (ROOT / "report.html").write_text(result, encoding="utf-8")
    print("Open report.html in your browser.")


if __name__ == "__main__":
    main()
