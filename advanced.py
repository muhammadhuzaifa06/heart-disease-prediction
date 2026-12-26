"""Generate an offline model comparison from the original Cleveland data."""
from pathlib import Path
import json

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import permutation_importance
from sklearn.base import clone


ROOT = Path(__file__).resolve().parent


def load_data():
    rows = np.genfromtxt(ROOT / "data/processed.cleveland.data", delimiter=",",
                         missing_values="?", filling_values=np.nan)
    if rows.shape != (303, 14) or not np.isin(rows[:, -1], range(5)).all():
        raise ValueError("Expected the original 303 Cleveland records with labels 0 to 4.")
    return rows[:, :-1], (rows[:, -1] > 0).astype(int)


def preprocessing():
    # Age, resting blood pressure, cholesterol, max heart rate and ST depression.
    numeric = [0, 3, 4, 7, 9]
    categorical = [1, 2, 5, 6, 8, 10, 11, 12]
    transform = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
        ("codes", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore")), categorical)
    ])
    return transform


def evaluate(X, y, estimator, splits):
    scores = np.full(len(y), np.nan)
    importance = []
    for train, test in splits:
        model = make_pipeline(preprocessing(), clone(estimator))
        model.fit(X[train], y[train])
        scores[test] = model.predict_proba(X[test])[:, 1]
        # Shuffle original columns before encoding, only on held-out rows.
        result = permutation_importance(model, X[test], y[test], scoring="roc_auc",
                                        n_repeats=5, random_state=43)
        importance.append(result.importances_mean)
    assert np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))
    fpr, tpr, _ = roc_curve(y, scores)
    return dict(scores=scores.tolist(), auc=roc_auc_score(y, scores),
                curve=np.column_stack((fpr, tpr)).tolist(),
                importance=np.mean(importance, axis=0).tolist())


def main():
    X, y = load_data()
    splits = list(StratifiedKFold(5, shuffle=True, random_state=43).split(X, y))
    models = {}
    for name, estimator in [
        ("Logistic regression", LogisticRegression(max_iter=2000)),
        ("Random forest", RandomForestClassifier(n_estimators=100, random_state=43)),
        ("Nearest neighbours", KNeighborsClassifier(n_neighbors=11, algorithm="kd_tree")),
    ]:
        result = evaluate(X, y, estimator, splits)
        acc = accuracy_score(y, np.array(result["scores"]) >= .5)
        print(f"{name}: accuracy {acc:.1%}, ROC AUC {result['auc']:.3f}", flush=True)
        models[name] = result
    payload = json.dumps(dict(y=y.tolist(), models=models), allow_nan=False)
    template = (ROOT / "lab-template.html").read_text(encoding="utf-8")
    assert template.count("LAB_JSON") == 1
    (ROOT / "lab.html").write_text(template.replace("LAB_JSON", payload), encoding="utf-8")
    print("Open lab.html in a browser.")


if __name__ == "__main__":
    main()
