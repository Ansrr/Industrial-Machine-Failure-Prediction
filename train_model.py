"""Train and save the AI4I machine-failure models."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
ARTIFACTS = ROOT / "artifacts"
TARGET = "Machine failure"
NUMERIC = ["Air temperature [K]", "Process temperature [K]",
           "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
FEATURES = ["Type", *NUMERIC]
SEED = 42


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    X, y = df[FEATURES].copy(), df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    prep = ColumnTransformer([
        ("numbers", StandardScaler(), NUMERIC),
        ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ])
    models = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED),
            {"model__C": [0.1, 1, 10]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"model__max_depth": [None, 8, 16], "model__min_samples_leaf": [1, 5]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1),
            {"model__max_depth": [None, 16], "model__min_samples_leaf": [1, 3]},
        ),
    }

    results, best = {}, None
    for name, (estimator, grid) in models.items():
        base = Pipeline([("prepare", prep), ("model", estimator)])
        cv_scores = cross_val_score(base, X_train, y_train, cv=5,
                                    scoring="recall", n_jobs=-1)
        search = GridSearchCV(base, grid, cv=5, scoring="recall", n_jobs=-1,
                              refit=True, return_train_score=False)
        search.fit(X_train, y_train)
        pred = search.predict(X_test)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        results[name] = {
            "cross_validation_scores": [round(float(v), 4) for v in cv_scores],
            "cross_validation_mean": round(float(cv_scores.mean()), 4),
            "best_cv_recall": round(float(search.best_score_), 4),
            "best_parameters": {k.replace("model__", ""): v
                                for k, v in search.best_params_.items()},
            "test": {
                "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
                "confusion_matrix": cm.tolist(),
            },
        }
        if best is None or search.best_score_ > best[0]:
            best = (search.best_score_, name, search.best_estimator_)
        print(f"Finished {name}: tuned 5-fold recall={search.best_score_:.3f}")

    _, selected_name, selected_model = best
    bundle = {"pipeline": selected_model, "features": FEATURES,
              "numeric_features": NUMERIC, "target": TARGET,
              "model_name": selected_name}
    joblib.dump(bundle, ARTIFACTS / "machine_failure_model.joblib")
    summary = {
        "rows": int(len(df)), "columns": list(df.columns),
        "features": FEATURES, "target": TARGET,
        "target_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        "models": results, "selected_model": selected_name,
        "selection_score": "Highest tuned 5-fold failure-class recall",
    }
    (ARTIFACTS / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved model: {selected_name}")


if __name__ == "__main__":
    main()
