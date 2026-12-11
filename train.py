"""Training and evaluation pipeline for Heart Disease Prediction.

Uses the multi-center UCI Heart Disease dataset (heart_disease_uci.csv),
which contains 920 records across 4 medical centers (Cleveland, Hungary,
Switzerland, VA Long Beach).

Note: HeartDiseaseTrain-Test.csv is intentionally excluded from training
because all 302 of its unique rows are already present in the Cleveland
subset of heart_disease_uci.csv, with 723 duplicate rows, inverted target
labels, and scrambled categorical strings.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalch",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


def normalize_boolean_column(series: pd.Series) -> pd.Series:
    """Standardize boolean-like values to 'True'/'False' strings while preserving NaN."""
    mapping = {
        True: "True",
        False: "False",
        "TRUE": "True",
        "FALSE": "False",
        "True": "True",
        "False": "False",
        "true": "True",
        "false": "False",
        "yes": "True",
        "no": "False",
        "Yes": "True",
        "No": "False",
    }
    return series.map(lambda v: mapping.get(v, np.nan) if pd.notna(v) else np.nan)


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load heart_disease_uci.csv, deduplicate, fix impossible zeros, and split X/y."""
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["id", "dataset"]).drop_duplicates().reset_index(drop=True)

    # Zero resting BP or serum cholesterol are encoded missing values in UCI cohorts
    df["trestbps"] = df["trestbps"].replace(0, np.nan)
    df["chol"] = df["chol"].replace(0, np.nan)

    for col in ("fbs", "exang"):
        df[col] = normalize_boolean_column(df[col])

    y = (df["num"] > 0).astype(int)
    X = df[FEATURE_COLUMNS].copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Create leakage-free preprocessing transformer for numeric and categorical inputs."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", KNNImputer(n_neighbors=7)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, dict[str, float]]:
    """Benchmark candidate model families with CV and held-out test metrics."""
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, C=0.5, random_state=42),
        "SVC": SVC(probability=True, C=1.0, gamma="scale", random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=4, random_state=42
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=400, max_depth=10, min_samples_leaf=3, random_state=42
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.04, max_depth=3, subsample=0.8, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_depth=4, min_samples_leaf=15, random_state=42
        ),
    }

    results: dict[str, dict[str, float]] = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", estimator)])
        cv_scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=["accuracy", "roc_auc", "f1"]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        results[name] = {
            "cv_accuracy": float(cv_scores["test_accuracy"].mean()),
            "cv_roc_auc": float(cv_scores["test_roc_auc"].mean()),
            "cv_f1": float(cv_scores["test_f1"].mean()),
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
            "test_f1": float(f1_score(y_test, y_pred)),
        }
    return results


def tune_and_build_ensemble(
    X_train: pd.DataFrame, y_train: pd.Series, cv: StratifiedKFold
) -> tuple[Pipeline, dict[str, object]]:
    """Tune component estimators on the training set and build a soft-voting ensemble."""
    tuned_params: dict[str, object] = {}

    # Tune LogisticRegression
    lr_grid = GridSearchCV(
        Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        param_grid={"classifier__C": [0.1, 0.25, 0.5, 1.0, 2.0]},
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    tuned_params["lr"] = lr_grid.best_params_

    # Tune SVC
    svc_grid = GridSearchCV(
        Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("classifier", SVC(probability=True, random_state=42)),
            ]
        ),
        param_grid={
            "classifier__C": [0.5, 1.0, 2.0],
            "classifier__gamma": ["scale", 0.03, 0.05],
        },
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    svc_grid.fit(X_train, y_train)
    tuned_params["svc"] = svc_grid.best_params_

    # Tune RandomForest
    rf_grid = GridSearchCV(
        Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("classifier", RandomForestClassifier(random_state=42)),
            ]
        ),
        param_grid={
            "classifier__n_estimators": [300, 500],
            "classifier__max_depth": [6, 8, 10],
            "classifier__min_samples_leaf": [3, 5],
        },
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    tuned_params["rf"] = rf_grid.best_params_

    # Tune GradientBoosting
    gb_grid = GridSearchCV(
        Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("classifier", GradientBoostingClassifier(subsample=0.8, random_state=42)),
            ]
        ),
        param_grid={
            "classifier__n_estimators": [100, 150, 200],
            "classifier__learning_rate": [0.03, 0.05],
            "classifier__max_depth": [2, 3],
        },
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    gb_grid.fit(X_train, y_train)
    tuned_params["gb"] = gb_grid.best_params_

    lr_best = LogisticRegression(
        max_iter=1000,
        C=lr_grid.best_params_["classifier__C"],
        random_state=42,
    )
    svc_best = SVC(
        probability=True,
        C=svc_grid.best_params_["classifier__C"],
        gamma=svc_grid.best_params_["classifier__gamma"],
        random_state=42,
    )
    rf_best = RandomForestClassifier(
        n_estimators=rf_grid.best_params_["classifier__n_estimators"],
        max_depth=rf_grid.best_params_["classifier__max_depth"],
        min_samples_leaf=rf_grid.best_params_["classifier__min_samples_leaf"],
        random_state=42,
    )
    gb_best = GradientBoostingClassifier(
        n_estimators=gb_grid.best_params_["classifier__n_estimators"],
        learning_rate=gb_grid.best_params_["classifier__learning_rate"],
        max_depth=gb_grid.best_params_["classifier__max_depth"],
        subsample=0.8,
        random_state=42,
    )

    ensemble = VotingClassifier(
        estimators=[
            ("lr", lr_best),
            ("svc", svc_best),
            ("rf", rf_best),
            ("gb", gb_best),
        ],
        voting="soft",
        weights=[1, 1, 2, 2],
    )
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", ensemble),
        ]
    )
    return final_pipeline, tuned_params


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "heart_disease_uci.csv"

    X, y = load_and_clean_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print(f"Dataset loaded: {len(X)} unique records (train={len(X_train)}, test={len(X_test)})")
    print(f"Target positive rate: train={y_train.mean():.3f}, test={y_test.mean():.3f}\n")

    benchmarks = evaluate_candidates(X_train, y_train, X_test, y_test, cv)
    print("Baseline candidate comparison:")
    for model_name, metrics in benchmarks.items():
        print(
            f"  {model_name:20s} | CV Acc={metrics['cv_accuracy']:.4f} AUC={metrics['cv_roc_auc']:.4f}"
            f" | Test Acc={metrics['test_accuracy']:.4f} AUC={metrics['test_roc_auc']:.4f} F1={metrics['test_f1']:.4f}"
        )

    final_pipeline, tuned_params = tune_and_build_ensemble(X_train, y_train, cv)
    ensemble_cv = cross_validate(
        final_pipeline, X_train, y_train, cv=cv, scoring=["accuracy", "roc_auc", "f1"]
    )
    final_pipeline.fit(X_train, y_train)

    y_pred = final_pipeline.predict(X_test)
    y_prob = final_pipeline.predict_proba(X_test)[:, 1]

    test_metrics = {
        "cv_accuracy": round(float(ensemble_cv["test_accuracy"].mean()), 4),
        "cv_roc_auc": round(float(ensemble_cv["test_roc_auc"].mean()), 4),
        "cv_f1": round(float(ensemble_cv["test_f1"].mean()), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    print("\nTuned Soft-Voting Ensemble (LR + SVC + RF + GB):")
    print(f"  CV   -> Acc={test_metrics['cv_accuracy']:.4f}, ROC-AUC={test_metrics['cv_roc_auc']:.4f}, F1={test_metrics['cv_f1']:.4f}")
    print(
        f"  Test -> Acc={test_metrics['test_accuracy']:.4f}, ROC-AUC={test_metrics['test_roc_auc']:.4f}, "
        f"Precision={test_metrics['test_precision']:.4f}, Recall={test_metrics['test_recall']:.4f}, F1={test_metrics['test_f1']:.4f}"
    )
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Heart Disease"]))

    model_path = project_dir / "heart_disease_pipeline.pkl"
    joblib.dump(final_pipeline, model_path)

    metadata = {
        "model_type": "Soft-Voting Ensemble (LogisticRegression, SVC, RandomForest, GradientBoosting)",
        "dataset": "heart_disease_uci.csv (deduplicated, 918 patients across 4 medical centers)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "features": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "tuned_params": tuned_params,
        "metrics": test_metrics,
        "benchmarks": benchmarks,
    }
    metadata_path = project_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved model pipeline to {model_path.name}")
    print(f"Saved metadata to {metadata_path.name}")


if __name__ == "__main__":
    main()
