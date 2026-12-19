import argparse
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

TOP_COUNTRIES = [
    "Other", "India", "USA", "Canada", "Australia",
    "UK", "Germany", "Mexico", "Turkey", "France",
]
SKEWED_COLS = ["Study_Hours"]
OTHER_NUMERIC_COLS = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
ORDINAL_COLS = ["Stress_Level"]
NOMINAL_COLS = ["Gender", "Academic_Level", "Most_Used_Platform", "Purpose_Of_Use", "Grouped_country"]
FEATURE_COLS = SKEWED_COLS + OTHER_NUMERIC_COLS + ORDINAL_COLS + NOMINAL_COLS


def load_dataset(csv_path: str | Path = "Student Social Media And Mental Health Impact.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates().reset_index(drop=True)
    df["Grouped_country"] = df["Country"].apply(lambda c: c if c in TOP_COUNTRIES else "Other")
    return df


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "Skewed_Pipeline",
                Pipeline([
                    ("log_transform", FunctionTransformer(np.log1p)),
                    ("scale", StandardScaler()),
                ]),
                SKEWED_COLS,
            ),
            ("Plain_Numeric", StandardScaler(), OTHER_NUMERIC_COLS),
            ("Ordinal", OrdinalEncoder(categories=[["Low", "Medium", "High", "Very High"]]), ORDINAL_COLS),
            ("Normal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL_COLS),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_split=6,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def check_data_leakage(X_train: pd.DataFrame, X_test: pd.DataFrame) -> Dict[str, Any]:
    """Verifies disjoint train/test indices and zero duplicate feature rows across splits."""
    index_overlap = len(set(X_train.index) & set(X_test.index))
    train_hashes = set(pd.util.hash_pandas_object(X_train, index=False))
    test_hashes = set(pd.util.hash_pandas_object(X_test, index=False))
    row_overlap = len(train_hashes & test_hashes)
    return {
        "index_overlap": index_overlap,
        "feature_row_overlap": row_overlap,
        "passed": index_overlap == 0 and row_overlap == 0,
    }


def train_and_evaluate(
    csv_path: str | Path = "Student Social Media And Mental Health Impact.csv",
    run_cv: bool = True,
    grouped_split: bool = False,
) -> Tuple[Pipeline, Dict[str, Any]]:
    df = load_dataset(csv_path)
    X = df[FEATURE_COLS]
    y = df["Mental_Health_Score"]

    if grouped_split:
        groups = pd.util.hash_pandas_object(X, index=False)
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        train_idx, test_idx = next(splitter.split(X, y, groups=groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    leakage = check_data_leakage(X_train, X_test)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    train_r2 = float(r2_score(y_train, y_train_pred))
    test_r2 = float(r2_score(y_test, y_test_pred))
    test_mae = float(mean_absolute_error(y_test, y_test_pred))
    test_mse = float(mean_squared_error(y_test, y_test_pred))
    test_rmse = float(np.sqrt(test_mse))
    residuals = y_test - y_test_pred

    metrics: Dict[str, Any] = {
        "train_r2": round(train_r2, 4),
        "test_r2": round(test_r2, 4),
        "generalization_gap": round(train_r2 - test_r2, 4),
        "test_mae": round(test_mae, 4),
        "test_mse": round(test_mse, 4),
        "test_rmse": round(test_rmse, 4),
        "residuals_mean": round(float(residuals.mean()), 4),
        "leakage_check": leakage,
    }

    if run_cv:
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(build_pipeline(), X, y, cv=cv, scoring="r2")
        metrics["cv_r2_mean"] = round(float(cv_scores.mean()), 4)
        metrics["cv_r2_std"] = round(float(cv_scores.std()), 4)

    return pipeline, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the regularized wellness model.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output path to save the trained model. Omit to evaluate without overwriting.",
    )
    parser.add_argument("--no-cv", action="store_true", help="Skip 5-fold cross-validation.")
    parser.add_argument(
        "--grouped-split",
        action="store_true",
        help="Use GroupShuffleSplit on feature-row hash instead of the default 80/20 split.",
    )
    args = parser.parse_args()

    pipeline, metrics = train_and_evaluate(run_cv=not args.no_cv, grouped_split=args.grouped_split)

    print("\n" + "=" * 54)
    print(" MODEL EVALUATION & DIAGNOSTIC REPORT ")
    print("=" * 54)
    print(f"Split Mode              : {'grouped-split' if args.grouped_split else 'default-80-20'}")
    print(f"Training R2 Score       : {metrics['train_r2']:.4f}")
    print(f"Testing R2 Score        : {metrics['test_r2']:.4f}")
    print(f"Generalization Gap      : {metrics['generalization_gap'] * 100:.2f}%")
    if "cv_r2_mean" in metrics:
        print(f"5-Fold CV Mean R2       : {metrics['cv_r2_mean']:.4f} +/- {metrics['cv_r2_std']:.4f}")
    print(f"Mean Absolute Error     : {metrics['test_mae']:.4f} points")
    print(f"Root Mean Squared Error : {metrics['test_rmse']:.4f} points")
    print(f"Residuals Mean (Bias)   : {metrics['residuals_mean']:.4f}")
    print(f"Index Overlap           : {metrics['leakage_check']['index_overlap']}")
    print(f"Duplicate Feature Rows  : {metrics['leakage_check']['feature_row_overlap']}")
    print("=" * 54)

    if args.output:
        joblib.dump(pipeline, args.output)
        print(f"[SUCCESS] Saved model to {args.output}")


if __name__ == "__main__":
    main()
