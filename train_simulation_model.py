"""
Trains the simulation model used ONLY for "what if I change this habit?" questions.

Why a second model: the main model keeps the displayed score, but when one habit is changed it can move
the wrong way (for example, more sleep giving a lower score). This model may only move in sensible
directions, so it is less accurate but safe for comparing changes.

Usage: python train_simulation_model.py            (prints the comparison, saves nothing)
       python train_simulation_model.py --output Simulation_Model.pkl
"""

import argparse
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from retrain_model import (
    FEATURE_COLS,
    ORDINAL_COLS,
    OTHER_NUMERIC_COLS,
    SKEWED_COLS,
    build_pipeline,
    load_dataset,
)

# Allowed direction for each habit: 1 = may only raise the estimate, -1 = may only lower it, 0 = free
DIRECTIONS: Dict[str, int] = {
    "Study_Hours": 0,
    "Age": 0,
    "Avg_Daily_Usage_Hours": -1,
    "Daily_Unlocks": -1,
    "Physical_Activity_Hours": 1,
    "Sleep_Hours_Per_Night": 1,
    "Stress_Level": -1,
}

# One-step changes used to check the direction on every test student
DIRECTION_CHECKS: Dict[str, float] = {
    "Sleep_Hours_Per_Night": 1.0,
    "Avg_Daily_Usage_Hours": -1.0,
    "Daily_Unlocks": -25,
    "Physical_Activity_Hours": 20 / 60,
}


def split_data():
    df = load_dataset()
    return train_test_split(df[FEATURE_COLS], df["Mental_Health_Score"], test_size=0.20, random_state=42)


def build_simulation_pipeline(X_train: pd.DataFrame) -> Pipeline:
    preprocessor = build_pipeline().named_steps["preprocessor"]
    preprocessor.fit(X_train)
    # Same order as the preprocessor: log-scaled, plain numbers, stress, then one-hot columns (no rule)
    ordered = SKEWED_COLS + OTHER_NUMERIC_COLS + ORDINAL_COLS
    if set(ordered) != set(DIRECTIONS):
        raise RuntimeError("The habit columns changed. Update DIRECTIONS before training.")
    one_hot_count = preprocessor.transform(X_train.head(1)).shape[1] - len(ordered)
    directions = [DIRECTIONS[name] for name in ordered] + [0] * one_hot_count
    return Pipeline([
        ("preprocessor", build_pipeline().named_steps["preprocessor"]),
        (
            "rf",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_split=6,
                min_samples_leaf=3,
                max_features=0.4,
                random_state=42,
                monotonic_cst=directions,
            ),
        ),
    ])


def wrong_way_rates(model: Any, X: pd.DataFrame) -> Dict[str, float]:
    """Share of students whose estimate drops after a change that should help."""
    base = model.predict(X)
    rates = {}
    for column, step in DIRECTION_CHECKS.items():
        changed = X.copy()
        changed[column] = changed[column] + step
        rates[column] = round(float((model.predict(changed) < base - 1e-9).mean()), 4)
    return rates


def evaluate(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    predicted = model.predict(X_test)
    return {
        "r2": round(float(r2_score(y_test, predicted)), 4),
        "mae": round(float(mean_absolute_error(y_test, predicted)), 4),
        "wrong_way": wrong_way_rates(model, X_test),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", help="Where to save the simulation model. Omit to only compare.")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = split_data()
    simulation = build_simulation_pipeline(X_train).fit(X_train, y_train)
    current = joblib.load("Mental_Health_Model.pkl")

    print("Same 80/20 test split for both models")
    print("Current model   :", evaluate(current, X_test, y_test))
    print("Simulation model:", evaluate(simulation, X_test, y_test))

    if args.output:
        if args.output == "Mental_Health_Model.pkl":
            raise SystemExit("Refusing to overwrite the main model.")
        joblib.dump(simulation, args.output, compress=3)
        print(f"Saved simulation model to {args.output}")


if __name__ == "__main__":
    main()
