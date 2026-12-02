from pathlib import Path
import json

import duckdb
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from evaluate_global_ml_forecasting_all25 import (
    PANEL_FILE,
    EVALUATION_WINDOWS,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    FEATURE_COLUMNS,
    build_features,
)

OUTPUT_DIR = Path("results/hyperparameter_tuning_all25")
VALIDATION_END = pd.Timestamp("2026-02-28")
HOLDOUT_START = pd.Timestamp("2026-03-01")

CONFIGS = {
    "original": {
        "learning_rate": 0.05,
        "max_iter": 150,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 2.0,
    },
    "lower_learning_rate": {
        "learning_rate": 0.03,
        "max_iter": 250,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 2.0,
    },
    "higher_learning_rate": {
        "learning_rate": 0.08,
        "max_iter": 150,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 2.0,
    },
    "fewer_leaves": {
        "learning_rate": 0.05,
        "max_iter": 150,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 20,
        "l2_regularization": 2.0,
    },
    "more_leaves": {
        "learning_rate": 0.05,
        "max_iter": 150,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 2.0,
    },
    "larger_min_leaf": {
        "learning_rate": 0.05,
        "max_iter": 150,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 40,
        "l2_regularization": 2.0,
    },
    "stronger_regularization": {
        "learning_rate": 0.05,
        "max_iter": 150,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 10.0,
    },
    "weaker_regularization": {
        "learning_rate": 0.05,
        "max_iter": 150,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 0.1,
    },
}


def make_model(params):
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )

    regressor = HistGradientBoostingRegressor(
        loss="squared_error",
        early_stopping=False,
        random_state=42,
        **params,
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", regressor),
    ])


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    total_actual = np.sum(actual)

    return {
        "n_forecasts": len(actual),
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": (
            np.sum(np.abs(error)) / total_actual * 100
            if total_actual else np.nan
        ),
        "Bias_units": np.mean(error),
        "Bias_pct": (
            np.sum(error) / total_actual * 100
            if total_actual else np.nan
        ),
    }


def evaluate_config(features, months, config_name, params):
    prediction_rows = []

    for month in months:
        month_start = month.start_time

        train = features[
            features["order_date"] < month_start
        ].copy()

        test = features[
            features["order_date"].dt.to_period("M") == month
        ].copy()

        if train.empty or test.empty:
            continue

        model = make_model(params)
        model.fit(train[FEATURE_COLUMNS], train["actual"])

        predictions = np.maximum(
            0.0,
            model.predict(test[FEATURE_COLUMNS]),
        )

        result = test[
            ["order_date", "pickup_point", "actual",
             "weekday_average_4"]
        ].copy()

        result["configuration"] = config_name
        result["prediction"] = predictions
        result["evaluation_month"] = str(month)
        prediction_rows.append(result)

        print(
            f"  {config_name}: {month} "
            f"(train={len(train):,}, test={len(test):,})"
        )

    if not prediction_rows:
        raise RuntimeError(
            f"No predictions generated for {config_name}"
        )

    return pd.concat(prediction_rows, ignore_index=True)


def summarize_predictions(predictions, period):
    rows = []

    for name, group in predictions.groupby("configuration"):
        rows.append({
            "period": period,
            "configuration": name,
            **calculate_metrics(
                group["actual"],
                group["prediction"],
            ),
        })

    if period == "validation":
        baseline = predictions.drop_duplicates(
            ["order_date", "pickup_point"]
        )
        rows.append({
            "period": period,
            "configuration": "weekday_average_4",
            **calculate_metrics(
                baseline["actual"],
                baseline["weekday_average_4"],
            ),
        })

    return pd.DataFrame(rows)


def main():
    if not PANEL_FILE.exists():
        raise FileNotFoundError(PANEL_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Panel: {PANEL_FILE}")
    print(f"Output: {OUTPUT_DIR.resolve()}")

    df = duckdb.query(f"""
        SELECT
            CAST(order_date AS DATE) AS order_date,
            pickup_point,
            daily_quantity,
            is_observed
        FROM read_parquet('{PANEL_FILE}')
    """).df()

    df["order_date"] = pd.to_datetime(df["order_date"])
    df["daily_quantity"] = pd.to_numeric(
        df["daily_quantity"], errors="coerce"
    )
    df["is_observed"] = df["is_observed"].astype(bool)

    observed = df[
        df["is_observed"] & df["daily_quantity"].notna()
    ].copy()
    observed["weekday_number"] = observed["order_date"].dt.dayofweek

    print(
        f"Observed rows: {len(observed):,}; "
        f"pickup points: {observed['pickup_point'].nunique()}"
    )

    print("Building historical features...")
    features = build_features(observed)
    features = features.sort_values("order_date").reset_index(drop=True)

    evaluation_start = pd.Timestamp(EVALUATION_WINDOWS[0][1])
    evaluation_end = pd.Timestamp(EVALUATION_WINDOWS[-1][2])

    validation_months = sorted(
        features.loc[
            (features["order_date"] >= evaluation_start)
            & (features["order_date"] <= VALIDATION_END),
            "order_date",
        ].dt.to_period("M").unique()
    )

    holdout_months = sorted(
        features.loc[
            (features["order_date"] >= HOLDOUT_START)
            & (features["order_date"] <= evaluation_end),
            "order_date",
        ].dt.to_period("M").unique()
    )

    print(
        f"Validation months: {len(validation_months)} "
        f"({validation_months[0]} to {validation_months[-1]})"
    )
    print(
        f"Holdout months: {len(holdout_months)} "
        f"({holdout_months[0]} to {holdout_months[-1]})"
    )

    validation_predictions = []

    print("\n===== VALIDATION: CONFIGURATION SEARCH =====")
    for config_name, params in CONFIGS.items():
        print(f"\nEvaluating {config_name}")
        result = evaluate_config(
            features, validation_months, config_name, params
        )
        validation_predictions.append(result)

    validation_predictions = pd.concat(
        validation_predictions, ignore_index=True
    )

    validation_predictions.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False,
    )

    validation_summary = summarize_predictions(
        validation_predictions, "validation"
    ).sort_values("WAPE_pct")

    validation_summary.to_csv(
        OUTPUT_DIR / "validation_metrics.csv",
        index=False,
    )

    validation_monthly = (
        validation_predictions.groupby(
            ["evaluation_month", "configuration"]
        )
        .apply(
            lambda g: pd.Series(
                calculate_metrics(g["actual"], g["prediction"])
            ),
            include_groups=False,
        )
        .reset_index()
    )

    validation_monthly.to_csv(
        OUTPUT_DIR / "validation_metrics_by_month.csv",
        index=False,
    )

    selected_name = (
        validation_summary[
            validation_summary["configuration"] != "weekday_average_4"
        ]
        .sort_values("WAPE_pct")
        .iloc[0]["configuration"]
    )

    selected_params = CONFIGS[selected_name]

    print("\n===== SELECTED CONFIGURATION =====")
    print(selected_name)
    print(json.dumps(selected_params, indent=2))

    (OUTPUT_DIR / "selected_configuration.json").write_text(
        json.dumps(
            {
                "configuration": selected_name,
                "parameters": selected_params,
                "selection_metric": "pooled validation WAPE",
                "validation_end": str(VALIDATION_END.date()),
                "holdout_start": str(HOLDOUT_START.date()),
            },
            indent=2,
        )
    )

    print("\n===== FINAL UNTOUCHED HOLDOUT =====")

    holdout_configs = {
        "original": CONFIGS["original"],
        "selected": selected_params,
    }

    holdout_predictions = []

    for config_name, params in holdout_configs.items():
        result = evaluate_config(
            features, holdout_months, config_name, params
        )
        holdout_predictions.append(result)

    holdout_predictions = pd.concat(
        holdout_predictions, ignore_index=True
    )

    holdout_predictions.to_csv(
        OUTPUT_DIR / "holdout_predictions.csv",
        index=False,
    )

    holdout_summary = summarize_predictions(
        holdout_predictions, "holdout"
    )

    baseline = holdout_predictions.drop_duplicates(
        ["order_date", "pickup_point"]
    )

    baseline_row = pd.DataFrame([{
        "period": "holdout",
        "configuration": "weekday_average_4",
        **calculate_metrics(
            baseline["actual"],
            baseline["weekday_average_4"],
        ),
    }])

    holdout_summary = pd.concat(
        [holdout_summary, baseline_row],
        ignore_index=True,
    ).sort_values("WAPE_pct")

    holdout_summary.to_csv(
        OUTPUT_DIR / "holdout_metrics.csv",
        index=False,
    )

    print("\n===== VALIDATION RESULTS =====")
    print(validation_summary.to_string(index=False))

    print("\n===== HOLDOUT RESULTS =====")
    print(holdout_summary.to_string(index=False))

    print("\nResults saved under:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
