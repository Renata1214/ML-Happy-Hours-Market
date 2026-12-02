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
    build_features,
)

OUTPUT_DIR = Path("results/feature_ablation_all25")
VALIDATION_END = pd.Timestamp("2026-02-28")

# Each group represents a coherent source of predictive information.
FEATURE_GROUPS = {
    "same_weekday_history": [
        "same_weekday_lag_1",
        "same_weekday_lag_2",
        "same_weekday_lag_3",
        "same_weekday_lag_4",
        "same_weekday_mean_4",
        "same_weekday_std_4",
    ],
    "recent_demand": [
        "lag_1_observed",
        "lag_7_observed",
        "recent_mean_7",
        "recent_mean_28",
        "recent_std_28",
        "recent_trend",
    ],
    "calendar": [
        "weekday",
        "weekday_sin",
        "weekday_cos",
        "month_sin",
        "month_cos",
        "day_of_year_sin",
        "day_of_year_cos",
        "is_weekend",
    ],
    "pickup_point_identity": [
        "pickup_point",
    ],
    "observation_gap": [
        "days_since_last_observation",
    ],
}


def make_model(categorical_features, numeric_features):
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            ("numeric", "passthrough", numeric_features),
        ]
    )

    regressor = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=150,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=42,
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", regressor),
    ])


def calculate_metrics(data):
    actual = data["actual"].to_numpy(dtype=float)
    predicted = data["prediction"].to_numpy(dtype=float)
    error = predicted - actual
    total_actual = actual.sum()

    return {
        "n_forecasts": len(data),
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": (
            np.abs(error).sum() / total_actual * 100
            if total_actual else np.nan
        ),
        "Bias_units": np.mean(error),
        "Bias_pct": (
            error.sum() / total_actual * 100
            if total_actual else np.nan
        ),
    }


def main():
    if not PANEL_FILE.exists():
        raise FileNotFoundError(PANEL_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading panel: {PANEL_FILE}")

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
    df["weekday_number"] = df["order_date"].dt.day_of_week

    observed = df[
        df["is_observed"] & df["daily_quantity"].notna()
    ].copy()

    print(
        f"Observed rows: {len(observed):,}; "
        f"pickup points: {observed['pickup_point'].nunique()}"
    )

    print("\nBuilding historical features...")
    features = build_features(observed)

    if features.empty:
        raise RuntimeError("No feature rows generated.")

    # Preserve pre-validation history for training.
    # Restrict only the evaluation targets to the validation period.
    features = features[
        features["order_date"] <= VALIDATION_END
    ].copy()

    validation_targets = features[
        features["order_date"] >= pd.Timestamp("2024-09-01")
    ].copy()

    validation_targets["evaluation_month"] = (
        validation_targets["order_date"].dt.to_period("M").astype(str)
    )

    validation_months = sorted(
        validation_targets["order_date"].dt.to_period("M").unique()
    )

    print(
        f"Validation months: {len(validation_months)} "
        f"({validation_months[0]} to {validation_months[-1]})"
    )
    print(f"Validation feature rows: {len(features):,}")

    all_features = CATEGORICAL_FEATURES + NUMERIC_FEATURES

    configurations = {
        "full_model": all_features,
    }

    for group_name, removed_features in FEATURE_GROUPS.items():
        configurations[f"without_{group_name}"] = [
            column for column in all_features
            if column not in removed_features
        ]

    prediction_rows = []

    for configuration, selected_features in configurations.items():
        categorical = [
            column for column in CATEGORICAL_FEATURES
            if column in selected_features
        ]
        numeric = [
            column for column in NUMERIC_FEATURES
            if column in selected_features
        ]

        print(
            f"\n===== {configuration} "
            f"({len(selected_features)} features) ====="
        )

        for month in validation_months:
            month_start = month.start_time

            train = features[
                features["order_date"] < month_start
            ].copy()

            test = validation_targets[
                validation_targets["order_date"].dt.to_period("M") == month
            ].copy()

            if train.empty or test.empty:
                continue

            model = make_model(categorical, numeric)
            model.fit(train[selected_features], train["actual"])

            predictions = np.maximum(
                0.0,
                model.predict(test[selected_features]),
            )

            result = test[
                [
                    "order_date",
                    "pickup_point",
                    "actual",
                    "weekday_average_4",
                    "evaluation_month",
                ]
            ].copy()

            result["configuration"] = configuration
            result["prediction"] = predictions
            prediction_rows.append(result)

            print(
                f"  {month}: train={len(train):,}, "
                f"test={len(test):,}"
            )

    if not prediction_rows:
        raise RuntimeError("No model predictions generated.")

    predictions = pd.concat(prediction_rows, ignore_index=True)

    # Add the benchmark on exactly the same eligible target rows.
    baseline = predictions[
        [
            "order_date",
            "pickup_point",
            "actual",
            "weekday_average_4",
            "evaluation_month",
        ]
    ].drop_duplicates(
        subset=["order_date", "pickup_point"]
    ).copy()

    baseline["configuration"] = "weekday_average_4"
    baseline["prediction"] = baseline["weekday_average_4"]

    predictions = pd.concat(
        [predictions, baseline],
        ignore_index=True,
    )

    # Pooled metrics.
    overall_rows = []
    for configuration, group in predictions.groupby("configuration"):
        overall_rows.append({
            "configuration": configuration,
            **calculate_metrics(group),
        })

    overall = pd.DataFrame(overall_rows).sort_values("WAPE_pct")

    # Monthly metrics.
    monthly_rows = []
    for (configuration, month), group in predictions.groupby(
        ["configuration", "evaluation_month"]
    ):
        monthly_rows.append({
            "configuration": configuration,
            "evaluation_month": month,
            **calculate_metrics(group),
        })

    monthly = pd.DataFrame(monthly_rows)

    # Pickup-point metrics.
    point_rows = []
    for (configuration, point), group in predictions.groupby(
        ["configuration", "pickup_point"]
    ):
        point_rows.append({
            "configuration": configuration,
            "pickup_point": point,
            **calculate_metrics(group),
        })

    by_point = pd.DataFrame(point_rows)

    # Coverage is identical across feature ablations because the
    # feature-generation eligibility rule is unchanged.
    observed_targets = observed[
        (observed["order_date"] >= pd.Timestamp("2024-09-01"))
        & (observed["order_date"] <= VALIDATION_END)
    ].copy()

    expected_by_point = (
        observed_targets.groupby("pickup_point")
        .size()
        .rename("observed_target_days")
    )

    eligible_by_point = (
        predictions[
            predictions["configuration"] == "full_model"
        ]
        .groupby("pickup_point")
        .size()
        .rename("eligible_forecasts")
    )

    coverage = pd.concat(
        [expected_by_point, eligible_by_point],
        axis=1,
    ).fillna(0)

    coverage["observed_target_days"] = (
        coverage["observed_target_days"].astype(int)
    )
    coverage["eligible_forecasts"] = (
        coverage["eligible_forecasts"].astype(int)
    )
    coverage["forecast_coverage_pct"] = np.where(
        coverage["observed_target_days"] > 0,
        100 * coverage["eligible_forecasts"]
        / coverage["observed_target_days"],
        np.nan,
    )
    coverage = coverage.reset_index()

    predictions.to_csv(
        OUTPUT_DIR / "predictions.csv", index=False
    )
    overall.to_csv(
        OUTPUT_DIR / "overall_metrics.csv", index=False
    )
    monthly.to_csv(
        OUTPUT_DIR / "monthly_metrics.csv", index=False
    )
    by_point.to_csv(
        OUTPUT_DIR / "pickup_point_metrics.csv", index=False
    )
    coverage.to_csv(
        OUTPUT_DIR / "forecast_coverage_by_point.csv", index=False
    )

    metadata = {
        "validation_start": "2024-09-01",
        "validation_end": str(VALIDATION_END.date()),
        "training_strategy": "Expanding window; retrained monthly",
        "forecast_horizon": "One day ahead",
        "model": "HistGradientBoostingRegressor",
        "model_parameters": {
            "learning_rate": 0.05,
            "max_iter": 150,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 20,
            "l2_regularization": 2.0,
        },
        "feature_groups_removed": FEATURE_GROUPS,
        "note": (
            "Exploratory feature ablation. March-August 2026 was "
            "previously inspected during hyperparameter tuning and "
            "is not treated as an untouched holdout."
        ),
    }

    with open(OUTPUT_DIR / "experiment_metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    print("\n===== OVERALL RESULTS =====")
    print(overall.round(4).to_string(index=False))

    print("\n===== FORECAST COVERAGE =====")
    print(
        f"Eligible forecasts: {coverage['eligible_forecasts'].sum():,}"
    )
    print(
        f"Observed target days: {coverage['observed_target_days'].sum():,}"
    )
    print(
        f"Coverage: "
        f"{coverage['eligible_forecasts'].sum() / coverage['observed_target_days'].sum() * 100:.2f}%"
    )

    print(f"\nSaved experiment outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
