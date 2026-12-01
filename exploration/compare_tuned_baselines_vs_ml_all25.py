from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from evaluate_global_ml_forecasting_all25 import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    FEATURE_COLUMNS,
    EVALUATION_WINDOWS,
    build_features,
    make_model,
    calculate_metrics,
)

PANEL_FILE = (
    Path.home() / "Downloads" / "hhm_daily_forecasting_panel_all25.parquet"
)
BASELINE_FILE = (
    Path("results/baseline_tuning_all25")
    / "weekday_tuning_predictions.csv"
)
OUTPUT_DIR = Path("results/baseline_vs_ml_all25")

BASELINE_METHODS = [
    "weekday_average_2",
    "weekday_average_4",
    "weekday_average_6",
    "weekday_average_8",
    "weekday_average_12",
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading panel and tuned-baseline evaluation rows...")

    df = duckdb.query("""
        SELECT
            CAST(order_date AS DATE) AS order_date,
            pickup_point,
            daily_quantity,
            is_observed
        FROM read_parquet(?)
    """, params=[str(PANEL_FILE)]).df()

    df["order_date"] = pd.to_datetime(df["order_date"])
    df["daily_quantity"] = pd.to_numeric(
        df["daily_quantity"], errors="coerce"
    )
    df["is_observed"] = df["is_observed"].astype(bool)
    df["weekday_number"] = df["order_date"].dt.dayofweek

    observed = df[
        df["is_observed"] & df["daily_quantity"].notna()
    ].copy()

    baseline = pd.read_csv(BASELINE_FILE)
    baseline["order_date"] = pd.to_datetime(baseline["order_date"])

    print(f"Baseline comparison rows: {len(baseline):,}")

    print("\nBuilding the original ML features...")
    features = build_features(observed)

    # Keep the original eight rolling evaluation windows.
    features["evaluation_window"] = None

    for name, start, end in EVALUATION_WINDOWS:
        mask = (
            (features["order_date"] >= pd.Timestamp(start))
            & (features["order_date"] <= pd.Timestamp(end))
        )
        features.loc[mask, "evaluation_window"] = name

    # Retain only target rows eligible for all five tuned baselines.
    keys = baseline[
        ["order_date", "pickup_point"]
    ].drop_duplicates()

    test_features = features.merge(
        keys,
        on=["order_date", "pickup_point"],
        how="inner",
        validate="one_to_one",
    )

    if len(test_features) != len(baseline):
        raise RuntimeError(
            f"Feature/baseline row mismatch: "
            f"{len(test_features):,} vs {len(baseline):,}"
        )

    # Attach the five baseline predictions to the original ML features.
    comparison = test_features.merge(
        baseline[
            ["order_date", "pickup_point", "actual"] + BASELINE_METHODS
        ],
        on=["order_date", "pickup_point"],
        how="inner",
        suffixes=("_ml", "_baseline"),
        validate="one_to_one",
    )

    if not np.allclose(
        comparison["actual_ml"],
        comparison["actual_baseline"],
    ):
        raise RuntimeError("Actual quantities do not match.")

    comparison["weekday_average_4"] = comparison["weekday_average_4_baseline"]
    comparison["actual"] = comparison["actual_ml"]

    evaluation_months = sorted(
        comparison["order_date"].dt.to_period("M").unique()
    )

    prediction_parts = []
    training_log = []

    print("\nTraining the original monthly ML models...")

    for month in evaluation_months:
        month_start = month.start_time

        train = features[
            features["order_date"] < month_start
        ].copy()

        test = comparison[
            comparison["order_date"].dt.to_period("M") == month
        ].copy()

        if train.empty or test.empty:
            continue

        model = make_model()
        model.fit(train[FEATURE_COLUMNS], train["actual"])

        test["global_ml"] = np.maximum(
            0.0,
            model.predict(test[FEATURE_COLUMNS]),
        )

        prediction_parts.append(test)

        training_log.append({
            "month": str(month),
            "training_rows": len(train),
            "comparison_rows": len(test),
        })

        print(
            f"{month}: trained on {len(train):,} rows; "
            f"predicted {len(test):,} comparison rows"
        )

    if not prediction_parts:
        raise RuntimeError("No ML predictions were generated.")

    predictions = pd.concat(prediction_parts, ignore_index=True)

    methods = BASELINE_METHODS + ["global_ml"]

    overall = pd.DataFrame([
        {
            "method": method,
            **calculate_metrics(predictions, method),
        }
        for method in methods
    ])

    window_rows = []

    for window, group in predictions.groupby(
        "evaluation_window", sort=False
    ):
        for method in methods:
            window_rows.append({
                "evaluation_window": window,
                **calculate_metrics(group, method),
                "method": method,
            })

    by_window = pd.DataFrame(window_rows)

    predictions.to_csv(
        OUTPUT_DIR / "comparison_predictions.csv",
        index=False,
    )
    overall.to_csv(
        OUTPUT_DIR / "comparison_overall.csv",
        index=False,
    )
    by_window.to_csv(
        OUTPUT_DIR / "comparison_by_window.csv",
        index=False,
    )
    pd.DataFrame(training_log).to_csv(
        OUTPUT_DIR / "training_log.csv",
        index=False,
    )

    print("\n========== FAIR COMPARISON ==========")
    print(f"Common evaluation rows: {len(predictions):,}")
    print(f"Evaluation months: {len(evaluation_months)}")

    print("\nOVERALL PERFORMANCE")
    print(
        overall.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\nWAPE BY WINDOW (%)")
    print(
        by_window.pivot(
            index="evaluation_window",
            columns="method",
            values="WAPE_pct",
        ).round(2).to_string()
    )

    print("\nSaved results in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
