from pathlib import Path
import argparse
import warnings

import duckdb
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


PANEL_FILE = Path.home() / "Downloads" / "hhm_daily_forecasting_panel_all25.parquet"
OUTPUT_DIR = Path("results") / "sarima_all25"

MIN_HISTORY = 56

EVALUATION_WINDOWS = [
    ("Sep-Nov 2024", "2024-09-01", "2024-11-30"),
    ("Dec 2024-Feb 2025", "2024-12-01", "2025-02-28"),
    ("Mar-May 2025", "2025-03-01", "2025-05-31"),
    ("Jun-Aug 2025", "2025-06-01", "2025-08-31"),
    ("Sep-Nov 2025", "2025-09-01", "2025-11-30"),
    ("Dec 2025-Feb 2026", "2025-12-01", "2026-02-28"),
    ("Mar-May 2026", "2026-03-01", "2026-05-31"),
    ("Jun-Aug 2026", "2026-06-01", "2026-08-31"),
]


def get_window(target_date):
    for name, start, end in EVALUATION_WINDOWS:
        if pd.Timestamp(start) <= target_date <= pd.Timestamp(end):
            return name
    return None


def calculate_metrics(data, prediction_column):
    actual = data["actual"].to_numpy(dtype=float)
    predicted = data[prediction_column].to_numpy(dtype=float)
    error = predicted - actual

    return {
        "method": prediction_column,
        "n_forecasts": len(data),
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": (
            np.sum(np.abs(error)) / np.sum(actual) * 100
            if np.sum(actual) > 0 else np.nan
        ),
        "Bias": np.mean(error),
    }


def sarima_forecast(values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        model = SARIMAX(
            values,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 1, 7),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

        fitted = model.fit(disp=False, maxiter=100)
        prediction = float(np.asarray(fitted.forecast(1))[0])

    if not np.isfinite(prediction):
        return np.nan

    return max(0.0, prediction)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Test the first pickup point and its first 30 evaluation dates.",
    )
    args = parser.parse_args()

    if not PANEL_FILE.exists():
        raise FileNotFoundError(PANEL_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading all-25 daily panel...")

    df = duckdb.query("""
        SELECT
            CAST(order_date AS DATE) AS order_date,
            pickup_point,
            daily_quantity,
            is_observed
        FROM read_parquet(?)
        ORDER BY pickup_point, order_date
    """, params=[str(PANEL_FILE)]).df()

    df["order_date"] = pd.to_datetime(df["order_date"])
    df["daily_quantity"] = pd.to_numeric(
        df["daily_quantity"], errors="coerce"
    )
    df["is_observed"] = df["is_observed"].astype(bool)

    df["evaluation_window"] = df["order_date"].apply(get_window)

    targets = df[
        df["is_observed"]
        & df["daily_quantity"].notna()
        & df["evaluation_window"].notna()
    ].copy()

    points = {
        point: group.sort_values("order_date").reset_index(drop=True)
        for point, group in df.groupby("pickup_point")
    }

    if args.pilot:
        first_point = sorted(points)[0]
        first_targets = targets[
            targets["pickup_point"] == first_point
        ].sort_values("order_date").head(30)

        targets = first_targets
        print(
            f"PILOT: {first_point}, "
            f"{len(targets)} target dates"
        )
    else:
        targets = targets.sort_values(
            ["order_date", "pickup_point"]
        )
        print(
            f"Full evaluation: {targets['pickup_point'].nunique()} "
            f"pickup points, {len(targets):,} observed target rows"
        )

    prediction_rows = []
    skipped = 0
    failed = 0

    for number, target in enumerate(
        targets.itertuples(index=False), start=1
    ):
        point = target.pickup_point
        target_date = target.order_date
        actual = float(target.daily_quantity)

        point_data = points[point]
        date_positions = pd.Index(point_data["order_date"])
        position = date_positions.get_loc(target_date)

        # We need the immediately preceding calendar day.
        previous_position = position - 1

        if previous_position < 0:
            skipped += 1
            continue

        observed = (
            point_data["is_observed"]
            & point_data["daily_quantity"].notna()
        ).to_numpy()

        if not observed[previous_position]:
            skipped += 1
            continue

        # Find the latest uninterrupted observed daily segment.
        start_position = previous_position
        while (
            start_position > 0
            and observed[start_position - 1]
        ):
            start_position -= 1

        history = point_data.iloc[
            start_position:previous_position + 1
        ]

        if len(history) < MIN_HISTORY:
            skipped += 1
            continue

        values = history["daily_quantity"].to_numpy(dtype=float)
        history_dates = history["order_date"]
        target_weekday = target_date.dayofweek

        same_weekday = history[
            history["order_date"].dt.dayofweek == target_weekday
        ]["daily_quantity"]

        seasonal_naive = (
            float(same_weekday.iloc[-1])
            if len(same_weekday) >= 1 else np.nan
        )

        weekday_average_4 = (
            float(same_weekday.tail(4).mean())
            if len(same_weekday) >= 4 else np.nan
        )

        try:
            sarima_prediction = sarima_forecast(values)
        except Exception:
            sarima_prediction = np.nan
            failed += 1

        prediction_rows.append({
            "order_date": target_date,
            "pickup_point": point,
            "evaluation_window": target.evaluation_window,
            "actual": actual,
            "history_days": len(history),
            "history_start": history_dates.iloc[0],
            "history_end": history_dates.iloc[-1],
            "seasonal_naive": seasonal_naive,
            "weekday_average_4": weekday_average_4,
            "sarima": sarima_prediction,
        })

        if number % 100 == 0:
            print(
                f"Processed {number}/{len(targets)} targets..."
            )

    predictions = pd.DataFrame(prediction_rows)

    suffix = "_pilot" if args.pilot else ""

    prediction_file = (
        OUTPUT_DIR / f"sarima_predictions{suffix}.csv"
    )
    metrics_file = (
        OUTPUT_DIR / f"sarima_metrics_by_window{suffix}.csv"
    )
    overall_file = (
        OUTPUT_DIR / f"sarima_overall{suffix}.csv"
    )

    if predictions.empty:
        print("\nNo eligible forecasts were generated.")
        print(f"Skipped targets: {skipped}")
        return

    predictions.to_csv(prediction_file, index=False)

    # Compare all methods on exactly the same rows.
    common = predictions.dropna(
        subset=[
            "actual",
            "seasonal_naive",
            "weekday_average_4",
            "sarima",
        ]
    ).copy()

    methods = [
        "seasonal_naive",
        "weekday_average_4",
        "sarima",
    ]

    overall = pd.DataFrame([
        calculate_metrics(common, method)
        for method in methods
    ])

    window_rows = []

    for window, group in common.groupby("evaluation_window"):
        for method in methods:
            row = calculate_metrics(group, method)
            row["evaluation_window"] = window
            window_rows.append(row)

    by_window = pd.DataFrame(window_rows)

    overall.to_csv(overall_file, index=False)
    by_window.to_csv(metrics_file, index=False)

    print("\n========== SARIMA RESULTS ==========")
    print(f"Generated forecasts: {len(predictions):,}")
    print(f"Common comparison rows: {len(common):,}")
    print(f"Skipped targets: {skipped:,}")
    print(f"STL fit failures: {failed:,}")

    print("\nOVERALL METRICS")
    print(overall.to_string(index=False))

    print("\nMETRICS BY WINDOW")
    print(
        by_window.pivot(
            index="evaluation_window",
            columns="method",
            values="WAPE_pct",
        ).round(2).to_string()
    )

    print("\nSaved:")
    print(prediction_file)
    print(metrics_file)
    print(overall_file)


if __name__ == "__main__":
    main()
