from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


PANEL_FILE = (
    Path.home() / "Downloads" / "hhm_daily_forecasting_panel_all25.parquet"
)
OUTPUT_DIR = Path("results") / "baseline_tuning_all25"

WINDOWS = [
    ("Sep-Nov 2024", "2024-09-01", "2024-12-01"),
    ("Dec 2024-Feb 2025", "2024-12-01", "2025-03-01"),
    ("Mar-May 2025", "2025-03-01", "2025-06-01"),
    ("Jun-Aug 2025", "2025-06-01", "2025-09-01"),
    ("Sep-Nov 2025", "2025-09-01", "2025-12-01"),
    ("Dec 2025-Feb 2026", "2025-12-01", "2026-03-01"),
    ("Mar-May 2026", "2026-03-01", "2026-06-01"),
    ("Jun-Aug 2026", "2026-06-01", "2026-09-01"),
]

WINDOWS = [
    (name, pd.Timestamp(start), pd.Timestamp(end))
    for name, start, end in WINDOWS
]

WINDOW_SIZES = [2, 4, 6, 8, 12]


def calculate_metrics(data, column):
    actual = data["actual"].to_numpy(dtype=float)
    predicted = data[column].to_numpy(dtype=float)
    error = predicted - actual

    return {
        "method": column,
        "n_forecasts": len(data),
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "WAPE_pct": (
            np.abs(error).sum() / actual.sum() * 100
            if actual.sum() > 0 else np.nan
        ),
        "Bias": np.mean(error),
    }


def main():
    if not PANEL_FILE.exists():
        raise FileNotFoundError(PANEL_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading all-25 panel...")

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

    df["evaluation_window"] = None
    for name, start, end in WINDOWS:
        mask = (
            (df["order_date"] >= start)
            & (df["order_date"] < end)
        )
        df.loc[mask, "evaluation_window"] = name

    targets = df[
        df["is_observed"]
        & df["daily_quantity"].notna()
        & df["evaluation_window"].notna()
    ].copy()

    points = {
        point: group.sort_values("order_date").reset_index(drop=True)
        for point, group in df.groupby("pickup_point")
    }

    print(
        f"Observed target rows: {len(targets):,}; "
        f"pickup points: {targets['pickup_point'].nunique()}"
    )

    rows = []
    skipped = 0

    targets = targets.sort_values(
        ["order_date", "pickup_point"]
    )

    for number, target in enumerate(
        targets.itertuples(index=False), start=1
    ):
        point_data = points[target.pickup_point]
        position = pd.Index(point_data["order_date"]).get_loc(
            target.order_date
        )

        previous = position - 1

        if previous < 0:
            skipped += 1
            continue

        observed = (
            point_data["is_observed"]
            & point_data["daily_quantity"].notna()
        ).to_numpy()

        # Require the immediately preceding day to be observed.
        if not observed[previous]:
            skipped += 1
            continue

        # Find the uninterrupted observed segment before the target.
        start_position = previous
        while start_position > 0 and observed[start_position - 1]:
            start_position -= 1

        history = point_data.iloc[
            start_position:previous + 1
        ]

        # 12 same-weekday observations require at least 84 days.
        if len(history) < 84:
            skipped += 1
            continue

        same_weekday = history[
            history["order_date"].dt.dayofweek
            == target.order_date.dayofweek
        ]["daily_quantity"]

        if len(same_weekday) < 12:
            skipped += 1
            continue

        row = {
            "order_date": target.order_date,
            "pickup_point": target.pickup_point,
            "evaluation_window": target.evaluation_window,
            "actual": float(target.daily_quantity),
            "history_days": len(history),
        }

        for size in WINDOW_SIZES:
            row[f"weekday_average_{size}"] = float(
                same_weekday.tail(size).mean()
            )

        rows.append(row)

        if number % 1000 == 0:
            print(f"Checked {number:,}/{len(targets):,} targets...")

    predictions = pd.DataFrame(rows)

    if predictions.empty:
        raise RuntimeError("No eligible forecasts were generated.")

    methods = [f"weekday_average_{n}" for n in WINDOW_SIZES]

    # All methods are evaluated on exactly the same target rows.
    predictions.to_csv(
        OUTPUT_DIR / "weekday_tuning_predictions.csv",
        index=False,
    )

    overall = pd.DataFrame([
        calculate_metrics(predictions, method)
        for method in methods
    ])

    window_rows = []
    for window, group in predictions.groupby("evaluation_window"):
        for method in methods:
            result = calculate_metrics(group, method)
            result["evaluation_window"] = window
            window_rows.append(result)

    by_window = pd.DataFrame(window_rows)

    overall.to_csv(
        OUTPUT_DIR / "weekday_tuning_overall.csv",
        index=False,
    )
    by_window.to_csv(
        OUTPUT_DIR / "weekday_tuning_by_window.csv",
        index=False,
    )

    print("\n========== WEEKDAY BASELINE TUNING ==========")
    print(f"Eligible common forecasts: {len(predictions):,}")
    print(f"Skipped targets: {skipped:,}")
    print(
        f"Coverage: {len(predictions) / len(targets) * 100:.2f}% "
        "of observed targets"
    )

    print("\nOVERALL METRICS")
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
