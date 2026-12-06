
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, "exploration")
import evaluate_global_ml_forecasting_all25 as ev

point = "b73fc63876e68b0b"
comparison_point = "2542941672fd21b8"
cutoff = pd.Timestamp("2025-02-01")

# Load the same panel used by the evaluator.
df = duckdb.query(f"""
    SELECT
        CAST(order_date AS DATE) AS order_date,
        pickup_point,
        daily_quantity,
        is_observed
    FROM read_parquet('{ev.PANEL_FILE}')
""").df()

df["order_date"] = pd.to_datetime(df["order_date"])
df["daily_quantity"] = pd.to_numeric(
    df["daily_quantity"], errors="coerce"
)
df["is_observed"] = df["is_observed"].astype(bool)
df["weekday_number"] = df["order_date"].dt.dayofweek

observed = df[
    df["is_observed"] & df["daily_quantity"].notna()
].copy()

# Recreate the exact historical feature matrix.
features = ev.build_features(observed)

train = features[features["order_date"] < cutoff].copy()
test = features[
    (features["order_date"] >= cutoff)
    & (features["order_date"] < "2025-03-01")
].copy()

# Fit the same model used in the February evaluation.
model = ev.make_model()
model.fit(train[ev.FEATURE_COLUMNS], train["actual"])

# Predict both training and February rows.
train["prediction"] = np.maximum(
    0, model.predict(train[ev.FEATURE_COLUMNS])
)
test["prediction"] = np.maximum(
    0, model.predict(test[ev.FEATURE_COLUMNS])
)

print("\n========== TRAINING ROW COUNTS ==========")
print(
    train.groupby("pickup_point")
    .size()
    .rename("training_rows")
    .to_string()
)

print("\n========== TRAINING PERFORMANCE BY LOCATION ==========")

for p in [point, comparison_point]:
    subset = train[train["pickup_point"] == p].copy()

    print(f"\nPickup point: {p}")
    print(f"Training rows: {len(subset)}")

    print(
        subset[["actual", "prediction"]]
        .describe()
        .round(2)
        .to_string()
    )

    print(
        "Training MAE:",
        round(
            np.mean(np.abs(
                subset["actual"] - subset["prediction"]
            )),
            2,
        ),
    )

print("\n========== FEBRUARY PERFORMANCE ==========")

for p in [point, comparison_point]:
    subset = test[test["pickup_point"] == p].copy()

    print(f"\nPickup point: {p}")
    print(f"February rows: {len(subset)}")

    print(
        subset[[
            "order_date",
            "actual",
            "prediction",
            "weekday_average_4",
            "recent_mean_28",
        ]]
        .round(2)
        .to_string(index=False)
    )
