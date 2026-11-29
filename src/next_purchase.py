"""Rank concepts for the next observed basket from pre-basket history."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from heapq import nsmallest
import os
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow import parquet, types
from sklearn.linear_model import LogisticRegression

from src.customer_analysis import ROOT, SPLITS, observation_end


PERSONAL = "personal_frequency"
POPULAR = "recent_popularity"
RANKER = "logistic_ranker"
TOP_K = 5
LIST_SIZE = 25
POPULARITY_WINDOW = pd.Timedelta(days=28)


def load_silver_basket_lines(storage=None):
    """Load cleaned basket lines, concepts, and exact timestamps from Silver."""
    # Step 1: Locate the two Silver Parquets and check the order timestamp type
    if storage is None:
        local_storage = ROOT / "data" / "dagster_silver"
        dagster_storage = (
            ROOT / "dagster" / "dagster-ml-happy-hours-market" / "src"
            / "dagster_ml_happy_hours_market" / "infrastructure" / "storage"
        )
        default_storage = local_storage if local_storage.is_dir() else dagster_storage
        storage = os.getenv("HHM_DAGSTER_STORAGE", default_storage)
    storage = Path(storage).expanduser()
    silver_orders = storage / "silver_customer_orders.parquet"
    silver_reference = storage / "silver_product_reference.parquet"
    missing = [str(path) for path in (silver_orders, silver_reference) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Set HHM_DAGSTER_STORAGE to the Dagster storage directory containing "
            f"both Silver files. Missing: {', '.join(missing)}"
        )
    schema = parquet.read_schema(silver_orders)
    if "order_datetime" not in schema.names or not types.is_timestamp(schema.field("order_datetime").type):
        raise ValueError(
            "Silver order_datetime must be a timestamp. Regenerate the two Silver files "
            f"with Dagster's timestamp-preserving cleaning code. Found an older schema in {silver_orders}."
        )

    # Step 2: Read the order lines and put timezone-aware timestamps in Brussels time
    fields = [
        "order_id", "user_id", "order_datetime", "ean_code", "quantity",
        "new_price", "pickup_point",
    ]
    lines = pd.read_parquet(silver_orders, columns=fields)
    lines["order_id"] = lines["order_id"].astype("string").str.strip().replace("", pd.NA)
    if lines.empty or lines[["order_id", "user_id", "order_datetime"]].isna().any().any():
        raise ValueError("Silver orders must contain order IDs, users and timestamps.")

    timestamps = lines["order_datetime"]
    if timestamps.dt.tz is not None:
        lines["order_datetime"] = timestamps.dt.tz_convert("Europe/Brussels").dt.tz_localize(None)

    # Step 3: Join concepts by barcode and keep lines with an unknown concept
    concepts = pd.read_parquet(silver_reference, columns=["ean_code", "product_concept"])
    concepts = concepts.dropna().drop_duplicates()
    lines = lines.merge(concepts, on="ean_code", how="left", validate="many_to_one")
    # Step 4: Calculate sales from quantity and unit price
    lines["sales"] = lines["quantity"] * lines["new_price"]
    return lines


@dataclass
class Example:
    """Candidates, features, and observed hits for one basket prediction."""

    concepts: list
    features: np.ndarray
    target_count: int
    relevance: np.ndarray
    personal_hits: int
    popular_hits: int
    personal_top: list
    popular_top: list


def _candidates(timestamp, counts, last_seen, popularity, popular, target=()):
    """Build one candidate list and its features from the history so far."""
    # Step 1: Combine the personal and popular lists and keep the first occurrence
    personal = nsmallest(LIST_SIZE, counts, key=lambda concept: (-counts[concept], concept))
    concepts = list(dict.fromkeys([*personal, *popular]))
    personal_top = concepts[:TOP_K]
    popular_top = popular[:TOP_K]
    target = set(target)
    # Step 2: Make the three log-transformed features for each candidate
    rows = [
        [
            counts[concept],
            (timestamp - last_seen[concept]).total_seconds() / 86400 if concept in last_seen else 0,
            popularity[concept],
        ]
        for concept in concepts
    ]
    features = np.log1p(np.asarray(rows, dtype=np.float32).reshape(-1, 3))

    # Step 3: Mark the candidates and baseline suggestions found in the target
    return Example(
        concepts, features, len(target), np.array([concept in target for concept in concepts], dtype=bool),
        sum(concept in target for concept in personal_top),
        sum(concept in target for concept in popular_top),
        personal_top,
        popular_top,
    )


def _prediction_cutoff(orders, as_of_date):
    """Return the first midnight that is outside the prediction history."""
    # Step 1: Find the end of the available history for the default run
    end = observation_end(orders)
    if as_of_date is None:
        return end

    # Step 2: Turn the requested calendar date into the next midnight
    day = pd.Timestamp(as_of_date)
    if pd.isna(day) or day.tz is not None or day != day.normalize():
        raise ValueError("Use a Brussels calendar date in YYYY-MM-DD format for as_of_date.")
    cutoff = day + pd.Timedelta(days=1)
    # Step 3: Check that validation has finished and the requested day is covered
    validation_end = SPLITS["validation"][1]
    if cutoff < validation_end:
        first_date = (validation_end - pd.Timedelta(days=1)).date()
        raise ValueError(f"as_of_date must be on or after {first_date}, when validation is complete.")
    if cutoff > end:
        last_date = (end - pd.Timedelta(days=1)).date()
        raise ValueError(f"as_of_date must be on or before {last_date}, the last complete day.")
    return cutoff


def build_next_purchase_examples(lines, orders, *, as_of_date=None):
    """Return chronological examples and candidates at the selected day's close."""
    # Step 1: Group concepts into baskets by customer and exact order time
    end = _prediction_cutoff(orders, as_of_date)
    events = lines.loc[
        lines["order_datetime"].lt(end), ["order_datetime", "user_id", "product_concept"]
    ].drop_duplicates()
    concept_names = sorted(events["product_concept"].dropna().unique())
    events["product_concept"] = pd.Categorical(events["product_concept"], categories=concept_names).codes
    baskets = (
        events.groupby(["order_datetime", "user_id"], sort=False)["product_concept"].agg(list)
        .reset_index().sort_values(["order_datetime", "user_id"])
    )
    # Step 2: Set up customer histories and a rolling count of completed days
    histories = defaultdict(Counter)
    last_seen = defaultdict(dict)
    daily = Counter()
    popularity = Counter()
    prior_days = deque()
    day = None
    popular = []
    examples = {split: [] for split in SPLITS}

    def complete_day(next_day):
        # Step 1: Move the finished day into the popularity counts
        if day is not None:
            prior_days.append((day, daily.copy()))
            popularity.update(daily)
        # Step 2: Remove expired days and return the most popular concepts
        while prior_days and prior_days[0][0] < next_day - POPULARITY_WINDOW:
            _, expired = prior_days.popleft()
            popularity.subtract(expired)
            for concept in expired:
                if popularity[concept] == 0:
                    del popularity[concept]
        daily.clear()
        return nsmallest(
            LIST_SIZE, popularity, key=lambda concept: (-popularity[concept], concept),
        )

    # Step 3: Build each example before adding its target basket to the history
    for timestamp, user, basket in baskets.itertuples(index=False, name=None):
        event_day = timestamp.normalize()
        if event_day != day:
            popular = complete_day(event_day)
            day = event_day
        target = [concept for concept in basket if concept >= 0]  # Missing concepts have code -1
        counts = histories[user]
        if user in last_seen and target:
            for split, (start, stop) in SPLITS.items():
                if start <= timestamp < stop:
                    examples[split].append(
                        _candidates(timestamp, counts, last_seen[user], popularity, popular, target)
                    )
                    break
        counts.update(target)
        user_seen = last_seen[user]
        user_seen.update(dict.fromkeys(target, timestamp))
        daily.update(target)

    # Step 4: Make the candidate lists used to score the requested snapshot
    popular = complete_day(end)
    current = {
        user: _candidates(end, counts, last_seen[user], popularity, popular)
        for user, counts in histories.items()
    }
    return examples, current, concept_names


def fit_next_purchase_ranker(examples):
    """Fit the ranker on the supplied training examples."""
    # Step 1: Keep examples with candidates and check that both labels occur
    eligible = [example for example in examples if len(example.concepts)]
    if not eligible:
        return None
    labels = np.concatenate([example.relevance for example in eligible])
    if labels.all() or not labels.any():
        return None
    # Step 2: Fit one logistic regression row per candidate in the training baskets
    features = np.concatenate([example.features for example in eligible])
    return LogisticRegression(max_iter=300).fit(features, labels)


def _ranked_indices(examples, model):
    """Return the top candidate indices for each basket."""
    # Step 1: Score all candidates in one batch
    counts = [len(example.concepts) for example in examples]
    if not sum(counts):
        return [np.array([], dtype=int) for _ in counts]
    features = np.concatenate([example.features for example in examples])
    scores = model.decision_function(features)
    # Step 2: Split the scores by basket and keep the five highest
    offsets = np.cumsum([0, *counts])
    return [
        np.argsort(-scores[start:end], kind="stable")[:TOP_K]
        for start, end in zip(offsets[:-1], offsets[1:])
    ]


def _evaluate(examples, model):
    """Calculate per-basket recommendation metrics for one split."""
    # Step 1: Count the target concepts, shortlist matches, and top-five matches
    targets = np.array([example.target_count for example in examples])
    coverage = np.array([example.relevance.sum() for example in examples])
    hit_counts = {
        PERSONAL: np.array([example.personal_hits for example in examples]),
        POPULAR: np.array([example.popular_hits for example in examples]),
    }
    if model is not None:
        hit_counts[RANKER] = np.array([
            example.relevance[indices].sum()
            for example, indices in zip(examples, _ranked_indices(examples, model))
        ])
    # Step 2: Average recall, hit rate, and candidate coverage across baskets
    return [
        {
            "method": method,
            "baskets": len(targets),
            "recall_at_5": (hits / targets).mean() if len(targets) else np.nan,
            "hit_rate_at_5": (hits > 0).mean() if len(targets) else np.nan,
            "candidate_coverage": (coverage / targets).mean() if len(targets) else np.nan,
        }
        for method, hits in hit_counts.items()
    ]


def compare_next_purchase_methods(examples, model):
    """Select by validation Recall@5 and report both validation and holdout metrics."""
    # Step 1: Compute the same metrics for validation and test
    rows = [
        {"split": split, **row}
        for split in ("validation", "test")
        for row in _evaluate(examples[split], model)
    ]
    evaluation = pd.DataFrame(rows)
    # Step 2: Pick the method by validation recall
    validation = evaluation[evaluation["split"].eq("validation")]
    best = validation.sort_values("recall_at_5", ascending=False, kind="stable").iloc[0]["method"]
    evaluation["selected"] = evaluation["method"].eq(best)
    return evaluation, best


def recommend_next_purchases(current, names, model, best):
    """Produce ranked concepts from the supplied customer candidates."""
    # Step 1: Get each customer's top five from the selected method
    published = []
    indices_by_user = _ranked_indices(list(current.values()), model) if best == RANKER else None
    for index, (user, example) in enumerate(current.items()):
        if best == RANKER:
            concepts = [example.concepts[i] for i in indices_by_user[index]]
        elif best == PERSONAL:
            concepts = example.personal_top
        else:
            concepts = example.popular_top
        # Step 2: Convert the concept codes back to names and number the suggestions
        published.extend(
            {"user_id": user, "rank": rank, "product_concept": names[concept], "selected_method": best}
            for rank, concept in enumerate(concepts, start=1)
        )
    return pd.DataFrame(published, columns=["user_id", "rank", "product_concept", "selected_method"])


def evaluate_next_purchase(lines, orders, *, as_of_date=None):
    """Score a Brussels calendar date using the supplied product-concept mapping.

    For a historical run, supply a mapping available at that date. Evaluation
    includes only baskets through the selected date. With no date, score the
    latest complete day and preserve the existing output columns.
    """
    # Step 1: Prepare historical examples and candidates through the cutoff
    examples, current, names = build_next_purchase_examples(lines, orders, as_of_date=as_of_date)
    if as_of_date is not None and (not examples["train"] or not examples["validation"]):
        raise ValueError("Dated recommendations require training and validation baskets.")
    # Step 2: Fit on training baskets and pick a method on validation
    model = fit_next_purchase_ranker(examples["train"])
    evaluation, best = compare_next_purchase_methods(examples, model)
    # Step 3: Return the metrics and the ranked suggestions for the selected day
    recommendations = recommend_next_purchases(current, names, model, best)
    if as_of_date is not None:
        recommendations.insert(0, "as_of_date", pd.Timestamp(as_of_date).date())
    return evaluation, recommendations
