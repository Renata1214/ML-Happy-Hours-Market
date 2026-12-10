import gc
import json
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.preprocessing import normalize


NOTEBOOK = Path(__file__).resolve().parents[1] / "src/ml_happy_hours_market/substitution_test_1.ipynb"


def run_cell(cell_id, namespace):
    notebook = json.loads(NOTEBOOK.read_text())
    cell = next(cell for cell in notebook["cells"] if cell["id"] == cell_id)
    exec(compile("".join(cell["source"]), cell_id, "exec"), namespace)


class SubstitutionNotebookTests(unittest.TestCase):
    def test_context_candidates_apply_taxonomy_price_and_self_filters(self):
        products = ["A", "B", "context", "expensive", "other_category", "isolated"]
        valid = pl.DataFrame({
            "ean_code": products,
            "product_name": products,
            "main_category": ["food", "food", "context", "food", "other", "other"],
            "product_concept": ["same", "same", None, None, None, None],
            "median_price": [2.0, 3.0, 1.0, 20.0, 2.0, 2.0],
            "unit_weight_price": [None] * 6,
        }, schema_overrides={"unit_weight_price": pl.Float64})
        baskets = pl.DataFrame({
            "order_id": ["1", "1", "2", "2", "3", "3", "4", "4", "5"],
            "ean_code": ["A", "context", "B", "context", "expensive", "context", "other_category", "context", "isolated"],
        })
        namespace = {
            "pl": pl, "np": np, "sparse": sparse, "normalize": normalize, "gc": gc,
            "baskets": baskets, "valid_eans": valid,
            "prod_ref": valid.select("ean_code").with_columns(pl.lit("same_unit").alias("unit_for_ml")),
        }
        run_cell("7703180d", namespace)
        pairs = set(namespace["candidates"].select(["ean_a", "ean_b"]).iter_rows())
        self.assertIn(("A", "B"), pairs)
        self.assertIn(("B", "A"), pairs)
        self.assertNotIn(("A", "expensive"), pairs)
        self.assertNotIn(("A", "other_category"), pairs)
        self.assertFalse(any(a == b for a, b in pairs))
        self.assertFalse(any("isolated" in pair for pair in pairs))

    def test_spillover_uses_substitute_sales_at_the_same_branch(self):
        basket_rows, stock_rows = [], []
        for day in range(9):
            current = date(2026, 1, 1) + timedelta(days=day)
            for branch in ["north", "south"]:
                for ean in ["A", "B"]:
                    is_oos = day == 6 and branch == "north" and ean == "A"
                    # The last missing snapshot must not become a stockout.
                    missing = day == 8 and branch == "north" and ean == "A"
                    if not missing:
                        stock_rows.append({
                            "shop_branch": branch, "ean_code": ean, "snap_date": current,
                            "start_qty": 0.0 if is_oos else 100.0,
                            "end_qty": 0.0 if is_oos else 50.0,
                            "is_full_oos": is_oos, "is_intraday_oos": False,
                        })
                    if is_oos or missing:
                        continue
                    units = 100.0 if branch == "south" and ean == "B" else 2.0
                    if day == 6 and branch == "north" and ean == "B":
                        units = 10.0
                    for order in range(5):
                        basket_rows.append({
                            "shop_branch": branch, "ean_code": ean, "order_date": current,
                            "order_id": f"{branch}-{day}-{order}",
                            "qty": units / 5, "had_markdown": False,
                        })
        baskets = pl.DataFrame(basket_rows)
        namespace = {
            "pl": pl, "baskets": baskets, "baskets_valid": baskets,
            "daily_stock": pl.DataFrame(stock_rows),
            "candidates": pl.DataFrame({"ean_a": ["A"], "ean_b": ["B"]}),
        }
        run_cell("f867d863", namespace)
        events = namespace["true_oos_events"]
        self.assertEqual(events.height, 1)
        self.assertEqual(events["shop_branch"].item(), "north")
        spillover = namespace["oos_spillover"]
        self.assertEqual(spillover["oos_obs_days"].item(), 1)
        self.assertAlmostEqual(spillover["avg_oos_spillover_units"].item(), 8.0)
        self.assertAlmostEqual(spillover["oos_sales_ratio_b"].item(), 5.0)


if __name__ == "__main__":
    unittest.main()
