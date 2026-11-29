# Goals of the Project. 

## 3 Main Objectives 

1. Data quality and availability
USER STORY Asthe operationslead, I want reliable figures and a record of what was on the app each day,so that I
can tell weak demand apart from missing stock.
● Find, fix, and report the data quality issues, and their effect on your results.
● Reconstruct daily product availability
● Reusable tool that can be run every day to clean data
Output: data quality report and daily availability table.

3. Daily sales forecasting
USER STORY Asthe operationslead, I want to know what willsell tomorrow at each pickup point,so that products
go where customers are.
● At which granularity are daily sales forecasts most reliable, and how do pickup points differ?
● Do hot deals lift sales, and would a better ordering than alphabetical help?
Output: daily forecast by pickup point and a conversion view.

5. Customer behaviour
USER STORY Asthe marketing lead, I want to know what each customer will buy next and who is about to leave,
so that I can send the right offer.
● Predict next purchases from purchase history.
● Segment customers, identify churn signals, and check how customers and revenue split across
pickup points.
Output: customer segments, next-purchase model and churn indicators.

## Customer segmentation, pickup analysis, and next-purchase prediction

Run the analysis notebooks from this checkout after installing `requirements.txt` in your Python environment.

- [Customer segmentation](02_customer_segmentation.ipynb) builds RFM segments from purchase history.
- [Pickup-point analysis](03_pickup_point_analysis.ipynb) shows how customers, orders, and sales are distributed across pickup points.
- [Next-purchase baseline](notebooks/05_next_purchase_prediction.ipynb) compares the baseline methods on cleaned Dagster orders.
- [Silver candidate experiments](notebooks/05_next_purchase_silver_experiments.ipynb) use the same inputs and compare additional candidate sources.

For both next-purchase notebooks, set `HHM_DAGSTER_STORAGE` to the Dagster storage directory or place both `silver_customer_orders.parquet` and `silver_product_reference.parquet` from the same run in `data/dagster_silver/`. Use the timestamp-preserving cleaner so Silver `order_datetime` includes the time of day.

Segmentation and pickup analysis share `src/customer_analysis.py`. Both next-purchase notebooks use `src/next_purchase.py`. Keep the input extracts and generated outputs in ignored local directories.

### Recommendations for a selected date

Set `as_of_date` in section 9 of the baseline notebook. For a Dagster asset, pass the partition date to the same function.

```python
from src.customer_analysis import aggregate_orders
from src.next_purchase import evaluate_next_purchase, load_silver_basket_lines

lines = load_silver_basket_lines()
orders = aggregate_orders(lines, include_pickup=False)
_, recommendations = evaluate_next_purchase(lines, orders, as_of_date="2026-08-15")
```

The recommendations include `as_of_date`, `user_id`, `rank`, `product_concept`, and `selected_method`. The date includes orders through the end of that day in Brussels. The earliest supported date is April 30, 2026, when the model's validation period ends. The latest is the last complete day in the source history. Historical runs that must reproduce what was known on a date require a Silver concept mapping available on that date.

In the Dagster repository, put the model code under `ml/` and register a daily recommendation asset under `defs/assets/ml.py`. Give it the Silver customer orders and Silver product reference as inputs, and pass the partition date as `as_of_date`. The model imports shared utilities from `src/customer_analysis.py`, so include those utilities or adapt the imports when moving the code. Return a Polars frame through the Parquet I/O manager, using `(as_of_date, user_id, rank)` as the recommendation key.

To launch recommendations from the Jobs tab, select the asset in a daily job in `defs/jobs.py`. The existing `customer_segmentation_job` uses monthly profiles. For the dashboard, consume the dated recommendation asset through `defs/assets/dashboard.py` and render it in `dashboard/customer_analysis/`. Existing customer reports before the model's start date can still show segmentation and pickup analysis.
