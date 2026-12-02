# WS3 — Daily Sales Forecasting: Experimental Results

## 1. Objective

Forecast daily ordered quantities at each pickup point to support operational planning and reduce the risk of unsold food.

The target is the sum of `quantity_ordered` per pickup point and day. It measures ordered quantities, not confirmed fulfilled sales or food waste directly.

## 2. Dataset and evaluation design

- Pickup points: 25 retained in the forecasting panel.
- Calendar period: 1 June 2024 – 31 August 2026.
- Calendar length: 822 days per pickup point.
- Observed evaluation targets: 13,853 across 24 pickup points.
- Evaluation: eight rolling three-month windows from September 2024 to August 2026.
- Forecast horizon: one day ahead.

Missing pickup-point dates are retained as unobserved. They are not automatically interpreted as zero demand.

Models use information available before each forecast. Earlier observed quantities can be used for subsequent one-day-ahead predictions.

Performance is measured using:
- WAPE: total absolute error divided by total actual quantity.
- MAE: mean absolute error.
- RMSE: root mean squared error.
- Bias: mean signed forecast error.

## 3. Main model comparison

The initial all-25 evaluation produced the following results:

| Model | WAPE |
|---|---:|
| Seasonal naive | 21.85% |
| Weekday average (4) | 18.60% |
| Original global ML | 17.84% |
| Normalized global ML | 18.66% |
| Poisson global ML | 17.86% |
| Hybrid | 18.01% |

The original global ML model achieved the lowest WAPE in this evaluation, improving on the weekday-average baseline by 0.76 percentage points.

Its forecast coverage was 13,668 of 13,853 observed evaluation targets (98.66%).

These figures belong to the original model comparison and should not be mixed with the stricter common-row comparison below.

## 4. Baseline tuning and fair ML comparison

We tested weekday averages based on the 2, 4, 6, 8 and 12 most recent observed quantities for the same weekday.

On the common evaluation sample of 11,299 rows:

| Method | WAPE |
|---|---:|
| Weekday average (2) | 19.16% |
| Weekday average (4) | 18.25% |
| Weekday average (6) | 18.10% |
| Weekday average (8) | 18.06% |
| Weekday average (12) | 18.28% |
| Global ML | **17.41%** |

The global ML model improved WAPE by:
- 0.84 percentage points against weekday average (4).
- 0.64 percentage points against weekday average (8).

The global ML model performed better than weekday average (4) on 22 of 23 pickup points represented in this common sample.

The eight-observation baseline had the best WAPE among the tested baseline windows, but its improvement over the four-observation baseline was small. Its selection was also based on the same rolling evaluation windows, so the result should be treated as experimental rather than definitive.

The common-row comparison is stricter than the original ML evaluation because all methods are assessed on exactly the same targets.

## 5. Additional time-series benchmarks

### STL decomposition

STL decomposition combined with an ARIMA forecasting step was tested using uninterrupted observed history.

Results on the 11,960 common forecast rows:

| Method | WAPE |
|---|---:|
| Seasonal naive | 21.64% |
| Weekday average (4) | 18.38% |
| STL-ARIMA | 23.07% |

STL-ARIMA did not outperform the weekday-average baseline in any of the eight evaluation windows. It was not selected.

### SARIMA

SARIMA was evaluated using the same uninterrupted-history approach.

| Method | WAPE |
|---|---:|
| Seasonal naive | 21.64% |
| Weekday average (4) | 18.38% |
| SARIMA | 19.55% |

SARIMA improved on seasonal naive and outperformed weekday average (4) in one of the eight evaluation windows. However, its overall WAPE remained higher than the baseline (19.55% versus 18.38%), so it was not selected.

These experiments demonstrate that more complex statistical time-series models do not necessarily improve forecasting performance on this dataset.

## 6. Prediction uncertainty

Prediction intervals were estimated from historical absolute forecast errors pooled across pickup points. We evaluated a fixed historical margin and rolling calibration windows on a holdout period from 1 March to 31 August 2026.

The calibration data contained 7,934 earlier forecast observations. The holdout contained 3,365 observations.

| Calibration method | Empirical coverage | Average margin |
|---|---:|---:|
| Fixed historical margin | 86.27% | ±355.7 items |
| Rolling 3 months | 90.25% | ±398.0 items |
| Rolling 6 months | **90.40%** | ±397.1 items |
| Rolling 12 months | 88.59% | ±376.1 items |

Six-month rolling calibration achieved the highest overall empirical coverage.

However, coverage varied across months and pickup points:
- June 2026 coverage was 87.55% for the six-month method.
- Only 12 of the 20 pickup points with holdout predictions achieved at least 90% coverage using this shared pooled margin. Point-level coverage varied, so this does not establish 90% coverage for every pickup point.

Therefore, these intervals are experimental uncertainty estimates, not guaranteed 90% prediction intervals. They have not been integrated into the production pipeline.

## 7. Category forecasting extension

We also evaluated daily forecasts for eight core product categories across the 25 pickup points.

The category panel contains 135,480 rows, representing 16,935 observed pickup-point days multiplied by eight categories. Missing categories on an otherwise observed pickup-point day are treated as zero; missing pickup-point days remain unobserved.

On the common evaluation sample of 109,352 rows:

| Method | WAPE |
|---|---:|
| Seasonal naive | 34.35% |
| Weekday average (4) | 28.85% |
| Category global ML | **27.01%** |
| Adaptive hybrid | 27.17% |

The category global ML model outperformed the weekday-average baseline across all eight evaluation windows and all eight categories. It achieved lower WAPE on 173 of the 192 pickup-point/category series.

The fallback hybrid achieved the same 27.01% WAPE as category global ML on the 109,352-row common evaluation sample. It also produced 24 additional forecasts by using the weekday-average baseline where ML predictions were unavailable. These 24 rows are excluded from the common-sample WAPE comparison; they extend forecast coverage rather than demonstrate an accuracy improvement.

These results support category-level forecasting as a useful extension. However, the forecasts cover only eight core categories, and independently modelled category and pickup-point totals do not necessarily reconcile.

## 8. Model selection and operational approach

The global ML model is the strongest candidate in the fair common-row comparison.

The Dagster implementation uses a hybrid forecasting approach:
- Global ML predictions are used where available.
- The weekday-average baseline provides a fallback when ML predictions are unavailable or history is insufficient.

This preserves broad forecast coverage while using the stronger ML model where possible.

The historical Dagster forecast snapshot evaluated for 1 September 2026 uses information through 31 August 2026. It is not a live forecast for the current date.

## 9. Limitations

- Ordered quantity is not the same as fulfilled or collected sales.
- The target is not a direct measurement of food waste.
- Missing pickup-point dates must not be interpreted as zero demand.
- Pickup-point activity and data coverage vary over time.
- Some pickup points have limited or intermittent observed history.
- The fair ML-versus-baseline comparison covers 11,299 rows, not every observed evaluation target.
- Prediction interval coverage is uneven across months and pickup points.
- The category forecasting extension covers eight core product categories, not every product category.
- Independently modelled pickup-point and category totals do not necessarily reconcile.
- The source data ends on 31 August 2026, so forecasts based on this dataset are historical.

## 10. Pickup-point reliability and heterogeneity

Network-level accuracy hides meaningful differences between pickup points. We therefore assessed the original global ML predictions separately for each location, combining forecast accuracy and forecast coverage.

### Reliability classification

The classification uses the following analytical thresholds:

- **Data / model risk:** global ML WAPE >= 30% or forecast coverage < 95%.
- **Monitor:** global ML WAPE >= 19% among points not already classified as data / model risk.
- **Reliable:** all remaining evaluable points.

These are project-specific monitoring thresholds, not universal industry standards. The classification covers 24 evaluable pickup points. One of the 25 panel locations had no eligible forecasts in this backtest and is therefore not classified.

| Reliability group | Pickup points | Forecasts | Mean point WAPE | Median point WAPE | Mean coverage |
|---|---:|---:|---:|---:|---:|
| Reliable | 12 | 8,739 | 16.95% | 16.82% | 99.91% |
| Monitor | 8 | 3,702 | 21.81% | 21.34% | 98.18% |
| Data / model risk | 4 | 1,227 | 61.83% | 24.20% | 90.49% |

### Equal-weighted and sales-weighted performance

Mean point-level WAPE gives each pickup point equal weight. Pooled WAPE instead aggregates absolute errors and actual quantities across all forecasts in a group:

| Reliability group | Actual quantity | Mean point WAPE | Pooled WAPE | Pooled bias |
|---|---:|---:|---:|---:|
| Reliable | 9,243,038 | 16.95% | 16.89% | -1.44% |
| Monitor | 2,437,504 | 21.81% | 20.99% | +0.78% |
| Data / model risk | 829,723 | 61.83% | 19.11% | -0.80% |

The difference between mean point-level and pooled WAPE is particularly large for the data / model risk group. Its mean point-level WAPE is 61.83%, while its pooled WAPE is 19.11%. This reflects substantial variation between locations and the influence of one extreme low-volume outlier. The pooled result must not be interpreted as evidence that every location in this group is reliable.

### Consistency across pickup points and evaluation windows

To assess whether the global ML advantage is consistent across locations and
time periods, we compared global ML and weekday average (4) separately for
each pickup-point/evaluation-window combination. We retained comparisons
with at least 95% forecast coverage and valid WAPE values for both methods.
This produced 154 valid comparisons.

| Outcome | Comparisons | Share |
|---|---:|---:|
| Global ML lower WAPE | 106 | 68.83% |
| Weekday average (4) lower WAPE | 47 | 30.52% |
| Effectively tied | 1 | 0.65% |

The comparison therefore favours global ML in approximately 69% of valid
pickup-point/window combinations. This complements the pooled network-level
WAPE result: the model advantage is not explained only by a small number of
high-volume pickup points.

The advantage is not uniform across time. Global ML won more comparisons in
seven of the eight evaluation windows. The exception was December 2024–
February 2025, when weekday average (4) won 16 comparisons, global ML won
two, and one was effectively tied.

The median WAPE improvement (weekday baseline WAPE minus global ML WAPE)
was positive in seven of the eight windows, but negative in December 2024–
February 2025 (-0.82 percentage points). A few extreme location-level errors
also affect the mean improvement, so the median and win counts provide useful
complementary summaries.

Performance consistency also varies by location. Among points with eight
valid windows, global ML won seven at `f8aa98ac894848ac`,
`18a21561ec87a9b3`, and `78a2806cc9346b6e`. In contrast, it won none of
the eight valid comparisons at `b73fc63876e68b0b`. Several other points
have only one to three valid windows, so their apparent win rates should
not be interpreted as stable evidence.

The 95% coverage threshold is a project-specific comparison filter, not a
general statistical standard. It excludes poorly covered point/window
combinations from this consistency analysis; it does not change the original
network-level model comparison or the reliability classification above.

### Exceptional pickup point

Pickup point `b73fc63876e68b0b` has 394 forecasts, 4,610 actual units, 182.43% WAPE, and +148.26% bias. Its observed source-data coverage is unusually sparse and deteriorates over time, with a particularly pronounced weekend gap.

The source extract contains order dates and product-level quantities, but no opening-hours, closure, or explicit zero-sales records. Consequently, missing dates cannot be distinguished reliably between closure, no recorded orders, and incomplete source data. The location should be treated as a data-quality and model-risk case rather than silently interpreted as zero demand or excluded from the network.

The outlier accounts for 2.88% of forecasts, 0.04% of actual quantity, and 0.38% of total absolute forecast error. Network WAPE is 17.84% across all evaluated points and 17.78% when this location is excluded. Thus, the outlier is operationally important locally but has little effect on the aggregate network metric.

### Operational interpretation

- Retain the global ML model as the network-wide forecasting approach; it remains stronger than the weekday-average baseline in the fair common-row comparison.
- Monitor pickup points individually rather than relying only on a network-wide score.
- Review low-coverage locations before interpreting their measured accuracy as representative.
- Investigate the exceptional location's operating schedule and source-data completeness with the business or data owner before changing its forecasting method.
- Do not apply a network-wide fallback solely to address this one location. Any location-specific fallback should be evaluated on a later, untouched period before production adoption.

These reliability results use the original global ML prediction sample of 13,668 forecasts. They should be kept distinct from the separate 11,299-row common-sample comparison used for baseline tuning.


## 11. Promotion impact and product ordering

### 11.1 Hot-deal impact: data availability and limitations

The business question asks whether hot deals lift sales. The available order-line extract
contains transaction date, pickup point, SKU, EAN, quantity ordered, recorded `new_price`,
and `n_orders`. It does not contain an explicit promotion flag, regular/reference price,
discount amount, or promotion campaign identifier.

The clean product reference contains 63,998 unique EANs and product/category attributes,
including product concept, category, bio status, and unit information. It contains no
price, discount, promotion, or deal fields.

A descriptive price audit found:

- 4,768,673 order lines across 25 pickup points, from 2024-01-02 to 2026-08-31.
- 130,037 of 1,304,334 SKU–EAN pairs (approximately 9.97%) had more than one
  recorded price.
- At EAN–pickup-point level, 240,892 of 574,843 pairs (41.91%) had more than one
  observed price.
- Across consecutive *observed records* for an EAN–pickup-point pair, there were
  789,239 price decreases, 797,978 increases, and 2,308,262 unchanged prices.
  The average relative decrease among decreases was 13.56%.
- There were 239 zero-price lines (0.005% of all lines), covering 35 EANs and
  1,462 ordered units.

These figures demonstrate price variation, not promotion activity. Consecutive observed
records may be separated by multiple calendar days. A change in recorded price may
reflect a regular price change, product/pack variation, data quality issue, or a genuine
discount. The available data does not distinguish these explanations.

The separate product-snapshot extract provides additional descriptive evidence.
It contains 2,977,828 SKU-day rows covering 63,997 EANs and 240 branches. It records
old and new prices, units sold, and starting-of-day stock. All 63,997 snapshot EANs
matched the cleaned product reference, although 2,733 products had imputed categories
and 726 had category conflicts. These quality flags should be retained in any
category-level interpretation.

A within-product, within-branch comparison was used to reduce the confounding effect
of comparing inherently different products. Of 224,994 observed product–branch pairs,
144,496 had multiple observation days, and 57,559 pairs (25.6% of all pairs) showed
more than one discount level. For each comparable pair, observed days were divided into higher-discount
and lower-or-equal-discount groups using that pair's median discount level.
We calculated the difference between the groups' mean daily sell-through
(higher-discount minus lower/equal-discount) separately for each pair.
This produced 66,210 comparable pairs. Across
these pairs, the mean difference was +0.88 percentage points, but the median
difference was 0.00 points. The interquartile range was -8.37 to +11.67 points.

Requiring at least two observed days in each discount group reduced the sample to
39,133 pairs. The mean difference fell to +0.58 percentage points, the median
remained 0.00 points, and the interquartile range was -9.12 to +10.20 points.
In this stricter sample, 17,619 pairs had higher sell-through on higher-discount
days, 16,348 had lower sell-through, and 5,166 were tied.

These comparisons give each product–branch pair equal weight, but they remain
observational. Discount decisions may coincide with product ageing, expiry, stock
replenishment, demand changes, or timing. Sell-through is also a proxy based on
recorded starting stock and units sold, not a directly observed customer conversion
rate.

**Conclusion:** the available data show a small positive average association between
deeper discounts and sell-through within product–branch pairs, but no consistent
improvement across pairs. The median difference is zero, and the middle half of
pair-level differences spans both substantial negative and positive values. The
analysis therefore does not establish that hot deals cause additional sales or
identify a reliable promotion uplift.

To evaluate this question in a future analysis, collect a promotion identifier and
mechanics, the regular/reference price, discounted price, promotion start/end dates,
eligible products and pickup points, and stock/availability information. A controlled
or carefully matched comparison should account for product, pickup point, weekday,
seasonality, and availability.

### 11.2 Product ordering and conversion

The available data consists of completed order lines. It does not record product
impressions, displayed position, product views, clicks, add-to-cart events, checkout
events, or the sorting/ranking algorithm shown to each user.

Consequently, conversion rates cannot be calculated, and alphabetical ordering cannot
be compared empirically with popularity-based, category-based, or personalised ranking.
Ordered quantity is a measure of realised sales, not a conversion rate: the denominator
of users or product exposures is unavailable.

**Conclusion:** the current data cannot establish whether a different product ordering
would improve conversion or sales. This is a telemetry limitation, not evidence that
alphabetical ordering is effective or ineffective.

A future product-ranking experiment should log, at minimum, anonymised session/user
identifier, timestamp, product identifier, displayed position, ranking strategy or
experiment variant, impression, click, add-to-cart, purchase, and available stock.
An A/B test can then compare click-through rate, add-to-cart rate, purchase conversion,
revenue, and unsold-product outcomes, with consistent exposure and availability
definitions.

### 11.3 Implications for the WS3 deliverable

The current WS3 evidence supports daily sales forecasting at pickup-point and category
granularity, comparison of forecast reliability across pickup points, and operational
recommendations based on forecast coverage and error.

The hot-deal and product-ordering questions should be reported as **not answerable
with the supplied data**. They should not be answered using unverified price changes
or order quantities as substitutes for promotion assignment or customer exposure.
The recommended next step is to request the missing promotion and app-interaction
telemetry from the business/data owner.

## 12. Product-level forecasting feasibility

We investigated whether daily forecasting could be extended from pickup-point
and category totals to individual products. The source data contains both SKU
and EAN identifiers, but product-level observations are highly intermittent.

### SKU-level activity

Across the 24 pickup points and the period 1 June 2024 to 31 August 2026,
the data contains 1,126,202 distinct SKU identifiers and 2,983,600
pickup-point/SKU series.

- Median activity was only 1 day per pickup-point/SKU series.
- 4,451 series had at least 28 active days.
- Only 319 had at least 60 active days.

This makes broad SKU-level forecasting impractical with the available
observations.

### EAN-level activity and persistence

EAN provides a more consolidated product identifier in this dataset:
54,032 distinct EANs form 524,740 pickup-point/EAN series.

- Median activity was 2 days per pickup-point/EAN series.
- 32,769 series had at least 28 active days.
- 9,612 had at least 60 active days.

EANs can map to multiple SKU identifiers, so SKU and EAN should not be treated
as interchangeable.

We also checked whether recurring EANs persisted into a later period. Of the
16,127 pickup-point/EAN series with at least 28 active days between June 2024
and November 2025, 12,463 (77.3%) appeared at least once between December
2025 and August 2026. A total of 5,226 had at least 28 active days in that
later period.

This indicates that a subset of products recurs over time, but it does not
establish forecasting accuracy.

### Business and data implications

The source records ordered products, not the complete daily assortment or
product availability at each pickup point. A missing product observation
could therefore mean that the product was not offered or available, rather
than that it was available and received zero orders.

Without assortment and availability records, we cannot construct reliable
daily zero-demand targets or fairly evaluate product-level demand forecasts.
The persistence analysis is a feasibility check, not an EAN-level model
benchmark.

**Conclusion:** retain pickup-point forecasts as the primary output and
category forecasts as the more detailed operational breakdown. Do not add
SKU/EAN forecasts to the dashboard based on the current data alone. Revisit
product-level forecasting if daily assortment and availability data become
available.

## 13. Model improvement experiments

### Hyperparameter tuning

We evaluated eight Global ML configurations using September 2024 to
February 2026 for validation and March to August 2026 as a holdout period.
The selected configuration used a lower learning rate (0.03) and 250
iterations.

On the holdout, WAPE improved only marginally from 16.15% with the original
configuration to 16.13% with the selected configuration. The weekday-average
baseline achieved 17.46%. Given the negligible improvement, we retained the
original model parameters for the production pipeline.

### Feature ablation

Removing recent-demand features increased validation WAPE from 18.70% to
20.03%, the largest deterioration among the tested feature groups. Removing
same-weekday history increased WAPE to 18.91%. Removing pickup-point identity
or observation-gap features had little effect, while removing calendar
features slightly improved pooled WAPE.

These results suggest that recent demand history is the most useful feature
group, with same-weekday history providing additional value. This experiment
uses the same validation period as hyperparameter selection, so the findings
are exploratory rather than an independent final test.

### Robust Global ML

A separate robust-model experiment achieved 17.81% WAPE across 13,668
forecasts, compared with 18.60% for the weekday-average baseline and 21.85%
for seasonal naive. This is a separate model variant and does not replace
the original production-model result reported earlier.

## 14. Reproducibility

The main experiment scripts are in `exploration/`, and their outputs are
stored under `results/`. Run commands from the repository root.

### Environment and data

Install dependencies:

    python -m pip install -r requirements-ws3.txt

Build the all-25 daily forecasting panel:

    python exploration/build_daily_forecasting_panel_all25.py

Path configuration is described in `readme.md`. The panel builder and core
Global ML, normalized, Poisson and hybrid evaluators support the documented
environment variables. Several later exploratory scripts still use
hard-coded paths under `~/Downloads`.

### Core forecasting comparisons

Run the original Global ML evaluation:

    python exploration/evaluate_global_ml_forecasting_all25.py

Run the tuned weekday-baseline experiment and compare it with Global ML:

    python exploration/tune_weekday_baseline_all25.py
    python exploration/compare_tuned_baselines_vs_ml_all25.py

Run the independent statistical benchmarks:

    python exploration/evaluate_stl_forecasting_all25.py
    python exploration/evaluate_sarima_forecasting_all25.py

Run the prediction-interval experiment after generating the comparison
predictions:

    python exploration/evaluate_prediction_intervals_all25.py

### Additional model experiments

Hyperparameter tuning:

    python exploration/tune_global_ml_hyperparameters_all25.py

Outputs: `results/hyperparameter_tuning_all25/`.

Feature ablation:

    python exploration/ablate_global_ml_features_all25.py

Outputs: `results/feature_ablation_all25/`.

Robust Global ML evaluation:

    python exploration/evaluate_robust_global_ml_forecasting_all25.py

Outputs: `results/robust_all25/`. This evaluates a separate robust model
variant; it is not the same as the report's calculation of network WAPE
after excluding the exceptional pickup point.

### Pickup-point diagnostic

The focused diagnostic for the exceptional pickup point can be run with:

    python exploration/diagnose_b73_february.py

It prints training-period and February comparisons for the exceptional
location and a comparison location. It does not write a dedicated results
file.

### Reproducibility limitations

The demand-segmentation analysis and the network-level outlier-exclusion
sensitivity calculation are reported as exploratory analyses, but are not
currently packaged as standalone reproduction scripts. Their reported
findings should therefore be treated as documented analytical results,
not as outputs that can be regenerated by running one command.

The product-level SKU/EAN work is a data-feasibility audit, not a trained
forecasting benchmark. Its counts and persistence analysis are documented
in Section 12; product availability data is not present in the source.
