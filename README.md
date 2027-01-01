# Customer 30-Day Spend Forecasting (Online Retail)

Predict **how much each active customer will spend in the next 30 days**, using a leakage-free, time-aware
linear-regression pipeline on the UCI *Online Retail* dataset (541,909 transactions, Dec 2010 – Dec 2011).

![evaluation](reports/figures/evaluation.png)

## Result (held-out test: Sep–Nov 2011, 4,481 customer snapshots)

| Method | MAE (£) | RMSE (£) | R² |
|---|---|---|---|
| Predict £0 (training median) | 355 | 1,650 | −0.05 |
| Repeat previous 30 days | 434 | 1,584 | 0.03 |
| **Linear regression (6 features)** | **311** | **1,119** | **0.52** (95% CI 0.25–0.69) |

**Honest reading**
- Beats both baselines on every metric; RMSE is 32% lower than predicting £0 and MAE is 12% lower.
- The skill comes from **large accounts** (£500+ last month: R² 0.54). For light customers there is **no skill** (R² < 0).
- The model **under-predicts by about £78 per customer**: it was trained on spring/summer and tested on the autumn peak.
- Confidence interval is wide because 1% of customers generate a third of the spend.

## Approach

```
        features: only the PAST                      target: the FUTURE
 |<---- 60 days ---->|<-- 30 days -->| D |<------- 30 days ------->|
   orders_prior_60d      orders_30d        future_spend_30d
   spend_prior_60d       spend_30d
   average_order_90d, recency_days
```
- **9 rolling snapshots**, 30 days apart (targets never overlap); one row per active customer per snapshot.
- **Chronological split**: 5 train → 2 validation → 2 test snapshots. Candidates chosen on validation, refit on train+validation, test set also evaluated during the cleaning comparison.
- **Model**: ordinary linear regression on 6 features, predictions floored at £0 (`models/model.json` is just the formula).
- **Checks**: walk-forward validation, VIF, outlier sensitivity, customer-level bootstrap CIs, error slices, calibration, seasonality.

## Quick start
```bash
pip install -r requirements.txt
# download from https://archive.ics.uci.edu/dataset/352/online+retail and save as data/raw/Online_Retail.xlsx
python scripts/run_pipeline.py     # rebuilds splits, model, metrics, forecast  (~1 min)
python -m pytest -q                # 19 tests, incl. end-to-end reproduction of the numbers above
```
Optional cleaner variant (removes sales that were cancelled minutes later): `python scripts/run_pipeline.py --drop-cancelled-orders`

## Project structure
```
.
├── data/
│   ├── raw/Online_Retail.xlsx          source data (git-ignored)
│   ├── interim/                        cleaned tables from notebook 02 (generated)
│   ├── processed/                      engineered tables from notebook 03 (generated)
│   └── splits/                         train / validation / test snapshot tables (tracked, small)
├── notebooks/
│   ├── 01_Data_Understanding           ┐
│   ├── 02_Data_Cleaning                │ data work + business analytics
│   ├── 03_Feature_Engineering          │ (descriptive)
│   ├── 04_Exploratory_Data_Analysis    │
│   ├── 05_Business_Analytics           ┘
│   ├── 06_Snapshot_Dataset             ┐ build the prediction problem, no leakage
│   ├── 07_Baselines_and_Linear_Regression │ baselines + first models (validation)
│   ├── 08_Model_Selection_and_Robustness  │ walk-forward CV, Ridge/Huber, outliers, data issue
│   └── 09_Final_Evaluation_and_Diagnostics┘ test set, CIs, slices, calibration, limitations
├── src/retail_spend/                   tested library: config, data, features, models, evaluate, pipeline
├── scripts/run_pipeline.py             one command → every artifact
├── scripts/build_notebooks.py          regenerates notebooks 06–09
├── tests/                              leakage, cleaning, model and end-to-end tests
├── models/                             model.json (formula) + model.joblib
├── reports/                            metrics, error slices, CIs, predictions, forecast, figures/
└── docs/                               DATA_DICTIONARY.md
```
Run order: notebooks **01 → 09** (notebooks 06–09 only need `data/raw`, because they use `src/`). `make help` lists shortcuts.

## Limitations
1. One year of data: the seasonal cycle is seen once and there is no calendar feature.
2. Revenue is concentrated in a few wholesale customers, so R² is noisy (see CI).
3. 60–70% of rows have £0 target; a single linear model cannot say "won't return".
4. No skill on light customers; best used to rank and size large accounts.
5. `reports/forecast_2011-12-09.csv` extrapolates into the Christmas shutdown and is **not validated**: use as a ranking.
6. By default, sales cancelled minutes later still count as spend (option provided to remove them).

## Next steps
1. Add month / days-to-Christmas features. 2. Two-stage model: P(buys again) × expected amount.
3. Log-target or Huber loss. 4. Make `--drop-cancelled-orders` the default.
5. Compare with gradient boosting to justify the linear choice.

