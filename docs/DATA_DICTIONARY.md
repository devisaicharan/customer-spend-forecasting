# Data dictionary

## Raw: `data/raw/Online_Retail.xlsx` (UCI Online Retail)
541,909 transaction lines, 2010-12-01 → 2011-12-09, a UK-based online gift retailer (many wholesale customers).

| Column | Meaning |
|---|---|
| InvoiceNo | order id; starts with `C` for a cancellation |
| StockCode / Description | product |
| Quantity | units (negative on cancellations) |
| InvoiceDate | timestamp |
| UnitPrice | GBP per unit |
| CustomerID | customer (missing on 25% of lines) |
| Country | customer country |

## Modelling tables: `data/splits/{train,validation,test}.csv`
One row per **(customer, as-of date)**. Customers appear only if they ordered in the 90 days before the as-of date.

| Column | Window | Meaning |
|---|---|---|
| `as_of` | – | snapshot date (features use data **strictly before** it) |
| `customer_id` | – | customer |
| `recency_days` | all history ≤ 90d | days since the last order |
| `orders_30d` | [as_of−30d, as_of) | number of orders |
| `spend_30d` | [as_of−30d, as_of) | GBP spent |
| `orders_prior_60d` | [as_of−90d, as_of−30d) | number of orders |
| `spend_prior_60d` | [as_of−90d, as_of−30d) | GBP spent |
| `average_order_90d` | [as_of−90d, as_of) | mean order value |
| **`future_spend_30d`** | **[as_of, as_of+30d)** | **TARGET: GBP spent in the next 30 days (0 if no order)** |

| Split | As-of dates | Rows |
|---|---|---|
| train | 2011-03-01 … 2011-06-29 (5) | 9,302 |
| validation | 2011-07-29, 2011-08-28 | 3,941 |
| test | 2011-09-27, 2011-10-27 | 4,481 |

## Outputs
| File | Content |
|---|---|
| `models/model.json` | the final model as a formula: intercept + 6 weights, prediction floor £0 |
| `models/model.joblib` | the same model as a scikit-learn object |
| `reports/metrics.csv` | validation + test metrics for every method |
| `reports/error_slices.csv` | test errors by last-month spend band and by snapshot |
| `reports/test_confidence_intervals.csv` | customer-bootstrap 95% CIs |
| `reports/calibration_by_quintile.csv` | mean predicted vs actual by prediction quintile |
| `reports/test_predictions.csv` | every test row with each method's prediction |
| `reports/forecast_2011-12-09.csv` | indicative next-30-day spend for active customers (not validated, see README) |
| `reports/data_audit.json` | cleaning counts and split sizes |
