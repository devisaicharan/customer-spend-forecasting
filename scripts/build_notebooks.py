"""Generates notebooks 06-09 (kept as a script so the notebooks are easy to regenerate/diff).

    python scripts/build_notebooks.py        # writes notebooks/06_... to 09_...
    jupyter nbconvert --to notebook --execute --inplace notebooks/0[6-9]_*.ipynb
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = '''
import sys, pathlib
ROOT = pathlib.Path.cwd().resolve().parent          # notebooks/ -> project root
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from retail_spend import config, data, features, models, evaluate

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25})
FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
F, T = config.FEATURES, config.TARGET
'''


def make(cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.cells = [nbf.v4.new_markdown_cell(s.strip("\n")) if k == "md" else nbf.v4.new_code_cell(s.strip("\n"))
                for k, s in cells]
    return nb


# =====================================================================================
nb06 = make([
("md", """
# 06 — Snapshot Dataset: from transactions to a prediction problem

**Business question:** *Given what we know about a customer today, how much will they spend in the next 30 days?*

Notebooks 01–05 explored and described the data. From here on we **predict**. The hardest part of ML is not the model, it is
defining the problem so that it is honest. This notebook does that.

### The snapshot idea
Pick a date **D** (the *as-of date*). For every customer who bought in the last 90 days:

```
        features: only the PAST                      target: the FUTURE
 |<---- 60 days ---->|<-- 30 days -->| D |<------- 30 days ------->|
   orders_prior_60d      orders_30d        future_spend_30d
```

We repeat this at 9 dates, 30 days apart. Each (customer, date) is one row. Why this design?

| Design choice | Reason |
|---|---|
| features use only data **before** D | otherwise the model "sees the future" (**data leakage**) and results are fake |
| snapshots every **30 days** = the horizon | target windows never overlap, so rows are not double-counting the same spending |
| **chronological** train → validation → test | in real life we always predict forward in time, so we must evaluate that way |
| only customers active in the last 90 days | a first-time or long-lost customer is a different problem |

**Output of this notebook:** `data/splits/{train,validation,test}.csv`
"""),
("code", SETUP),
("md", """
## 1. Load and clean the raw lines
The cleaning code lives in `src/retail_spend/data.py` (so it is tested and reused). It applies, **in this order**:
1. drop lines with no customer id → we cannot follow an anonymous customer through time
2. drop cancellations (invoice starts with `C`) and non-positive quantities
3. drop non-positive prices
4. drop exact duplicate lines

> Notebook 02 kept customer-less sales for company-level sales analysis. For *customer* forecasting we must drop them.
"""),
("code", """
raw = data.load_raw()          # ~35 s: reading the Excel file is slow
print(raw.shape)
raw.head(3)
"""),
("code", """
lines, audit = data.clean(raw)
pd.Series(audit, name="lines").to_frame()
"""),
("md", """
The counts add up: `raw = missing_customer + cancellations + bad_price + duplicates + retained`. We keep **392,692 lines** from **4,338 customers**.

## 2. Lines → orders
A customer's spending is naturally measured per **order** (invoice), not per line item. One row per `(customer, invoice)`:
"""),
("code", """
orders = features.build_orders(lines)
print(orders.shape)
orders.head()
"""),
("md", """
## 3. Build one snapshot *by hand* (so you understand it)
Take customer **12352** at **2011-09-27**. We compute the six features and the target with plain pandas, then check that
the tested library function gives exactly the same answer.
"""),
("code", """
AS_OF = pd.Timestamp("2011-09-27"); CUSTOMER = 12352
c = orders[orders["customer_id"] == CUSTOMER].sort_values("invoice_date")
c[(c["invoice_date"] > AS_OF - pd.Timedelta(days=120)) & (c["invoice_date"] < AS_OF + pd.Timedelta(days=45))]
"""),
("code", """
d30, d90, end = AS_OF - pd.Timedelta(days=30), AS_OF - pd.Timedelta(days=90), AS_OF + pd.Timedelta(days=30)

past   = c[(c["invoice_date"] >= d90) & (c["invoice_date"] <  AS_OF)]   # strictly BEFORE the as-of date
recent = past[past["invoice_date"] >= d30]
prior  = past[past["invoice_date"] <  d30]
future = c[(c["invoice_date"] >= AS_OF) & (c["invoice_date"] < end)]

by_hand = {
    "recency_days":      (AS_OF - past["day"].max()).days,
    "orders_30d":        len(recent),
    "spend_30d":         round(recent["revenue"].sum(), 2),
    "orders_prior_60d":  len(prior),
    "spend_prior_60d":   round(prior["revenue"].sum(), 2),
    "average_order_90d": round(past["revenue"].mean(), 2),
    "future_spend_30d":  round(future["revenue"].sum(), 2),
}
lib = features.build_snapshot(orders, AS_OF).set_index("customer_id").loc[CUSTOMER]

pd.DataFrame({"by hand": by_hand, "library": lib[list(by_hand)]})
"""),
("code", """
for k, v in by_hand.items():
    assert abs(float(lib[k]) - v) < 1e-9, k
print("By-hand calculation == library function")
"""),
("md", """
## 4. Choose the snapshot dates and split chronologically
- The first snapshot needs 90 days of history → data starts 2010-12-01, so the first date is **2011-03-01**.
- The last snapshot needs its full 30-day label window inside the data (the last invoice day is partial and excluded from labels).
- First 5 snapshots → **train**, next 2 → **validation** (choose between models), last 2 → **test** (final evaluation).
"""),
("code", """
dates = features.snapshot_dates(lines["invoice_date"].min(), raw["invoice_date"].max())
split = features.split_dates(dates)
for k, v in split.items():
    print(f"{k:10s}", [d.date().isoformat() for d in v])
"""),
("code", """
colors = {"train": "#4c78a8", "validation": "#f58518", "test": "#54a24b"}
fig, ax = plt.subplots(figsize=(11, 4.2))
y = 0
for name, ds in split.items():
    for d in ds:
        ax.barh(y, 90, left=d - pd.Timedelta(days=90), color="lightgray", edgecolor="white")
        ax.barh(y, 30, left=d, color=colors[name], edgecolor="white", label=name)
        y += 1
ax.set_yticks(range(len(dates)), [d.date().isoformat() for d in dates])
ax.invert_yaxis(); ax.set_xlabel("calendar date")
h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h))
ax.legend(u.values(), [f"{k} target window" for k in u], loc="upper right")
ax.set_title("Each row = a snapshot. Grey = 90-day feature window, colour = 30-day target window")
fig.tight_layout(); fig.savefig(FIG / "snapshot_timeline.png", dpi=150); plt.show()
"""),
("md", """
Notice: **no target window overlaps the next split's snapshot** (train's last target ends 2011-07-29, exactly when validation starts; same for validation → test). Nothing leaks across the boundaries.

## 5. Build and save the datasets
"""),
("code", """
sets = {k: features.build_dataset(orders, v) for k, v in split.items()}
config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
for k, df in sets.items():
    df.to_csv(config.SPLITS_DIR / f"{k}.csv", index=False)

pd.DataFrame({k: {"rows": len(df), "customers": df["customer_id"].nunique(),
                  "snapshots": df["as_of"].nunique(),
                  "zero_future_spend_%": round(100 * (df[T] == 0).mean(), 1),
                  "mean_future_spend": round(df[T].mean(), 1)} for k, df in sets.items()})
"""),
("code", """
sets["train"].head()
"""),
("md", """
## 6. Look at the target — it decides how we model

Two facts (they will matter in every later notebook):
1. **60–70% of rows have a target of exactly £0** — most active customers don't buy in a given month.
2. The rest is **very right-skewed** — a handful of wholesale customers spend thousands.
"""),
("code", """
tr = sets["train"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(tr[T].clip(upper=tr[T].quantile(.99)), bins=60); ax[0].set_title("future_spend_30d (clipped at 99th percentile)")
ax[0].set_xlabel("GBP")
ax[1].hist(np.log1p(tr.loc[tr[T] > 0, T]), bins=50); ax[1].set_title("log(1 + spend), customers who DID buy")
ax[1].set_xlabel("log GBP")
plt.tight_layout(); plt.show()

s = tr.groupby("customer_id")[T].sum().sort_values(ascending=False)
print(f"Top 1% of training customers account for {100 * s.head(len(s)//100).sum() / s.sum():.0f}% of all future spend")
"""),
("md", """
## 7. Safety checks before modelling
Cheap assertions that catch silent mistakes.
"""),
("code", """
for k, df in sets.items():
    assert not df.duplicated(["as_of", "customer_id"]).any(), "one row per customer per date"
    assert df.isna().sum().sum() == 0
    assert (df[F] >= 0).all().all()                              # no negative money / counts
    assert (df["recency_days"] <= 90).all()                    # active in the last 90 days by construction

assert max(sets["train"]["as_of"]) < min(sets["validation"]["as_of"])
assert max(sets["validation"]["as_of"]) < min(sets["test"]["as_of"])
print("All checks passed.")
"""),
("md", """
### What you learned
- A prediction problem needs a **date boundary**: features strictly before it, target after it.
- Rolling snapshots give many rows while keeping targets non-overlapping.
- Split **by time**, never randomly, when the question is about the future.
- Looking at the target first (60%+ zeros, heavy tail) tells you what will be hard.

**Next:** `07_Baselines_and_Linear_Regression.ipynb`
"""),
])

# =====================================================================================
nb07 = make([
("md", """
# 07 — Baselines and Linear Regression

**Goal:** fit the first models and judge them against simple rules.

> A model is only impressive if it beats something *dumb but sensible*. So we start with baselines.

| Method | What it predicts for every customer |
|---|---|
| `training_median` | the median training target (this is **£0**, because most customers don't return) |
| `previous_30d` | "next month = last month" (persistence) |
| `linear_recent` | linear regression on 3 features: recency, orders_30d, spend_30d |
| `linear_full` | linear regression on all 6 features |

We train on **train**, and compare on **validation**. No test data is used here.
"""),
("code", SETUP),
("code", """
train, val = (pd.read_csv(config.SPLITS_DIR / f"{n}.csv") for n in ("train", "validation"))
print(train.shape, val.shape)
train.head()
"""),
("md", """
## 1. Metrics we use (all in pounds)
- **MAE** (mean absolute error): the typical miss. Easy to explain to a manager.
- **RMSE**: like MAE but *squares* errors, so big misses (big customers!) count much more.
- **R²**: share of variance explained; 0 = no better than predicting the average, 1 = perfect, **negative = worse than the average**.

We keep money in **£** (not log-£) because a business cares about pounds, and the big customers are where the money is.
"""),
("code", """
rows = [
    ("training_median", models.baseline_training_median(train, val)),
    ("previous_30d",    models.baseline_previous_30d(val)),
]
fitted = {}
for name, feats in models.CANDIDATES.items():
    fitted[name] = models.fit_linear(train, feats)
    rows.append((name, models.predict_spend(fitted[name], val, feats)))

val_pred = dict(rows)
table = pd.DataFrame({n: evaluate.metrics(val[T], p) for n, p in rows}).T
table.round(3)
"""),
("md", """
### Reading the table
- `training_median` predicts £0 for everyone. Its R² ≈ 0 by construction: it is the reference point.
- `previous_30d` has a **worse MAE than predicting zero**. Why? 66% of customers spend nothing next month, so copying last month's spend creates large errors for the many people who stop buying.
- Linear regression on all six features is clearly best: lower MAE *and* much lower RMSE / higher R².
- `linear_recent` (3 features) is much weaker → the **older** history (`prior_60d`, `average_order_90d`) carries real information.

## 2. Why are the weights what they are?
"""),
("code", """
m = fitted["linear_full"]
coef = pd.DataFrame({"weight": m.coef_, "unit": ["£ per day", "£ per order", "£ per £", "£ per order", "£ per £", "£ per £"]}, index=F)
print("intercept:", round(m.intercept_, 2))
coef.round(3)
"""),
("md", """
Read one: `spend_30d = 0.28` means *each extra £1 spent last month adds about 28p to predicted spend next month* (holding the other features fixed).

> ⚠️ **Don't over-interpret single weights.** Some look odd (e.g. `orders_prior_60d` is negative, and `recency_days` is positive). Features overlap, and each weight only describes the effect of that feature *given all the others*. Use the model to **predict**, not to tell stories about one coefficient. Notebook 08 tests how stable the weights are.

## 3. Predictions vs reality (validation)
"""),
("code", """
p = val_pred["linear_full"]; a = val[T]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))

ax[0].scatter(a + 1, p + 1, s=6, alpha=.3)
lim = [1, max(a.max(), p.max()) * 1.3]
ax[0].plot(lim, lim, "r--", lw=1)
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlabel("actual + £1 (log)"); ax[0].set_ylabel("predicted + £1 (log)"); ax[0].set_title("Predicted vs actual")

res = a - p
ax[1].scatter(p, res, s=6, alpha=.3); ax[1].axhline(0, color="r", ls="--")
ax[1].set_xlabel("predicted (£)"); ax[1].set_ylabel("residual (£)"); ax[1].set_title("Residuals")

ax[2].bar(table.index, table["rmse"], color=["#bbb", "#bbb", "#f58518", "#4c78a8"])
ax[2].set_title("Validation RMSE (£, lower = better)"); ax[2].tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(FIG / "validation_models.png", dpi=150); plt.show()
"""),
("md", """
**What the plot shows**
- The horizontal stripe on the left of the first plot = customers who spent £0 (the log axis shows them at £1). The model predicts small positive amounts for them rather than exactly 0: *a straight line cannot say "this customer will not return"*.
- Residuals fan out as predictions grow: big customers are harder to predict (heteroscedasticity). This is normal for money data.

## 4. Choose the model on validation
Rule: **lowest validation RMSE** wins (it punishes the costly big misses). `linear_full` wins, so it is the model we refit and test.

> We never look at the test set to make this choice.
"""),
("code", """
winner = table.loc[list(models.CANDIDATES), "rmse"].idxmin()
print("Selected on validation:", winner)
"""),
("md", """
### What you learned
- Always compare against simple baselines — one of them (`previous_30d`) was *worse than guessing £0* on MAE.
- MAE and RMSE can tell different stories; with skewed money data report both.
- A negative or near-zero R² means "no better than the average".

**Next:** `08_Model_Selection_and_Robustness.ipynb`
"""),
])

# =====================================================================================
nb08 = make([
("md", """
# 08 — Model Selection and Robustness

A single validation score can be lucky. This notebook asks: **how much should we trust `linear_full`?**

1. Are the features too correlated? (VIF)
2. Is performance stable over time? (**walk-forward validation**)
3. Would a different linear-family model do better? (Ridge, Huber)
4. Do a few extreme customers drive the weights? (outlier sensitivity)
5. Does a known data issue — **orders cancelled minutes after they were placed** — matter?
6. Final fit and saved model.

Models are compared on validation data.
"""),
("code", SETUP),
("code", """
from sklearn.linear_model import LinearRegression, Ridge, HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

train, val = (pd.read_csv(config.SPLITS_DIR / f"{n}.csv") for n in ("train", "validation"))
labelled = pd.concat([train, val], ignore_index=True)       # the 7 snapshots whose future is known and not test
snapshots = sorted(labelled["as_of"].unique())
snapshots
"""),
("md", """
## 1. Multicollinearity: VIF
`VIF = 1 / (1 - R²)` where R² comes from predicting one feature from the others. Rule of thumb: **> 5 is a warning, > 10 serious**.
"""),
("code", """
X = train[F]
vif = {c: 1 / (1 - LinearRegression().fit(X.drop(columns=c), X[c]).score(X.drop(columns=c), X[c])) for c in F}
pd.Series(vif, name="VIF").round(2).to_frame().T
"""),
("md", """
All VIFs are below 4, so collinearity is **not** the problem and regularisation (Ridge) is not needed for stability. (Features are still correlated, e.g. `spend_prior_60d` with `average_order_90d` at 0.72, just not dangerously.)

## 2. Walk-forward validation
A single train/validation split has only 2 validation snapshots. Better: repeatedly **train on the past, test on the next snapshot**:

```
fold 1: train [Mar, Mar]            -> predict Apr
fold 2: train [Mar, Mar, Apr]       -> predict May
...
```
This mimics real use and shows the *spread* of performance. We compare OLS, Ridge, Huber (robust to outliers) and the persistence baseline.
"""),
("code", """
factories = {
    "OLS (linear_full)": LinearRegression,
    "Ridge(100)":        lambda: make_pipeline(StandardScaler(), Ridge(alpha=100)),
    "Huber":             lambda: make_pipeline(StandardScaler(), HuberRegressor(max_iter=2000)),
}
rows = []
for k in range(2, len(snapshots)):
    a = labelled[labelled["as_of"].isin(snapshots[:k])]
    b = labelled[labelled["as_of"] == snapshots[k]]
    for name, make_model in factories.items():
        pred = np.clip(make_model().fit(a[F], a[T]).predict(b[F]), 0, None)
        rows.append({"fold": snapshots[k], "model": name, **evaluate.metrics(b[T], pred)})
    rows.append({"fold": snapshots[k], "model": "previous_30d", **evaluate.metrics(b[T], b["spend_30d"])})
wf = pd.DataFrame(rows)

print("R2 by fold"); display(wf.pivot(index="fold", columns="model", values="r2").round(3))
print("Average over folds"); wf.groupby("model")[["mae", "rmse", "r2"]].mean().round(3)
"""),
("code", """
pv = wf.pivot(index="fold", columns="model", values="r2")
ax = pv.plot(marker="o", figsize=(9, 4)); ax.axhline(0, color="k", lw=.8)
ax.set_ylabel("R²"); ax.set_title("Walk-forward R² (each point: train on the past, predict the next snapshot)")
plt.tight_layout(); plt.savefig(FIG / "walk_forward_r2.png", dpi=150); plt.show()
"""),
("md", """
### What to take from this
- OLS R² ranges from about **0.26 to 0.49** across folds: useful, but *not constant*. Treat any single R² (including the test one) as one draw from this range.
- `previous_30d` swings wildly (about −0.74 to +0.58). In one fold (May) it even beats the linear model on R²: a few huge repeat orders dominated that month.
- **OLS, Ridge and Huber are very close.** Huber has a noticeably lower MAE (it fits the *typical* customer better) but a higher RMSE (worse on huge customers). There is no free lunch: we keep **OLS** because RMSE/R² are the headline metrics here and it is the simplest to explain. Huber is a good alternative if the business cares more about the typical customer.

## 3. Sensitivity to one extreme customer
Customer **12346** has a single £77,184 order (Jan 2011). Does it distort the weights?
"""),
("code", """
base = LinearRegression().fit(train[F], train[T])
no_12346 = LinearRegression().fit(train[train["customer_id"] != 12346][F], train[train["customer_id"] != 12346][T])
pd.DataFrame({"with 12346": base.coef_, "without 12346": no_12346.coef_}, index=F).round(3)
"""),
("code", """
cmp = {}
for name, m in {"with 12346": base, "without 12346": no_12346}.items():
    cmp[name] = evaluate.metrics(val[T], models.predict_spend(m, val, F))
pd.DataFrame(cmp).T.round(3)
"""),
("md", """
Removing one customer changes some weights noticeably (`orders_30d` moves from about 56 to 76) while validation performance barely moves. So: **predictions are stable, individual weights are not** — another reason not to tell stories from single coefficients.

## 4. A data issue: orders cancelled minutes later
Our cleaning removes *cancellation lines*, but the **original sale** stays and then looks like real spending. Let's find sales that were reversed right away (same customer, same product, same quantity, cancelled within 24h).
"""),
("code", """
raw = data.load_raw()
phantom_idx = data.find_cancelled_orders(raw)
phantom = raw.loc[phantom_idx].assign(value=lambda d: d["quantity"] * d["unit_price"])
print(f"{len(phantom)} sales were cancelled immediately, worth £{phantom['value'].sum():,.0f}")
phantom.sort_values("value", ascending=False)[["customer_id", "stock_code", "quantity", "unit_price", "value", "invoice_date"]].head(6)
"""),
("md", """
Two of these sit **inside our training features**: customer 12346 (£77k, Jan 2011) and customer 15098 (£39k, Jun 2011). A third, £168k for customer 16446, is on the very last day of the data and is excluded by design.

Let's rerun the *whole pipeline* with these sales removed (`drop_cancelled_orders=True`) and compare.
"""),
("code", """
from retail_spend import pipeline
ref = pipeline.run(raw=raw, write=False)
fix = pipeline.run(raw=raw, write=False, drop_cancelled_orders=True)

cmp = pd.concat({"reference cleaning": ref["metrics"].set_index(["split", "method"])[["mae", "rmse", "r2"]],
                 "cancelled sales removed": fix["metrics"].set_index(["split", "method"])[["mae", "rmse", "r2"]]}, axis=1)
cmp.loc[["validation"]].round(3)
"""),
("md", """
Removing phantom orders helps **every** method a little (linear validation R² 0.395 → 0.413). It is the more *correct* data, but note:

- The labels change too, so the numbers are not a perfectly like-for-like comparison.
- The conclusion is unchanged: same winner, same ranking of methods.

**Decision:** keep the reference cleaning as the default so results are reproducible and comparable with earlier work, and expose the cleaner variant as `python scripts/run_pipeline.py --drop-cancelled-orders`. A good "v1.1" improvement.

## 5. Final model
Selected: **`linear_full`** (plain linear regression, 6 features, predictions clipped at £0).
The final model is refit on **train + validation** (more recent data) by `scripts/run_pipeline.py` and saved to `models/model.json` + `models/model.joblib`. Let's confirm the saved file *is* just a formula.
"""),
("code", """
import json
saved = json.loads((config.MODELS_DIR / "model.json").read_text())
print({k: saved[k] for k in ("selected_candidate", "train_and_validation_rows", "first_valid_forecast_date", "prediction_floor")})

refit = LinearRegression().fit(labelled[F], labelled[T])
print("max |weight difference| vs saved model:", np.abs(refit.coef_ - np.array(saved["weights"])).max())
pd.DataFrame({"weight": saved["weights"]}, index=saved["features"]).round(3)
"""),
("code", """
# a prediction by hand: intercept + sum(weight * feature), floored at 0
row = val.iloc[0]
hand = max(0, saved["intercept"] + sum(w * row[f] for f, w in zip(saved["features"], saved["weights"])))
print(f"customer {int(row['customer_id'])}: predicted £{hand:,.2f} (as-of {row['as_of']})")
"""),
("md", """
### What you learned
- Use **walk-forward** validation to see how much a score moves over time.
- Check VIF before worrying about regularisation — here it wasn't needed.
- A few extreme customers can shift coefficients; trust predictions more than individual weights.
- Always ask "is the data telling the truth?" — cancelled orders looked like spending.

**Next:** `09_Final_Evaluation_and_Diagnostics.ipynb` (final test evaluation)
"""),
])

# =====================================================================================
nb09 = make([
("md", """
# 09 — Final Evaluation and Diagnostics

The test set (snapshots **2011-09-27** and **2011-10-27**) is used for the final evaluation of the model chosen in notebook 08. It was also scored in earlier pipeline runs, so it is not completely unseen.
Then we try to *break* the result: confidence intervals, error slices, calibration, seasonality.
"""),
("code", SETUP),
("code", """
import json
test = pd.read_csv(config.SPLITS_DIR / "test.csv")
train = pd.read_csv(config.SPLITS_DIR / "train.csv")
val = pd.read_csv(config.SPLITS_DIR / "validation.csv")
saved = json.loads((config.MODELS_DIR / "model.json").read_text())

# the saved model is just a formula
raw_pred = saved["intercept"] + test[saved["features"]].to_numpy() @ np.array(saved["weights"])
pred = pd.DataFrame({
    "as_of": test["as_of"], "customer_id": test["customer_id"], "actual": test[T],
    "training_median": models.baseline_training_median(pd.concat([train, val]), test),
    "previous_30d": test["spend_30d"].to_numpy(),
    "linear_regression": np.clip(raw_pred, 0, None),
})
print(len(pred), "test rows;", f"{(raw_pred < 0).sum()} predictions clipped up to £0")
"""),
("md", "## 1. Headline result"),
("code", """
final = pd.DataFrame({m: evaluate.metrics(pred["actual"], pred[m]) for m in ("training_median", "previous_30d", "linear_regression")}).T
final["MAE vs 'predict £0'"] = (final["mae"] / final.loc["training_median", "mae"] - 1).map("{:+.0%}".format)
final.round(3)
"""),
("md", """
- Linear regression beats both baselines on every metric: **RMSE £1,119 vs £1,650** (−32%), **R² 0.52**.
- But look at **MAE**: £311 vs £355 for simply predicting £0 — only about **12% better**. 60% of test rows are £0, so a typical customer is easy to get roughly right and the model's value comes from the **big** customers.

## 2. How certain is this? Bootstrap confidence intervals
We resample **customers** (not rows), because one customer appears in several snapshots.
"""),
("code", """
ci = evaluate.bootstrap_ci(pred)
ci.round(3)
"""),
("md", """
**R² = 0.52 has a 95% interval of roughly 0.25 – 0.69.** That is wide: the test set has only 2,683 customers and the top 1% of them generate about a third of all spend. Report the interval, not just the point.

The robust conclusions are the *differences to the baseline*: the MAE gap vs `previous_30d` (about −£100 to −£155) stays clearly below zero in every resample.

## 3. Where does it work and where doesn't it?
"""),
("code", """
slices = evaluate.error_slices(pred, test)
display_cols = ["segment", "method", "rows", "zero_spend_rate", "bias_pred_minus_actual", "mae", "rmse", "r2"]
slices[display_cols].round(3)
"""),
("md", """
Read this carefully — it is the most honest part of the project:

| Segment | Finding |
|---|---|
| **£500+ last month** | the model wins big (MAE £698 vs £1,218; R² 0.54) — **this is where all the value is** |
| **£0 last month** | persistence is *trivially* right for most (they stay at £0), so it has the **lower MAE** (£234 vs £251) |
| **£0–£500 last month** | **R² is negative for both methods** — no model skill for light customers |
| both snapshots | R² is 0.518 in each, so the result is stable across the two test dates |

**Conclusion:** use the model to *rank and size the large accounts*; don't trust it for small customers.

## 4. Calibration: are predictions the right size on average?
Group customers into 5 equal bins by predicted spend and compare the average prediction with the average actual.
"""),
("code", """
cal = evaluate.calibration_table(pred)
display(cal)
x = np.arange(len(cal)); w = .38
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - w/2, cal["mean_predicted"], w, label="mean predicted"); ax.bar(x + w/2, cal["mean_actual"], w, label="mean actual")
ax.set_xticks(x, [f"Q{q}" for q in cal["quantile"]]); ax.set_ylabel("£"); ax.legend()
ax.set_title("Calibration by predicted-spend quintile (test)")
plt.tight_layout(); plt.savefig(FIG / "test_calibration.png", dpi=150); plt.show()
"""),
("md", """
**The model under-predicts in every bin** (e.g. top quintile: £1,017 predicted vs £1,152 actual; bottom quintile: £31 vs £126). Overall bias is about **−£78 per customer**.
The ordering is right (higher prediction → higher actual), so *ranking* works, but absolute levels are low.

## 5. Why is it biased low? Seasonality
The retailer's busiest season is Sep–Dec. The model was trained on **Mar–Jul** targets. Average future spend per snapshot:
"""),
("code", """
allsets = pd.concat({"train": train, "validation": val, "test": test}, names=["split"]).reset_index(level=0)
season = allsets.groupby(["split", "as_of"])[T].agg(mean_spend="mean", share_zero=lambda s: (s == 0).mean()).reset_index()
colors = season["split"].map({"train": "#4c78a8", "validation": "#f58518", "test": "#54a24b"})
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(season["as_of"], season["mean_spend"], color=colors)
ax.set_ylabel("mean future 30-day spend per active customer (£)"); ax.tick_params(axis="x", rotation=30)
ax.set_title("Spend per customer rises into the autumn (test months are the highest)")
plt.tight_layout(); plt.savefig(FIG / "seasonality.png", dpi=150); plt.show()
season.round(2)
"""),
("md", """
Mean spend rises from about £230 (train) to £355 (test) and the share of customers who return climbs from ~30% to ~40%. A model with **no seasonal feature** that has never seen autumn will under-predict. This is the main weakness, and the natural next improvement (see below).

## 6. Residual checks
"""),
("code", """
res = pred["actual"] - pred["linear_regression"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(res.clip(-1500, 1500), bins=80); ax[0].set_title("Residuals (clipped at ±£1,500)"); ax[0].set_xlabel("actual − predicted (£)")
ax[1].scatter(pred["linear_regression"], res, s=5, alpha=.3); ax[1].axhline(0, color="r", ls="--")
ax[1].set_xlabel("predicted (£)"); ax[1].set_ylabel("residual (£)"); ax[1].set_title("Residuals vs prediction")
plt.tight_layout(); plt.savefig(FIG / "test_residuals.png", dpi=150); plt.show()
print("share of rows within £100 of the truth:", round(float((res.abs() <= 100).mean()), 3))
print("share of rows where the model is off by more than £1,000:", round(float((res.abs() > 1000).mean()), 3))
"""),
("md", """
Residuals are very heavy-tailed (a few large misses), so **don't use classical standard errors or prediction intervals** from this model. It is a point forecaster.

## 7. The December forecast — handle with care
`reports/forecast_2011-12-09.csv` holds predicted spend for the 30 days after the last day of data.
"""),
("code", """
fc = pd.read_csv(ROOT / "reports" / "forecast_2011-12-09.csv")
print(len(fc), "active customers; total predicted £", f"{fc['predicted_spend_30d_gbp'].sum():,.0f}",
      "| predicted £0 for", int((fc["predicted_spend_30d_gbp"] == 0).sum()))
fc.sort_values("predicted_spend_30d_gbp", ascending=False).head(8)
"""),
("md", """
⚠️ **This forecast is not validated.** It spans 9 Dec → 8 Jan, a period the model has never seen: the retailer's invoices stop completely between **24 Dec and 3 Jan** (Christmas shutdown), and it is after the seasonal peak. Treat the numbers as an *indicative ranking of customers*, not a pound forecast.

## 8. Limitations (copy into your README)
1. **Only 12 months of data** — the seasonal cycle is seen once; there is no seasonality feature.
2. **A few customers dominate** the money (top 1% ≈ a third of spend), so R² is noisy: 95% CI about 0.25–0.69.
3. **No skill on light customers** (R² < 0 below £500 last month); the value is in large accounts.
4. **Zero-inflated target** (60–70% zeros): one straight line can't say "won't return".
5. **Systematic under-prediction** in the test period (≈ −£78 per customer).
6. **Data quirk**: sales cancelled minutes later still count as spend in the reference cleaning (option provided to remove them).
7. The December forecast extrapolates beyond anything in the training data.

## 9. What to do next (in order of value)
1. Add **calendar features** (month, days to Christmas) or train on a full year once more data exists.
2. Split the problem in two: **P(will buy again)** (logistic regression) × **expected amount if they do**.
3. Predict **log spend** or use **Huber loss** to reduce the pull of huge orders.
4. Adopt `--drop-cancelled-orders` as the default cleaning.
5. Compare with gradient boosting *after* the above, to show linear regression is a deliberate, explainable choice.

## 10. Final results table
| Method | Validation R² | Test MAE (£) | Test RMSE (£) | Test R² |
|---|---|---|---|---|
| Predict £0 (training median) | −0.02 | 355 | 1,650 | −0.05 |
| Repeat previous 30 days | 0.09 | 434 | 1,584 | 0.03 |
| **Linear regression (6 features)** | **0.40** | **311** | **1,119** | **0.52** (95% CI 0.25–0.69) |
"""),
])

for name, nb in [("06_Snapshot_Dataset", nb06), ("07_Baselines_and_Linear_Regression", nb07),
                 ("08_Model_Selection_and_Robustness", nb08), ("09_Final_Evaluation_and_Diagnostics", nb09)]:
    nbf.write(nb, OUT / f"{name}.ipynb")
print("notebooks written to", OUT)
