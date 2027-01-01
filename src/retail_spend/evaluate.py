"""Metrics, error slices, confidence intervals and the summary figure."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def metrics(y_true, y_pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def error_slices(pred: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """MAE/RMSE/R2 by previous-month spend band and by snapshot, linear vs 'repeat last month'."""
    d = pred.copy()
    d["spend_30d"] = test["spend_30d"].to_numpy()
    bands = {
        "£0 previous 30 days": d["spend_30d"] == 0,
        "£0–£500 previous 30 days (exclusive)": (d["spend_30d"] > 0) & (d["spend_30d"] < 500),
        "£500+ previous 30 days": d["spend_30d"] >= 500,
    }
    groups = [("previous_spend_band", s, m) for s, m in bands.items()]
    groups += [("snapshot", a, d["as_of"] == a) for a in sorted(d["as_of"].unique())]

    rows = []
    for group, segment, mask in groups:
        sub = d[mask]
        for method in ("previous_30d", "linear_regression"):
            m = metrics(sub["actual"], sub[method])
            rows.append({
                "group": group, "segment": segment, "method": method, "rows": int(len(sub)),
                "zero_spend_rate": float((sub["actual"] == 0).mean()),
                "bias_pred_minus_actual": float((sub[method] - sub["actual"]).mean()), **m,
            })
    return pd.DataFrame(rows)


def bootstrap_ci(pred: pd.DataFrame, method="linear_regression", baseline="previous_30d",
                 n_boot=1000, seed=0) -> pd.DataFrame:
    """95% CIs, resampling whole CUSTOMERS (a customer appears in several snapshots,
    so rows are not independent)."""
    rng = np.random.default_rng(seed)
    groups = {c: g for c, g in pred.groupby("customer_id")}
    ids = np.array(list(groups))
    draws = []
    for _ in range(n_boot):
        s = pd.concat([groups[c] for c in rng.choice(ids, len(ids))])
        m = metrics(s["actual"], s[method])
        b = metrics(s["actual"], s[baseline])
        draws.append([m["mae"], m["rmse"], m["r2"], m["mae"] - b["mae"], m["rmse"] - b["rmse"]])
    draws = np.array(draws)
    names = ["mae", "rmse", "r2", f"mae_minus_{baseline}", f"rmse_minus_{baseline}"]
    point = metrics(pred["actual"], pred[method])
    pb = metrics(pred["actual"], pred[baseline])
    est = [point["mae"], point["rmse"], point["r2"], point["mae"] - pb["mae"], point["rmse"] - pb["rmse"]]
    return pd.DataFrame({"metric": names, "estimate": est,
                         "ci_low": np.percentile(draws, 2.5, axis=0),
                         "ci_high": np.percentile(draws, 97.5, axis=0)})


def calibration_table(pred: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    """Average predicted vs actual spend within prediction quintiles."""
    d = pred.copy()
    d["quantile"] = pd.qcut(d["linear_regression"].rank(method="first"), bins, labels=False) + 1
    return d.groupby("quantile").agg(rows=("actual", "size"),
                                     mean_predicted=("linear_regression", "mean"),
                                     mean_actual=("actual", "mean")).round(1).reset_index()


def plot_evaluation(pred: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = {"Training median": "training_median", "Repeat previous 30 days": "previous_30d",
               "Linear regression": "linear_regression"}
    res = {k: metrics(pred["actual"], pred[v]) for k, v in methods.items()}

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(res)); w = 0.38
    ax[0].bar(x - w / 2, [r["mae"] for r in res.values()], w, label="MAE")
    ax[0].bar(x + w / 2, [r["rmse"] for r in res.values()], w, label="RMSE")
    ax[0].set_xticks(x, list(res), rotation=12)
    ax[0].set_ylabel("Error (GBP, lower is better)")
    ax[0].set_title("Held-out test error"); ax[0].legend()

    a, p = pred["actual"], pred["linear_regression"]
    ax[1].scatter(a + 1, p + 1, s=6, alpha=0.3)
    lim = [1, max(a.max(), p.max()) * 1.2]
    ax[1].plot(lim, lim, "r--", lw=1)
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("Actual spend + £1 (log)"); ax[1].set_ylabel("Predicted + £1 (log)")
    ax[1].set_title("Linear prediction vs actual")

    fig.suptitle(f"30-day customer spend model - {len(pred):,} test snapshots", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
