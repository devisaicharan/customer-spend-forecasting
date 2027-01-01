"""Turn transaction lines into customer snapshots (features at a date + future target).

A *snapshot* at date D describes every customer who bought in the 90 days before D:
  features -> only orders with timestamp  <  D            (the past)
  target   -> orders with D <= timestamp < D + 30 days    (the future)
Nothing at or after D may ever enter a feature. tests/test_features.py checks this.
"""
from __future__ import annotations

import pandas as pd

from . import config

SNAPSHOT_COLUMNS = ["as_of", "customer_id", *config.FEATURES, config.TARGET]


def build_orders(lines: pd.DataFrame) -> pd.DataFrame:
    """One row per (customer, invoice): timestamp, calendar day and order value."""
    orders = (
        lines.groupby(["customer_id", "invoice_no"], as_index=False)
        .agg(invoice_date=("invoice_date", "min"), revenue=("revenue", "sum"))
    )
    orders["revenue"] = orders["revenue"].round(config.MONEY_DECIMALS)  # order values in whole pence
    orders["day"] = orders["invoice_date"].dt.normalize()
    return orders


def build_snapshot(orders: pd.DataFrame, as_of, include_target: bool = True) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of)
    d30 = as_of - pd.Timedelta(days=30)
    d90 = as_of - pd.Timedelta(days=config.HISTORY_DAYS)

    window = orders[(orders["invoice_date"] >= d90) & (orders["invoice_date"] < as_of)]
    recent = window[window["invoice_date"] >= d30]
    prior = window[window["invoice_date"] < d30]

    g = window.groupby("customer_id")
    out = pd.DataFrame({"recency_days": (as_of - g["day"].max()).dt.days})
    out["orders_30d"] = recent.groupby("customer_id").size()
    out["spend_30d"] = recent.groupby("customer_id")["revenue"].sum()
    out["orders_prior_60d"] = prior.groupby("customer_id").size()
    out["spend_prior_60d"] = prior.groupby("customer_id")["revenue"].sum()
    out = out.fillna(0)
    avg = g["revenue"].sum() / g.size()

    if include_target:
        end = as_of + pd.Timedelta(days=config.HORIZON_DAYS)
        fut = orders[(orders["invoice_date"] >= as_of) & (orders["invoice_date"] < end)]
        out[config.TARGET] = fut.groupby("customer_id")["revenue"].sum().reindex(out.index).fillna(0)

    money = [c for c in out.columns if c.startswith(("spend", "future"))]
    for c in money:  # Python's round() = exact-decimal rounding (numpy's would round 932.135 up)
        out[c] = out[c].map(lambda v: round(float(v), config.MONEY_DECIMALS))
    for c in ("orders_30d", "orders_prior_60d"):
        out[c] = out[c].astype(int)
    out["average_order_90d"] = avg.reindex(out.index).map(lambda v: round(float(v), config.MONEY_DECIMALS))

    out["as_of"] = as_of.date().isoformat()
    cols = [c for c in SNAPSHOT_COLUMNS if c in out.columns or c == "customer_id"]
    return out.reset_index()[cols].sort_values(["as_of", "customer_id"]).reset_index(drop=True)


def snapshot_dates(first_day, last_day) -> list[pd.Timestamp]:
    """All snapshot dates whose full 30-day label window fits inside the data.

    The first date needs 90 days of history; the last invoice day is partial, so it
    is not allowed inside any label window.
    """
    first = pd.Timestamp(first_day).normalize() + pd.Timedelta(days=config.HISTORY_DAYS)
    last = pd.Timestamp(last_day).normalize()
    dates, d = [], first
    while d + pd.Timedelta(days=config.HORIZON_DAYS) <= last:
        dates.append(d)
        d += pd.Timedelta(days=config.STEP_DAYS)
    return dates


def split_dates(dates: list[pd.Timestamp]) -> dict[str, list[pd.Timestamp]]:
    """Chronological split: earliest -> train, then validation, latest -> test."""
    n_tr, n_va = config.N_TRAIN_SNAPSHOTS, config.N_VALIDATION_SNAPSHOTS
    return {"train": dates[:n_tr], "validation": dates[n_tr:n_tr + n_va], "test": dates[n_tr + n_va:]}


def build_dataset(orders: pd.DataFrame, dates, include_target: bool = True) -> pd.DataFrame:
    parts = [build_snapshot(orders, d, include_target) for d in dates]
    return pd.concat(parts, ignore_index=True)
