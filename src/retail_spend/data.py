"""Loading and cleaning the raw transaction lines."""
from __future__ import annotations

import pandas as pd

from . import config

RENAME = {
    "InvoiceNo": "invoice_no", "StockCode": "stock_code", "Description": "description",
    "Quantity": "quantity", "InvoiceDate": "invoice_date", "UnitPrice": "unit_price",
    "CustomerID": "customer_id", "Country": "country",
}


def load_raw(path=config.RAW_FILE) -> pd.DataFrame:
    """Read the Excel file and give the columns snake_case names."""
    return pd.read_excel(path).rename(columns=RENAME)


def _is_cancellation(df: pd.DataFrame) -> pd.Series:
    return df["invoice_no"].astype(str).str.upper().str.startswith("C")


def find_cancelled_orders(raw: pd.DataFrame, max_gap_days: float = 1.0) -> pd.Index:
    """Index of POSITIVE lines that a cancellation line exactly reverses.

    Heuristic: same customer, same stock code, same quantity, and the cancellation
    is issued within `max_gap_days` after the sale. The cleaning step removes the
    cancellation line but (without this) keeps the original sale, which then looks
    like real spend (e.g. customer 12346's 74,215-unit order, GBP 77k).
    """
    known = raw[raw["customer_id"].notna()]
    canc = known[_is_cancellation(known)]
    sales = known[~_is_cancellation(known) & (known["quantity"] > 0)]

    c = canc.assign(abs_qty=-canc["quantity"], cancel_time=canc["invoice_date"])
    s = sales.reset_index().rename(columns={"index": "sale_idx"})
    m = c.merge(
        s[["sale_idx", "customer_id", "stock_code", "quantity", "invoice_date"]],
        left_on=["customer_id", "stock_code", "abs_qty"],
        right_on=["customer_id", "stock_code", "quantity"],
        suffixes=("", "_sale"),
    )
    gap = (m["cancel_time"] - m["invoice_date_sale"]).dt.total_seconds() / 86400
    m = m[(gap >= 0) & (gap <= max_gap_days)]
    return pd.Index(m["sale_idx"].unique())


def clean(raw: pd.DataFrame, drop_cancelled_orders: bool = False):
    """Return (clean_lines, audit).

    Rules, applied in this order (the audit counts depend on the order):
      1. drop lines without a customer id
      2. drop cancellations (invoice starts with 'C') and non-positive quantities
      3. drop non-positive unit prices
      4. drop exact duplicate lines
    `drop_cancelled_orders=True` additionally removes sales that were cancelled
    straight away (see `find_cancelled_orders`). Default False = reference setup.
    """
    audit = {"raw_lines": int(len(raw))}
    df = raw.copy()

    if drop_cancelled_orders:
        phantom = find_cancelled_orders(df)
        df = df.drop(index=phantom)
        audit["sales_cancelled_immediately_removed"] = int(len(phantom))

    audit["missing_customer"] = int(df["customer_id"].isna().sum())
    df = df[df["customer_id"].notna()]

    bad_qty = _is_cancellation(df) | (df["quantity"] <= 0)
    audit["cancellations_or_nonpositive_quantity"] = int(bad_qty.sum())
    df = df[~bad_qty]

    audit["nonpositive_price"] = int((df["unit_price"] <= 0).sum())
    df = df[df["unit_price"] > 0]

    audit["exact_duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    df = df.assign(
        customer_id=df["customer_id"].astype(int),
        revenue=df["quantity"] * df["unit_price"],
    ).reset_index(drop=True)

    audit["retained_lines"] = int(len(df))
    audit["retained_invoices"] = int(df["invoice_no"].nunique())
    audit["identified_customers"] = int(df["customer_id"].nunique())
    return df, audit
