import pandas as pd

from retail_spend import data


def raw_frame():
    return pd.DataFrame({
        "invoice_no": ["1", "1", "2", "C3", "4", "5", "6", "6"],
        "stock_code": ["A", "A", "B", "B", "C", "D", "E", "E"],
        "description": ["x"] * 8,
        "quantity": [2, 2, 5, -5, 1, 1, 3, 3],
        "invoice_date": pd.to_datetime(["2011-01-01 10:00", "2011-01-01 10:00", "2011-01-02 09:00",
                                        "2011-01-02 09:30", "2011-01-03 10:00", "2011-01-04 10:00",
                                        "2011-01-05 10:00", "2011-01-05 10:00"]),
        "unit_price": [1.0, 1.0, 2.0, 2.0, 0.0, 4.0, 1.0, 1.0],
        "customer_id": [10, 10, 10, 10, 10, None, 10, 10],
        "country": ["UK"] * 8,
    })


def test_clean_rules_and_audit_counts():
    clean, a = data.clean(raw_frame())
    assert a["missing_customer"] == 1                       # invoice 5
    assert a["cancellations_or_nonpositive_quantity"] == 1  # C3
    assert a["nonpositive_price"] == 1                      # invoice 4
    assert a["exact_duplicates"] == 2                       # one dup of invoice 1, one of invoice 6
    assert a["retained_lines"] == len(clean) == 3
    assert (clean["revenue"] > 0).all() and clean["customer_id"].dtype.kind == "i"
    # every raw line is accounted for exactly once
    assert a["raw_lines"] == (a["missing_customer"] + a["cancellations_or_nonpositive_quantity"]
                              + a["nonpositive_price"] + a["exact_duplicates"] + a["retained_lines"])


def test_find_cancelled_orders_flags_only_the_reversed_sale():
    raw = raw_frame()
    flagged = data.find_cancelled_orders(raw)
    assert list(flagged) == [2]                              # invoice 2 (qty 5) was reversed by C3


def test_drop_cancelled_orders_option_removes_the_sale():
    clean, a = data.clean(raw_frame(), drop_cancelled_orders=True)
    assert a["sales_cancelled_immediately_removed"] == 1
    assert "2" not in set(clean["invoice_no"].astype(str))
