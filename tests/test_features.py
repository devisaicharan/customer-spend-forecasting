"""The most important tests in the project: features must never see the future."""
import pandas as pd
import pytest

from retail_spend import config, features

AS_OF = pd.Timestamp("2011-06-01")


def orders_from(rows):
    """rows: (customer_id, 'YYYY-MM-DD HH:MM', revenue)"""
    lines = pd.DataFrame(rows, columns=["customer_id", "invoice_date", "revenue"])
    lines["invoice_date"] = pd.to_datetime(lines["invoice_date"])
    lines["invoice_no"] = [f"INV{i}" for i in range(len(lines))]
    return features.build_orders(lines)


def snap(rows, include_target=True):
    return features.build_snapshot(orders_from(rows), AS_OF, include_target).set_index("customer_id")


def test_order_at_midnight_of_as_of_is_target_not_feature():
    s = snap([(1, "2011-05-20 10:00", 100.0), (1, "2011-06-01 00:00", 50.0)])
    assert s.loc[1, "spend_30d"] == 100.0          # the 06-01 00:00 order must NOT be in features
    assert s.loc[1, "future_spend_30d"] == 50.0    # ...it belongs to the target


def test_target_window_is_half_open_30_days():
    s = snap([(1, "2011-05-31 12:00", 10.0), (1, "2011-06-30 23:59", 5.0), (1, "2011-07-01 00:00", 999.0)])
    assert s.loc[1, "future_spend_30d"] == 5.0     # day 30 (07-01 00:00) is excluded


def test_future_orders_never_change_features():
    past = [(1, "2011-05-10 10:00", 100.0), (2, "2011-04-15 09:00", 40.0)]
    future = [(1, "2011-06-10 10:00", 12345.0), (2, "2011-07-20 10:00", 777.0), (3, "2011-06-15 10:00", 1.0)]
    a = snap(past, include_target=False)
    b = snap(past + future, include_target=False)
    assert list(a.index) == list(b.index)           # a customer who only appears later is not a row
    pd.testing.assert_frame_equal(a[config.FEATURES], b[config.FEATURES])


def test_window_boundaries_30_and_90_days():
    s = snap([(1, "2011-05-02 00:00", 10.0),    # exactly 30 days before -> recent
              (1, "2011-05-01 23:59", 20.0),    # just older than 30 days -> prior
              (2, "2011-03-03 00:00", 30.0),    # exactly 90 days before -> still inside the window
              (3, "2011-03-02 23:59", 40.0)])   # older than 90 days -> customer excluded
    assert s.loc[1, "orders_30d"] == 1 and s.loc[1, "orders_prior_60d"] == 1
    assert s.loc[2, "orders_prior_60d"] == 1
    assert 3 not in s.index


def test_feature_values():
    s = snap([(1, "2011-05-25 10:00", 100.0), (1, "2011-05-30 10:00", 50.0), (1, "2011-04-10 10:00", 30.0)])
    r = s.loc[1]
    assert r["orders_30d"] == 2 and r["spend_30d"] == 150.0
    assert r["orders_prior_60d"] == 1 and r["spend_prior_60d"] == 30.0
    assert r["recency_days"] == 2                  # last order 05-30, snapshot 06-01
    assert r["average_order_90d"] == 60.0          # 180 / 3 orders


def test_lines_of_one_invoice_form_one_order():
    lines = pd.DataFrame({"customer_id": [1, 1], "invoice_no": ["A", "A"], "revenue": [10.0, 15.0],
                          "invoice_date": pd.to_datetime(["2011-05-10 10:00", "2011-05-10 10:01"])})
    o = features.build_orders(lines)
    assert len(o) == 1 and o.loc[0, "revenue"] == 25.0


def test_snapshot_dates_fit_label_window_and_history():
    dates = features.snapshot_dates("2010-12-01", "2011-12-09")
    assert dates[0] == pd.Timestamp("2011-03-01")                     # needs 90 days of history
    assert dates[-1] + pd.Timedelta(days=config.HORIZON_DAYS) <= pd.Timestamp("2011-12-09")
    assert all((b - a).days == config.STEP_DAYS for a, b in zip(dates, dates[1:]))


def test_chronological_split_has_no_overlap():
    dates = features.snapshot_dates("2010-12-01", "2011-12-09")
    sp = features.split_dates(dates)
    assert [len(sp[k]) for k in ("train", "validation", "test")] == [5, 2, 2]
    assert max(sp["train"]) < min(sp["validation"]) and max(sp["validation"]) < min(sp["test"])
    # a split's last label window must end before the next split's first snapshot
    for a, b in (("train", "validation"), ("validation", "test")):
        assert max(sp[a]) + pd.Timedelta(days=config.HORIZON_DAYS) <= min(sp[b])


def test_empty_window_returns_empty_frame():
    o = orders_from([(1, "2010-01-01 10:00", 5.0)])
    s = features.build_snapshot(o, AS_OF)
    assert len(s) == 0
