"""End-to-end pipeline: raw Excel -> clean -> snapshots -> models -> reports."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config, data, evaluate, features, models


def run(raw_path=config.RAW_FILE, drop_cancelled_orders: bool = False, write: bool = True,
        raw: pd.DataFrame | None = None) -> dict:
    """Run everything. With write=False nothing is saved (handy for experiments)."""
    F, T = config.FEATURES, config.TARGET

    # 1. data -----------------------------------------------------------------
    raw = data.load_raw(raw_path) if raw is None else raw
    lines, audit = data.clean(raw, drop_cancelled_orders=drop_cancelled_orders)
    orders = features.build_orders(lines)

    # 2. snapshots + chronological split --------------------------------------
    first_day, last_day = lines["invoice_date"].min(), raw["invoice_date"].max()
    dates = features.snapshot_dates(first_day, last_day)
    split = features.split_dates(dates)
    sets = {k: features.build_dataset(orders, v) for k, v in split.items()}
    train, val, test = sets["train"], sets["validation"], sets["test"]

    # 3. validation: compare candidates, pick the best by RMSE ------------------
    val_rows = [("training_median", models.baseline_training_median(train, val)),
                ("previous_30d", models.baseline_previous_30d(val))]
    fitted = {}
    for name, feats in models.CANDIDATES.items():
        fitted[name] = models.fit_linear(train, feats)
        val_rows.append((name, models.predict_spend(fitted[name], val, feats)))
    metric_rows = [{"split": "validation", "method": n, **evaluate.metrics(val[T], p)} for n, p in val_rows]
    best = min(models.CANDIDATES, key=lambda n: next(r["rmse"] for r in metric_rows if r["method"] == n))

    # 4. refit the winner on train+validation, score the test set once ----------
    feats = models.CANDIDATES[best]
    train_val = pd.concat([train, val], ignore_index=True)
    final = models.fit_linear(train_val, feats)
    raw_pred = final.predict(test[feats])
    pred = pd.DataFrame({
        "as_of": test["as_of"], "customer_id": test["customer_id"], "actual": test[T],
        "training_median": models.baseline_training_median(train_val, test),
        "previous_30d": models.baseline_previous_30d(test),
        "linear_regression": np.clip(raw_pred, 0, None),
        "raw_linear_prediction": raw_pred,
    })
    pred["residual"] = pred["actual"] - pred["linear_regression"]
    for m in ("training_median", "previous_30d", "linear_regression"):
        metric_rows.append({"split": "test", "method": m, **evaluate.metrics(pred["actual"], pred[m])})
    metrics_df = pd.DataFrame(metric_rows)

    slices = evaluate.error_slices(pred, test)
    ci = evaluate.bootstrap_ci(pred)
    calib = evaluate.calibration_table(pred)

    # 5. forecast from the last day of data (no target exists yet) -------------
    forecast_date = pd.Timestamp(last_day).normalize()
    fc = features.build_snapshot(orders, forecast_date, include_target=False)
    fc["predicted_spend_30d_gbp"] = models.predict_spend(final, fc, feats).round(2)

    model_dict = models.to_json_dict(final, feats, len(train_val), best, split["test"][0].date().isoformat())
    audit_out = {
        "first_raw_day": first_day.date().isoformat(),
        "last_raw_day_excluded_from_labels": pd.Timestamp(last_day).date().isoformat(),
        "cleaning": audit,
        "split_snapshots": {k: {d.date().isoformat(): int((sets[k]["as_of"] == d.date().isoformat()).sum())
                                for d in v} for k, v in split.items()},
        "test_zero_spend_rate": float((pred["actual"] == 0).mean()),
        "test_clipped_predictions": int((raw_pred < 0).sum()),
    }

    results = dict(audit=audit_out, sets=sets, fitted=fitted, final=final, features=feats, best=best,
                   metrics=metrics_df, predictions=pred, slices=slices, ci=ci, calibration=calib,
                   forecast=fc, model_dict=model_dict, split_dates=split)

    if write:
        _write(results)
    return results


def _write(r: dict) -> None:
    for d in (config.SPLITS_DIR, config.MODELS_DIR, config.REPORTS_DIR, config.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for name, df in r["sets"].items():
        df.to_csv(config.SPLITS_DIR / f"{name}.csv", index=False)
    (config.MODELS_DIR / "model.json").write_text(json.dumps(r["model_dict"], indent=2))
    joblib.dump(r["final"], config.MODELS_DIR / "model.joblib")
    (config.REPORTS_DIR / "data_audit.json").write_text(json.dumps(r["audit"], indent=2))
    r["metrics"].to_csv(config.REPORTS_DIR / "metrics.csv", index=False)
    r["slices"].to_csv(config.REPORTS_DIR / "error_slices.csv", index=False)
    r["ci"].to_csv(config.REPORTS_DIR / "test_confidence_intervals.csv", index=False)
    r["calibration"].to_csv(config.REPORTS_DIR / "calibration_by_quintile.csv", index=False)
    r["predictions"].to_csv(config.REPORTS_DIR / "test_predictions.csv", index=False)
    day = r["forecast"]["as_of"].iloc[0]
    r["forecast"].to_csv(config.REPORTS_DIR / f"forecast_{day}.csv", index=False)
    evaluate.plot_evaluation(r["predictions"], config.FIGURES_DIR / "evaluation.png")
