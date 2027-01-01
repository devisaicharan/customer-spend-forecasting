"""Baselines and the linear candidates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from . import config

CANDIDATES = {
    "linear_recent": config.RECENT_FEATURES,
    "linear_full": config.FEATURES,
}


def fit_linear(df: pd.DataFrame, features: list[str]) -> LinearRegression:
    return LinearRegression().fit(df[features], df[config.TARGET])


def predict_spend(model: LinearRegression, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Spend can't be negative, so clip at 0 (the model's prediction floor)."""
    return np.clip(model.predict(df[features]), 0, None)


def baseline_training_median(train: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """Predict the median training target for everybody (it is 0: most customers don't return)."""
    return np.full(len(df), train[config.TARGET].median())


def baseline_previous_30d(df: pd.DataFrame) -> np.ndarray:
    """Predict that next month looks like last month."""
    return df["spend_30d"].to_numpy()


def to_json_dict(model, features, n_rows, name="linear_full", first_valid_forecast_date=None) -> dict:
    return {
        "selected_candidate": name,
        "train_and_validation_rows": int(n_rows),
        "target": config.TARGET,
        "first_valid_forecast_date": first_valid_forecast_date,
        "prediction_floor": 0,
        "features": list(features),
        "intercept": float(model.intercept_),
        "weights": [float(w) for w in model.coef_],
    }
