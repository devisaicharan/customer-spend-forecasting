import numpy as np
import pandas as pd

from retail_spend import config, models


def toy():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.uniform(0, 10, (200, len(config.FEATURES))), columns=config.FEATURES)
    df[config.TARGET] = 3 * df["spend_30d"] - 40
    return df


def test_predictions_are_never_negative():
    df = toy()
    m = models.fit_linear(df, config.FEATURES)
    assert (m.predict(df[config.FEATURES]) < 0).any()                 # the raw model does go negative...
    assert (models.predict_spend(m, df, config.FEATURES) >= 0).all()  # ...the clipped one never does


def test_baselines():
    df = toy()
    assert (models.baseline_previous_30d(df) == df["spend_30d"]).all()
    assert (models.baseline_training_median(df, df) == df[config.TARGET].median()).all()


def test_model_dict_roundtrip():
    df = toy()
    m = models.fit_linear(df, config.FEATURES)
    d = models.to_json_dict(m, config.FEATURES, len(df))
    x = df[config.FEATURES].to_numpy()
    manual = d["intercept"] + x @ np.array(d["weights"])
    assert np.allclose(manual, m.predict(df[config.FEATURES]))
