"""Integration test: regenerate the reference results from the raw Excel file."""
import pytest

from retail_spend import config, pipeline

pytestmark = pytest.mark.skipif(not config.RAW_FILE.exists(), reason="raw data not in data/raw/")


@pytest.fixture(scope="module")
def result():
    return pipeline.run(write=False)


def test_reference_test_metrics(result):
    m = result["metrics"].query("split == 'test' and method == 'linear_regression'").iloc[0]
    ref = config.REFERENCE_TEST_METRICS
    assert abs(m["mae"] - ref["mae"]) < 0.05 and abs(m["rmse"] - ref["rmse"]) < 0.05 and abs(m["r2"] - ref["r2"]) < 1e-3


def test_audit_counts(result):
    c = result["audit"]["cleaning"]
    assert (c["raw_lines"], c["retained_lines"], c["identified_customers"]) == (541909, 392692, 4338)
    assert result["audit"]["test_clipped_predictions"] == 181


def test_no_snapshot_overlap_between_splits(result):
    s = result["sets"]
    assert s["train"]["as_of"].max() < s["validation"]["as_of"].min() < s["validation"]["as_of"].max() < s["test"]["as_of"].min()


def test_selected_model_beats_baselines_on_validation_and_test(result):
    m = result["metrics"].set_index(["split", "method"])
    for split, lin in (("validation", "linear_full"), ("test", "linear_regression")):
        for base in ("training_median", "previous_30d"):
            assert m.loc[(split, lin), "rmse"] < m.loc[(split, base), "rmse"]
