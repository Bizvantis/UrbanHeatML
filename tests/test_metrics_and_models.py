import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score, root_mean_squared_error

from src.evaluation import metrics as mt
from src.models import baseline


def test_metrics_match_sklearn_and_bias_sign():
    rng = np.random.default_rng(0)
    y = rng.normal(40, 3, 500)
    p = y + rng.normal(1, 0.5, 500)
    m = mt.regression_metrics(y, p)
    assert m["rmse"] == pytest.approx(root_mean_squared_error(y, p))
    assert m["r2"] == pytest.approx(r2_score(y, p))
    assert m["bias"] > 0  # overprediction is positive


def test_pattern_metrics_ignore_scene_offsets():
    y = np.array([1.0, 2, 3, 11, 12, 13])
    s = np.array(["a"] * 3 + ["b"] * 3)
    p = y + np.where(s == "a", 5, -7)
    assert mt.pattern_metrics(y, p, s)["pattern_r2"] == pytest.approx(1.0)
    assert mt.regression_metrics(y, p)["r2"] < 1


def test_cluster_bootstrap_brackets_the_estimate():
    rng = np.random.default_rng(0)
    y, b = rng.normal(40, 3, 3000), np.repeat(np.arange(30), 100)
    p = y + rng.normal(0, 1, 3000)
    ci, m = mt.cluster_bootstrap(y, p, b, 500, 0), mt.regression_metrics(y, p)
    assert ci["rmse_lo"] < m["rmse"] < ci["rmse_hi"]
    assert ci["mae_lo"] < m["mae"] < ci["mae_hi"]


def test_paired_gain_is_negative_when_the_new_model_is_better():
    from src.evaluation.compare_scene_counts import paired_gain
    g = paired_gain([3.0, 2.0, 4.0], [2.0, 1.0, 3.0])
    assert g["mae_change"] == g["lo"] == g["hi"] == -1.0 and g["dates_improved"] == 3


def test_baselines():
    tr = pd.DataFrame({"scene_id": ["a", "a", "b", "b"], "B2": 0.1, "lst_c": [30.0, 32, 40, 42]})
    assert baseline.fit_mean(tr, "lst_c").predict(tr).tolist() == [36.0] * 4
    sm = baseline.fit_scene_mean(tr, "lst_c")
    assert sm.predict(tr).tolist() == [31, 31, 41, 41]
    with pytest.raises(ValueError, match="absent from training"):
        sm.predict(pd.DataFrame({"scene_id": ["c"]}))
