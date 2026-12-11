import numpy as np
import pytest

from src.evaluation import future_test as ft


@pytest.mark.parametrize("lo,hi,want", [(-2, -0.1, "adopt_challenger"), (0.1, 2, "keep_incumbent"),
                                        (-1, 0.5, "unresolved"), (-1, 0.0, "unresolved")])
def test_decision_rule(lo, hi, want):
    assert ft.decide(dict(lo=lo, hi=hi)) == want


def test_per_date_table_scores_each_date_separately():
    y, dates = np.array([1.0, 2, 10, 20]), np.array(["a", "a", "b", "b"])
    t = ft.per_date_table(y, {"m": y + np.array([1, 1, -3, -3])}, dates)
    assert t["mae"].tolist() == [1, 3] and t["bias"].tolist() == [1, -3]


def test_changed_model_file_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "FROZEN", tmp_path)
    (tmp_path / "manifest.json").write_text('{"sha256": {"mean_baseline": "wrong"}}')
    (tmp_path / "mean_baseline.joblib").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="changed after it was frozen"):
        ft.load_frozen()
