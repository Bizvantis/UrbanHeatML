import numpy as np
import pytest

from src.features import build_features as bf


def test_index_formulas():
    sr = {"B3": np.array([0.10]), "B4": np.array([0.08]), "B5": np.array([0.30]), "B6": np.array([0.20])}
    out = bf.spectral_indices(sr)
    assert out["ndvi"][0] == pytest.approx((0.30 - 0.08) / 0.38)
    assert out["ndbi"][0] == pytest.approx((0.20 - 0.30) / 0.50)
    assert out["ndwi"][0] == pytest.approx((0.10 - 0.30) / 0.40)


def test_zero_denominator_gives_nan():
    assert np.isnan(bf.normalized_difference(np.array([0.0]), np.array([0.0])))[0]


def test_negative_reflectance_keeps_index_bounded():
    v = bf.normalized_difference(np.array([0.02, -0.01]), np.array([-0.01, 0.02]))
    assert v.tolist() == [1.0, -1.0]


def test_no_thermal_or_location_features_leak_into_predictors(data_cfg):
    banned = {"lst_c", "x", "y", "row", "col", "scene_id", "block_id", "lwir11", "B10"}
    for feats in bf.feature_sets(data_cfg).values():
        assert not banned & set(feats)
        assert len(feats) == len(set(feats))


def test_season_encoding_is_cyclic():
    a, b = bf.season_features("2021-12-31"), bf.season_features("2022-01-01")
    assert abs(a["doy_sin"] - b["doy_sin"]) < 0.03
