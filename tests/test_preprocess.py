import numpy as np
import pytest

from src.data import preprocess as pp


def test_surface_temperature_conversion_matches_usgs_formula(data_cfg):
    spec = data_cfg["landsat"]["scaling"]["surface_temperature"]
    dn = np.array([[44000, 0, 292]], dtype="uint16")
    out = pp.scale_surface_temperature(dn, spec)
    assert out[0, 0] == pytest.approx(44000 * 0.00341802 + 149.0 - 273.15)
    assert np.isnan(out[0, 1:]).all()  # fill and below-range DNs


def test_reflectance_scaling_rejects_out_of_range(data_cfg):
    spec = data_cfg["landsat"]["scaling"]["reflectance"]
    out = pp.scale_reflectance(np.array([0, 7272, 7273, 43636, 43637], dtype="uint16"), spec)
    assert np.isnan(out[[0, 1, 4]]).all()
    assert out[2] == pytest.approx(0.0, abs=1e-4)
    assert out[3] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("bit,name", [(0, "fill"), (1, "dilated_cloud"), (2, "cirrus"), (3, "cloud"), (4, "cloud_shadow")])
def test_each_qa_bit_is_rejected(data_cfg, bit, name):
    qa = np.array([[1 << bit, 1 << 6]], dtype="uint16")  # bit 6 = clear
    r = pp.qa_reject(qa, np.zeros_like(qa), data_cfg["landsat"]["quality"])
    assert r[name].tolist() == [[True, False]]


def test_typical_clear_land_pixel_is_kept(data_cfg):
    qa = np.array([[21824]], dtype="uint16")  # the standard Collection 2 "clear" value
    r = pp.qa_reject(qa, np.zeros_like(qa), data_cfg["landsat"]["quality"])
    assert not any(v.any() for v in r.values())


def test_saturation_only_counts_for_bands_in_use(data_cfg):
    sat = np.array([[1 << 0, 1 << 3, 1 << 6]], dtype="uint16")  # B1, B4, B7
    r = pp.qa_reject(np.zeros_like(sat), sat, data_cfg["landsat"]["quality"])
    assert r["saturated"].tolist() == [[False, True, False]]
