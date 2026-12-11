"""Checks on generated files. Skipped until the pipeline has been run."""
import json

import numpy as np
import pandas as pd
import pytest
import rasterio

from src.config import MAPS, METRICS
from src.data.grid import make_grid, read_raster

pytestmark = pytest.mark.skipif(not (METRICS / "model_comparison.csv").exists(), reason="run `python main.py all` first")


def test_validation_report_is_clean():
    assert all(r["passed"] for r in json.loads((METRICS / "data_validation.json").read_text()))


@pytest.mark.parametrize("design", ["temporal", "spatial"])
def test_map_rasters_share_grid_mask_and_arithmetic(data_cfg, design):
    grid = make_grid(data_cfg)
    refs = sorted((MAPS / design).glob("*_reference_lst.tif"))
    assert refs
    for ref in refs:
        paths = [ref, *(ref.with_name(ref.name.replace("reference_lst", n)) for n in ("predicted_lst", "residual"))]
        for p in paths:
            with rasterio.open(p) as src:
                assert src.transform == grid.transform and src.crs.to_epsg() == 32644
        a, b, c = map(read_raster, paths)
        assert (np.isfinite(a) == np.isfinite(b)).all() and (np.isfinite(a) == np.isfinite(c)).all()
        np.testing.assert_allclose(c, a - b, atol=1e-4)


def test_temporal_maps_reproduce_the_reported_rmse():
    """The published rasters and the metrics table must describe the same predictions."""
    table = pd.read_csv(METRICS / "model_comparison.csv").query("design == 'temporal' and selected").iloc[0]
    res = np.concatenate([read_raster(p).ravel() for p in (MAPS / "temporal").glob("*_residual.tif")])
    res = res[np.isfinite(res)]
    assert len(res) == table["n"]
    assert np.sqrt((res.astype("float64") ** 2).mean()) == pytest.approx(table["rmse"], abs=1e-3)
    assert -res.mean() == pytest.approx(table["bias"], abs=1e-3)
