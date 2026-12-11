import numpy as np
import pytest

from src.evaluation import spatial_split as ss
from src.evaluation import temporal_split as ts

CFG = dict(fractions=dict(train=0.6, val=0.2, test=0.2), seed=42, buffer_m=300)


def make(grid):
    inside = np.ones((grid.height, grid.width), bool)
    inside[:, 250:] = False
    blocks = ss.block_ids(grid, inside, 1980)
    return inside, blocks, ss.split_raster(blocks, inside, CFG, 30.0)


def test_blocks_are_whole_and_outside_is_excluded(grid):
    inside, blocks, labels = make(grid)
    assert (blocks[~inside] == -1).all() and (blocks[inside] >= 0).all()
    assert set(labels[~inside]) == {"outside"}
    for b in np.unique(blocks[inside]):
        assert len(set(labels[blocks == b]) - {"buffer"}) <= 1


def test_assignment_is_deterministic_and_close_to_requested_fractions():
    a = ss.assign_blocks(range(100), CFG["fractions"], 1)
    assert a == ss.assign_blocks(range(100), CFG["fractions"], 1)
    assert a != ss.assign_blocks(range(100), CFG["fractions"], 2)
    assert [list(a.values()).count(s) for s in ("train", "val", "test")] == [60, 20, 20]


def test_buffer_separates_every_pair_of_splits(grid):
    from scipy.spatial import cKDTree
    _, _, labels = make(grid)
    pts = {s: np.argwhere(labels == s) * 30.0 for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert cKDTree(pts[b]).query(pts[a])[0].min() > CFG["buffer_m"]


def test_configured_dates_are_chronological_and_meet_the_screening_rule(data_cfg):
    periods = ts.scenes_by_period(data_cfg)
    ts.check_chronology(periods)
    ids = [s for v in periods.values() for s in v]
    assert len(ids) == len(set(ids)) and all(i.endswith("_T1") for i in ids)


def test_out_of_order_dates_are_caught():
    bad = {"train": ["LC08_L2SP_142051_20240101_02_T1"], "val": ["LC08_L2SP_142051_20230101_02_T1"],
           "test": ["LC08_L2SP_142051_20250101_02_T1"]}
    with pytest.raises(ValueError, match="temporal leakage"):
        ts.check_chronology(bad)
