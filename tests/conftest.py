import pytest
from affine import Affine

from src.config import load_config
from src.data.grid import Grid


@pytest.fixture(scope="session")
def data_cfg():
    return load_config("data")


@pytest.fixture(scope="session")
def model_cfg():
    return load_config("model")


@pytest.fixture
def grid():
    return Grid("EPSG:32644", Affine(30, 0, 400005, 0, -30, 1450005), 400, 300)
