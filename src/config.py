"""Configuration loading and project paths."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SAMPLES = ROOT / "data" / "samples"
EXPERIMENTS = ROOT / "experiments"
MAPS = ROOT / "outputs" / "maps"
METRICS = ROOT / "outputs" / "metrics"
FIGURES = ROOT / "outputs" / "figures"
DATASET = PROCESSED / "samples.parquet"


def load_config(name: str) -> dict:
    """Load configs/<name>.yaml."""
    with open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def scene_date(scene_id: str) -> str:
    """Acquisition date (YYYY-MM-DD) encoded in a Landsat Collection 2 ID."""
    d = scene_id.split("_")[3]
    return f"{d[:4]}-{d[4:6]}-{d[6:]}"
