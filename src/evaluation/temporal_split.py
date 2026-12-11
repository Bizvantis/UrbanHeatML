"""Date-based holdout: whole scenes, strictly ordered in time."""
import pandas as pd

from src.config import scene_date

ORDER = ["train", "val", "test"]


def scenes_by_period(cfg) -> dict[str, list[str]]:
    out = {p: [] for p in ORDER}
    for s in cfg["landsat"]["scenes"]:
        out[s["period"]].append(s["id"])
    return out


def check_chronology(periods: dict[str, list[str]]) -> None:
    """Raise unless every train date < every val date < every test date."""
    for a, b in zip(ORDER, ORDER[1:]):
        last = max(pd.Timestamp(scene_date(s)) for s in periods[a])
        first = min(pd.Timestamp(scene_date(s)) for s in periods[b])
        if last >= first:
            raise ValueError(f"temporal leakage: {a} scene {last:%F} is not before {b} scene {first:%F}")
