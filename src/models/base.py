"""Shared wrapper so every model is fitted, saved and scored the same way."""
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class FittedModel:
    family: str
    estimator: Any
    features: list[str]
    feature_set: str = "none"
    params: dict = field(default_factory=dict)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.estimator.predict(df[self.features]), dtype="float64")
