"""Reference models that any learned model has to beat."""
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.base import FittedModel


class SceneMeanRegressor:
    """Predict each date's own training mean.

    Only meaningful when test dates also occur in training (the spatial holdout).
    There it is a much fairer bar than the global mean, because it already knows
    which day is hot and leaves only the spatial pattern to explain.
    """

    def fit(self, X: pd.DataFrame, y):
        self.means_ = pd.Series(y.to_numpy("float64")).groupby(X["scene_id"].astype(str).to_numpy()).mean()
        return self

    def predict(self, X: pd.DataFrame):
        out = X["scene_id"].astype(str).map(self.means_)
        if out.isna().any():
            raise ValueError("scene-mean baseline cannot predict dates absent from training")
        return out.to_numpy("float64")


def fit_mean(train, target) -> FittedModel:
    return FittedModel("mean_baseline", DummyRegressor().fit(train[["B2"]], train[target]), ["B2"])


def fit_scene_mean(train, target) -> FittedModel:
    return FittedModel("scene_mean_baseline", SceneMeanRegressor().fit(train[["scene_id"]], train[target]), ["scene_id"])


def fit_linear(train, features, target, feature_set) -> FittedModel:
    est = make_pipeline(StandardScaler(), LinearRegression()).fit(train[features], train[target])
    return FittedModel("linear_regression", est, features, feature_set)
