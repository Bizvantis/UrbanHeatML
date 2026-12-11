from sklearn.ensemble import RandomForestRegressor

from src.models.base import FittedModel


def fit(train, features, target, params, seed, feature_set="core") -> FittedModel:
    est = RandomForestRegressor(**params, n_jobs=-1, random_state=seed)
    est.fit(train[features], train[target])
    return FittedModel("random_forest", est, features, feature_set, dict(params))
