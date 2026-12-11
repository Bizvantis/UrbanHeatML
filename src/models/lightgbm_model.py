"""LightGBM regressor. Not named lightgbm.py, to avoid shadowing the library."""
import lightgbm as lgb

from src.models.base import FittedModel


def fit(train, val, features, target, params, early_stopping_rounds, seed, feature_set="core") -> FittedModel:
    """Boosting rounds are chosen by early stopping on the *validation* split."""
    est = lgb.LGBMRegressor(**params, random_state=seed, n_jobs=-1, verbosity=-1,
                            deterministic=True, force_row_wise=True)
    est.fit(train[features], train[target], eval_X=val[features], eval_y=val[target], eval_metric="rmse",
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
    return FittedModel("lightgbm", est, features, feature_set,
                       {**params, "best_iteration": int(est.best_iteration_)})
