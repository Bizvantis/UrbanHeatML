"""Regression metrics. Bias is prediction minus reference, in deg C."""
import numpy as np
import pandas as pd


def regression_metrics(y, pred) -> dict:
    y, pred = np.asarray(y, "float64"), np.asarray(pred, "float64")
    err = pred - y
    sst = ((y - y.mean()) ** 2).sum()
    return dict(n=len(y), mae=np.abs(err).mean(), rmse=np.sqrt((err ** 2).mean()),
                r2=1 - (err ** 2).sum() / sst if sst > 0 else np.nan, bias=err.mean())


def grouped_metrics(y, pred, groups) -> pd.DataFrame:
    """Metrics per group plus the group's mean reference and prediction."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(pred), "g": np.asarray(groups)})
    return pd.DataFrame([dict(group=g, **regression_metrics(x.y, x.p),
                              reference_mean=x.y.mean(), predicted_mean=x.p.mean())
                         for g, x in d.groupby("g")])


def pattern_metrics(y, pred, scenes) -> dict:
    """Skill at the *within-scene* spatial pattern, ignoring each scene's mean error.

    Pooled R2 rewards knowing which day is hot. Removing each scene's mean
    from both sides isolates the hot/cool pattern, which is what a heat map shows.
    """
    d = pd.DataFrame({"y": np.asarray(y, "float64"), "p": np.asarray(pred, "float64"), "s": np.asarray(scenes)})
    ya = d.y - d.groupby("s").y.transform("mean")
    pa = d.p - d.groupby("s").p.transform("mean")
    sst = (ya ** 2).sum()
    return dict(pattern_rmse=np.sqrt(((pa - ya) ** 2).mean()),
                pattern_r2=1 - ((pa - ya) ** 2).sum() / sst if sst > 0 else np.nan)


def cluster_bootstrap(y, pred, clusters, n_boot: int, seed: int) -> dict:
    """95% intervals for MAE and RMSE, resampling whole clusters (blocks or dates), not pixels."""
    d = pd.DataFrame({"a": np.abs(np.asarray(pred, "float64") - np.asarray(y, "float64")), "b": np.asarray(clusters)})
    d["s"] = d.a ** 2
    g = d.groupby("b").agg(a=("a", "sum"), s=("s", "sum"), n=("a", "size")).to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    a, s, n = g[idx].sum(axis=1).T
    mae, rmse = np.percentile(a / n, [2.5, 97.5]), np.percentile(np.sqrt(s / n), [2.5, 97.5])
    return dict(mae_lo=mae[0], mae_hi=mae[1], rmse_lo=rmse[0], rmse_hi=rmse[1])
