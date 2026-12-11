"""Does training on more dates help? Score three models on the same 2024 test pixels.

The 10-scene models (6 training dates) were trained at commit 8f82982 and are stored in
experiments/models_10_scenes.
"""
import joblib
import numpy as np
import pandas as pd

from src.config import EXPERIMENTS, METRICS
from src.evaluation.evaluate import load_models
from src.evaluation.metrics import pattern_metrics, regression_metrics
from src.features.build_features import TARGET, feature_sets
from src.models.train import load_split

OLD_MODELS = EXPERIMENTS / "models_10_scenes"
ORIGINAL_TEST_DATES = ["2024-03-12", "2024-08-11"]


def paired_gain(before, after, n_boot=10_000, seed=42) -> dict:
    """Change in MAE (negative = better), with a 95% interval from resampling test dates.

    Both models are scored on the same dates, so each date contributes one difference.
    """
    diff = np.asarray(after) - np.asarray(before)
    draws = diff[np.random.default_rng(seed).integers(0, len(diff), (n_boot, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(mae_change=diff.mean(), lo=lo, hi=hi, dates_improved=int((diff < 0).sum()), dates=len(diff))


def run(cfg):
    if not OLD_MODELS.exists():
        print("no 10-scene models found; skipping the comparison")
        return None
    cols = ["scene_id", "date", TARGET, *feature_sets(cfg)["core_season_weather"]]
    rows, dates, gains = [], [], []
    for design in ("temporal", "combined"):
        old, new = joblib.load(OLD_MODELS / f"{design}.joblib"), load_models(design)
        models = {"10 scenes (6 training dates)": old["models"][old["selected"]],
                  "27 scenes (9 training dates)": new["models"][new["selected"]],
                  "27 scenes, refitted (18 training dates)": new["models"][new["final"]]}
        test = load_split(design, ["test"], cols)
        day = test["date"].astype(str).to_numpy()
        seen = np.isin(day, ORIGINAL_TEST_DATES)
        per_date = {}
        for name, model in models.items():
            pred = model.predict(test)
            abs_err = pd.Series(np.abs(pred - test[TARGET].to_numpy("float64")))
            per_date[name] = abs_err.groupby(day).mean()
            for subset, keep in (("all 2024 dates", np.full(len(test), True)), ("2 original test dates", seen),
                                 ("added test dates", ~seen)):
                y, p, d = test[TARGET].to_numpy("float64")[keep], pred[keep], day[keep]
                rows.append(dict(design=design, training=name, subset=subset, dates=len(set(d)),
                                 **regression_metrics(y, p), **pattern_metrics(y, p, d)))
            err = pd.Series(pred - test[TARGET].to_numpy("float64")).groupby(day).mean()
            dates += [dict(design=design, training=name, date=k, bias=v) for k, v in err.items()]
        first, *later = per_date
        gains += [dict(design=design, before=first, after=k, **paired_gain(per_date[first], per_date[k])) for k in later]
    out = pd.DataFrame(rows)
    pd.DataFrame(gains).to_csv(METRICS / "scene_count_gain.csv", index=False, float_format="%.4f")
    out.to_csv(METRICS / "scene_count_comparison.csv", index=False, float_format="%.4f")
    pd.DataFrame(dates).to_csv(METRICS / "scene_count_bias_by_date.csv", index=False, float_format="%.4f")
    print(out.drop(columns="n").round(3).to_string(index=False))
    print(pd.DataFrame(gains).round(2).to_string(index=False))
    return out
