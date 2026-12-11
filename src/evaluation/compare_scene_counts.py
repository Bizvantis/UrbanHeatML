"""Does training on more dates help? Score three models on the same 2024 test pixels.

The 10-scene models (6 training dates) were trained at commit c215d5e and are stored in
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


def run(cfg):
    if not OLD_MODELS.exists():
        print("no 10-scene models found; skipping the comparison")
        return None
    cols = ["scene_id", "date", TARGET, *feature_sets(cfg)["core_season_weather"]]
    rows, dates = [], []
    for design in ("temporal", "combined"):
        old, new = joblib.load(OLD_MODELS / f"{design}.joblib"), load_models(design)
        models = {"10 scenes (6 training dates)": old["models"][old["selected"]],
                  "27 scenes (9 training dates)": new["models"][new["selected"]],
                  "27 scenes, refitted (18 training dates)": new["models"][new["final"]]}
        test = load_split(design, ["test"], cols)
        day = test["date"].astype(str).to_numpy()
        seen = np.isin(day, ORIGINAL_TEST_DATES)
        for name, model in models.items():
            pred = model.predict(test)
            for subset, keep in (("all 2024 dates", np.full(len(test), True)), ("2 original test dates", seen),
                                 ("added test dates", ~seen)):
                y, p, d = test[TARGET].to_numpy("float64")[keep], pred[keep], day[keep]
                rows.append(dict(design=design, training=name, subset=subset, dates=len(set(d)),
                                 **regression_metrics(y, p), **pattern_metrics(y, p, d)))
            err = pd.Series(pred - test[TARGET].to_numpy("float64")).groupby(day).mean()
            dates += [dict(design=design, training=name, date=k, bias=v) for k, v in err.items()]
    out = pd.DataFrame(rows)
    out.to_csv(METRICS / "scene_count_comparison.csv", index=False, float_format="%.4f")
    pd.DataFrame(dates).to_csv(METRICS / "scene_count_bias_by_date.csv", index=False, float_format="%.4f")
    print(out.drop(columns="n").round(3).to_string(index=False))
    return out
