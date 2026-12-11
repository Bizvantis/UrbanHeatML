"""Fit and tune all model families. The test split is never read in this module."""
import json

import joblib
import pandas as pd

from src.config import DATASET, EXPERIMENTS, METRICS
from src.evaluation.metrics import regression_metrics
from src.features.build_features import TARGET, feature_sets
from src.models import baseline, lightgbm_model, random_forest, tracking

DESIGNS = ("spatial", "temporal", "combined")
MODELS_DIR = EXPERIMENTS / "models"


def load_split(design: str, splits: list[str], columns=None) -> pd.DataFrame:
    """Read only the requested splits of a design from the dataset."""
    col = f"split_{design}"
    if columns is not None:
        columns = list(dict.fromkeys([*columns, col]))
    return pd.read_parquet(DATASET, columns=columns, filters=[(col, "in", splits)]).reset_index(drop=True)


def sample_per_scene(df, n: int, seed: int) -> pd.DataFrame:
    return (df.sample(frac=1, random_state=seed).groupby("scene_id", observed=True).head(n)
            .reset_index(drop=True))


def train_design(design, data_cfg, model_cfg, commit) -> dict:
    seed, metric = model_cfg["seed"], model_cfg["training"]["selection_metric"]
    sets = feature_sets(data_cfg)
    cols = ["scene_id", TARGET, *sets["core_season_weather"]]
    train = sample_per_scene(load_split(design, ["train"], cols),
                             model_cfg["training"]["max_train_pixels_per_scene"], seed)
    val = load_split(design, ["val"], cols)
    counts = dict(train=len(train), val=len(val))
    tracking.setup(design)
    print(f"\n== {design}: {counts['train']:,} train, {counts['val']:,} val pixels")

    def score(model, stage):
        m = regression_metrics(val[TARGET], model.predict(val))
        tracking.log_run(design, stage, model, counts, {f"val_{k}": v for k, v in m.items() if k != "n"}, seed, commit)
        print(f"  {stage:<12} {model.family:<20} {model.feature_set:<20} val RMSE {m['rmse']:.3f}  R2 {m['r2']:.3f}")
        return m[metric], model

    def fit(family, fs, overrides):
        conf = model_cfg["models"][family]
        params = {**conf["defaults"], **overrides}
        if family == "random_forest":
            return random_forest.fit(train, sets[fs], TARGET, params, seed, fs)
        return lightgbm_model.fit(train, val, sets[fs], TARGET, params, conf["early_stopping_rounds"], seed, fs)

    best = {}
    best["mean_baseline"] = score(baseline.fit_mean(train, TARGET), "baseline")
    if design == "spatial":  # the only design whose test dates occur in training
        best["scene_mean_baseline"] = score(baseline.fit_scene_mean(train, TARGET), "baseline")
    best["linear_regression"] = min(
        (score(baseline.fit_linear(train, f, TARGET, fs), "feature_set") for fs, f in sets.items()),
        key=lambda r: r[0])

    for family, conf in model_cfg["models"].items():
        # Stage 1 picks the feature set with default settings, stage 2 tunes on it.
        top = min((score(fit(family, fs, {}), "feature_set") for fs in sets), key=lambda r: r[0])
        for overrides in conf["grid"]:
            cand = score(fit(family, top[1].feature_set, overrides), "tuning")
            top = min(top, cand, key=lambda r: r[0])
        best[family] = top

    learned = {f: best[f][0] for f in ("linear_regression", *model_cfg["models"])}
    selected = min(learned, key=learned.get)
    print(f"  selected on validation: {selected}")

    # Final model: family and settings are now fixed, so validation data can join training.
    chosen = best[selected][1]
    del train, val
    both = sample_per_scene(load_split(design, ["train", "val"], cols),
                            model_cfg["training"]["max_train_pixels_per_scene"], seed)
    if selected == "lightgbm":
        final = lightgbm_model.refit(both, chosen.features, TARGET, chosen.params, seed, chosen.feature_set)
    elif selected == "random_forest":
        final = random_forest.fit(both, chosen.features, TARGET, chosen.params, seed, chosen.feature_set)
    else:
        final = baseline.fit_linear(both, chosen.features, TARGET, chosen.feature_set)
    final.family = f"{selected}_refit"
    counts["refit"] = len(both)
    tracking.log_run(design, "refit", final, counts, {}, seed, commit)
    print(f"  refitted on {len(both):,} train + val pixels from {both['scene_id'].nunique()} scenes")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    models = {f: m for f, (_, m) in best.items()} | {final.family: final}
    joblib.dump(dict(models=models, selected=selected, final=final.family, counts=counts, commit=commit),
                MODELS_DIR / f"{design}.joblib", compress=3)
    return dict(selected=selected, models={
        f: dict(feature_set=m.feature_set, params=m.params, **{f"val_{metric}": round(float(s), 4)})
        for f, (s, m) in best.items()})


def run(data_cfg, model_cfg) -> None:
    commit = tracking.git_commit()
    summary = {d: train_design(d, data_cfg, model_cfg, commit) for d in DESIGNS}
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "selected_models.json").write_text(json.dumps(summary, indent=2))
