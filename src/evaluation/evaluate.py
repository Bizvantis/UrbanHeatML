"""Score the already-selected models on held-out test data."""
import numpy as np
import pandas as pd
import joblib

from src.config import METRICS
from src.evaluation.metrics import cluster_bootstrap, grouped_metrics, pattern_metrics, regression_metrics
from src.features.build_features import BANDS, INDICES, SEASON, TARGET, WEATHER, feature_sets, land_cover_features
from src.models import tracking
from src.models.train import DESIGNS, MODELS_DIR, load_split


def load_models(design: str) -> dict:
    return joblib.load(MODELS_DIR / f"{design}.joblib")


def permutation_importance(model, df, groups: dict, repeats: int, seed: int) -> pd.DataFrame:
    """Rise in test RMSE when a feature, or a whole group of features, is shuffled.

    The bands and indices are strongly collinear, so single-feature values
    understate what they carry jointly; groups are shuffled as one unit.
    """
    rng = np.random.default_rng(seed)
    X, y = df[model.features].copy(), df[TARGET].to_numpy("float64")

    def rmse(frame):
        return np.sqrt(np.mean((np.asarray(model.estimator.predict(frame)) - y) ** 2))

    base = rmse(X)
    jobs = [("feature", f, [f]) for f in model.features]
    jobs += [("group", g, [c for c in cols if c in model.features]) for g, cols in groups.items()]
    rows = []
    for kind, name, cols in jobs:
        if not cols:
            continue
        rises = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            rises.append(rmse(shuffled) - base)
        rows.append(dict(kind=kind, name=name, rmse_increase=np.mean(rises), std=np.std(rises)))
    return pd.DataFrame(rows).sort_values(["kind", "rmse_increase"], ascending=[True, False])


def run(data_cfg, model_cfg) -> pd.DataFrame:
    ev, seed = model_cfg["evaluation"], model_cfg["seed"]
    lc_names = data_cfg["worldcover"]["classes"]
    groups = {"spectral (bands + indices)": BANDS + INDICES, "land cover": land_cover_features(data_cfg),
              "scene context (season + weather)": SEASON + WEATHER}
    cols = ["scene_id", "date", "block_id", "land_cover", TARGET, *feature_sets(data_cfg)["core_season_weather"]]
    summary, scene, block, cover, importance = [], [], [], [], []
    commit = tracking.git_commit()

    for design in DESIGNS:
        bundle = load_models(design)
        test = load_split(design, ["test"], cols)
        y = test[TARGET].to_numpy("float64")
        tracking.setup(design)
        base_rmse = base_mae = None
        # Resample whatever the design holds out: blocks for new places, dates for new dates.
        unit = "block_id" if design == "spatial" else "scene_id"
        for family, model in bundle["models"].items():
            pred = model.predict(test)
            m = regression_metrics(y, pred)
            if family == "mean_baseline":
                base_rmse, base_mae = m["rmse"], m["mae"]
            summary.append(dict(
                design=design, model=family, feature_set=model.feature_set,
                selected=family == bundle["selected"], final=family == bundle["final"], **m,
                interval_unit=unit, **cluster_bootstrap(y, pred, test[unit], ev["bootstrap_samples"], seed),
                **pattern_metrics(y, pred, test["scene_id"]),
                mae_gain_c=base_mae - m["mae"], mae_gain_pct=100 * (1 - m["mae"] / base_mae),
                rmse_gain_c=base_rmse - m["rmse"], rmse_gain_pct=100 * (1 - m["rmse"] / base_rmse)))
            tag = dict(design=design, model=family)
            scene.append(grouped_metrics(y, pred, test["date"].astype(str)).assign(**tag))
            b = grouped_metrics(y, pred, test["block_id"])
            block.append(b[b["n"] >= ev["min_block_pixels"]].assign(**tag))
            cover.append(grouped_metrics(y, pred, test["land_cover"].map(lc_names)).assign(**tag))
            tracking.log_run(design, "final_test", model, {**bundle["counts"], "test": len(test)},
                             {f"test_{k}": v for k, v in m.items() if k != "n"}, seed, commit)
        sample = test.sample(min(len(test), ev["permutation_max_rows"]), random_state=seed)
        chosen = bundle["models"][bundle["final"]]
        importance.append(permutation_importance(chosen, sample, groups, ev["permutation_repeats"], seed)
                          .assign(design=design, model=bundle["final"]))

    out = pd.DataFrame(summary)
    for name, table in {"model_comparison": out, "by_scene": pd.concat(scene), "by_block": pd.concat(block),
                        "by_land_cover": pd.concat(cover), "permutation_importance": pd.concat(importance)}.items():
        lead = [c for c in ("design", "model") if c in table]
        table[lead + [c for c in table if c not in lead]].to_csv(METRICS / f"{name}.csv", index=False, float_format="%.4f")
    print(out[["design", "model", "final", "mae", "rmse", "r2", "bias", "pattern_r2",
               "rmse_gain_pct"]].round(3).to_string(index=False))
    return out
