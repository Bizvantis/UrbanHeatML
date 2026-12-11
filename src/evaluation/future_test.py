"""One-shot test of two frozen models on scenes from 2025-2026.

`freeze` fits nothing new except the challenger, then records file hashes.
`score` refuses to run unless the models still match those hashes.
The rules are in configs/future_test.yaml.
"""
import copy
import hashlib
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import EXPERIMENTS, METRICS, RAW, load_config, scene_date
from src.data import download, preprocess
from src.data.grid import make_grid, study_mask
from src.evaluation.compare_scene_counts import paired_gain
from src.evaluation.evaluate import load_models
from src.evaluation.metrics import cluster_bootstrap, pattern_metrics, regression_metrics
from src.features.build_features import SEASON, TARGET, feature_sets, scene_frame, season_features
from src.models import baseline, tracking
from src.models.train import load_split, sample_per_scene
from src.visualization import style as st

FROZEN = EXPERIMENTS / "future_test"
NAMES = ["mean_baseline", "random_forest_refit", "linear_regression_refit"]


def _hash(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(data_cfg, model_cfg) -> None:
    protocol = load_config("future_test")
    bundle = load_models("temporal")
    incumbent = bundle["models"][protocol["models"]["incumbent"]]
    features = feature_sets(data_cfg)["core_season"]
    if incumbent.features != features:
        raise ValueError("incumbent and challenger must use the same features")
    seed, n = model_cfg["seed"], model_cfg["training"]["max_train_pixels_per_scene"]
    # The same pixels the incumbent was refitted on: identical split, sample size and seed.
    # The column list is the one used in training, so the sample is drawn identically.
    cols = ["scene_id", TARGET, *feature_sets(data_cfg)["core_season_weather"]]
    both = sample_per_scene(load_split("temporal", ["train", "val"], cols), n, seed)
    if len(both) != bundle["counts"]["refit"]:
        raise ValueError("training sample differs from the incumbent's")
    challenger = baseline.fit_linear(both, features, TARGET, "core_season")
    challenger.family = "linear_regression_refit"
    mean = baseline.fit_mean(both, TARGET)

    FROZEN.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, model in zip(NAMES, (mean, incumbent, challenger)):
        path = FROZEN / f"{name}.joblib"
        joblib.dump(model, path, compress=3)
        files[name] = _hash(path)
    manifest = dict(frozen_at_commit=tracking.git_commit(), incumbent_trained_at=bundle["commit"],
                    training_pixels=len(both), training_scenes=sorted(both["scene_id"].astype(str).unique()),
                    features=features, sha256=files)
    (FROZEN / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(files, indent=2))


def load_frozen() -> dict:
    manifest = json.loads((FROZEN / "manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        if _hash(FROZEN / f"{name}.joblib") != digest:
            raise RuntimeError(f"{name} changed after it was frozen")
    return {n: joblib.load(FROZEN / f"{n}.joblib") for n in NAMES}


def decide(gain: dict) -> str:
    if gain["hi"] < 0:
        return "adopt_challenger"
    return "keep_incumbent" if gain["lo"] > 0 else "unresolved"


def per_date_table(y, preds: dict, dates) -> pd.DataFrame:
    rows = []
    for d in sorted(set(dates)):
        k = dates == d
        for name, p in preds.items():
            rows.append(dict(date=d, model=name, reference_mean=y[k].mean(), **regression_metrics(y[k], p[k])))
    return pd.DataFrame(rows)


def figure(table):
    t = table[table["model"] != "mean_baseline"].pivot(index="date", columns="model", values="mae").iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 0.27 * len(t) + 1.4))
    ax.hlines(y, t.min(axis=1), t.max(axis=1), color=st.GRIDLINE, lw=3)
    for name, color, label in (("random_forest_refit", st.BLUE, "Random Forest"),
                               ("linear_regression_refit", st.ORANGE, "Linear regression")):
        ax.plot(t[name], y, "o", ms=8, color=color, label=label, markeredgecolor="white")
    ax.set_yticks(y, t.index)
    ax.set_xlim(left=0)
    ax.set(xlabel="Mean absolute error (°C), lower is better", title="Error on each 2025–2026 date, both models frozen beforehand")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return st.save(fig, "future_test_by_date")


def score(data_cfg) -> dict:
    protocol, models = load_config("future_test"), load_frozen()
    cfg = copy.deepcopy(data_cfg)
    cfg["landsat"]["screening"]["datetime"] = protocol["scenes"]["datetime"]
    cfg["landsat"]["scenes"] = []
    screened = download.screen_scenes(cfg, METRICS / "future_scene_screening.csv")
    ids = screened.loc[screened["passes_rule"], "scene_id"].tolist()
    cfg["landsat"]["scenes"] = [dict(id=i, period="future") for i in ids]
    print(f"{len(screened)} candidates, {len(ids)} pass the rule")
    inv = download.download_landsat(cfg, inventory=RAW / "future_scene_inventory.csv").set_index("scene_id")

    grid = make_grid(cfg)
    inside = study_mask(cfg, grid)
    context = pd.DataFrame([dict(scene_id=i, sun_elevation=inv.loc[i, "sun_elevation"], **season_features(scene_date(i)))
                            for i in ids]).set_index("scene_id")[SEASON]
    quality, y, dates, preds = [], [], [], {n: [] for n in models}
    for sid in ids:
        quality.append(preprocess.process_scene(cfg, sid, grid, inside))
        df = scene_frame(cfg, sid, context).dropna()
        y.append(df[TARGET].to_numpy("float64"))
        dates.append(np.full(len(df), scene_date(sid)))
        for n, m in models.items():
            preds[n].append(m.predict(df))
    pd.DataFrame(quality).to_csv(METRICS / "future_scene_quality.csv", index=False)
    y, dates = np.concatenate(y), np.concatenate(dates)
    preds = {n: np.concatenate(p) for n, p in preds.items()}

    table = per_date_table(y, preds, dates)
    table.to_csv(METRICS / "future_test_by_date.csv", index=False, float_format="%.4f")
    mae = table.pivot(index="date", columns="model", values="mae")
    b = protocol["interval"]
    gain = paired_gain(mae["random_forest_refit"], mae["linear_regression_refit"], b["samples"], b["seed"])
    summary = pd.DataFrame([dict(model=n, dates=len(ids), mean_date_mae=mae[n].mean(), **regression_metrics(y, p),
                                 **cluster_bootstrap(y, p, dates, 2000, b["seed"]), **pattern_metrics(y, p, dates))
                            for n, p in preds.items()])
    summary.to_csv(METRICS / "future_test_summary.csv", index=False, float_format="%.4f")
    result = dict(decision=decide(gain), scored_at_commit=tracking.git_commit(),
                  **{k: round(float(v), 4) for k, v in gain.items()})
    (METRICS / "future_test_decision.json").write_text(json.dumps(result, indent=2))
    figure(table)
    print(summary.round(3).to_string(index=False))
    print(mae.round(2).to_string())
    print(json.dumps(result, indent=2))
    return result
