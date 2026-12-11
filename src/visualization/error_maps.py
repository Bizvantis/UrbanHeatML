"""Residual rasters and model-performance figures.

Maps use residual = reference - prediction, so red means hotter than predicted.
The bias metric has the opposite sign (prediction - reference).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import METRICS
from src.data.grid import write_raster
from src.data.preprocess import F32_NODATA
from src.evaluation.evaluate import load_models
from src.features.build_features import TARGET, feature_sets
from src.models.train import load_split
from src.visualization import style as st

DESIGN_TITLES = {"spatial": "Spatial holdout\nnew blocks, known dates", "temporal": "Temporal holdout\nknown blocks, new dates",
                 "combined": "Combined holdout\nnew blocks, new dates"}


def export_residual(path, ref, pred, grid, tags):
    res = ref - pred
    write_raster(path, np.where(np.isfinite(res), res, F32_NODATA).astype("float32"), grid, F32_NODATA,
                 ["reference_minus_prediction_degC"], {"units": "degC", **tags})


def symmetric_limit(residuals) -> float:
    v = np.abs(np.concatenate([r[np.isfinite(r)] for r in residuals]))
    return float(np.ceil(np.percentile(v, 98)))


def fig_triptych(layers, grid, limits, rlim, design, label, split_labels=None):
    fig, axes = plt.subplots(len(layers), 3, figsize=(10.5, 6 * len(layers)), layout="constrained", squeeze=False)
    for row, (date, ref, pred) in zip(axes, layers):
        a = st.show_map(row[0], ref, grid, f"{date}  Landsat reference", st.HEAT, *limits)
        st.show_map(row[1], pred, grid, f"{label} prediction", st.HEAT, *limits)
        r = st.show_map(row[2], ref - pred, grid, "Residual (reference − prediction)", st.RESIDUAL, -rlim, rlim)
        if split_labels is not None:
            for ax in row[1:]:
                ax.contour((split_labels == "test").astype(float), levels=[0.5], colors=st.INK, linewidths=0.9,
                           origin="upper", extent=st.extent_km(grid))
    fig.colorbar(a, ax=axes[:, :2], shrink=0.5, label="LST (°C)", extend="both", location="bottom", pad=0.02)
    fig.colorbar(r, ax=axes[:, 2], shrink=0.9, label="Residual (°C)", extend="both", location="bottom", pad=0.02)
    note = ("Both dates were held out of training." if design == "temporal"
            else "Outlined blocks were held out; elsewhere the model saw nearby or identical pixels.")
    fig.suptitle(f"{design.capitalize()} model. {note}", x=0.01, ha="left", fontsize=10, color=st.MUTED)
    return st.save(fig, f"maps_{design}")


def fig_model_comparison():
    d = pd.read_csv(METRICS / "model_comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), sharex=True, layout="constrained")
    for ax, design in zip(axes, DESIGN_TITLES):
        s = d[d["design"] == design].iloc[::-1]
        y = np.arange(len(s))
        ax.barh(y, s["rmse"], height=0.55, color=[st.BLUE if f else "#b6d5f8" for f in s["selected"]])
        ax.hlines(y, s["rmse_lo"], s["rmse_hi"], color=st.INK, lw=1)
        for yi, v, hi in zip(y, s["rmse"], s["rmse_hi"]):
            ax.text(max(v, hi) + 0.08, yi, f"{v:.2f}", va="center", fontsize=9)
        ax.set_yticks(y, [st.MODEL_LABELS[m] for m in s["model"]])
        ax.set(title=DESIGN_TITLES[design], xlabel="Test RMSE (°C), lower is better")
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(0, d["rmse_hi"].max() * 1.15)
    fig.text(0.01, -0.1, "Dark bar: model selected on validation data. Line: 95% interval from resampling test blocks. It does not cover "
             "date-to-date variation,\nwhich matters most for the two designs with new dates: they rest on only two test dates.",
             color=st.MUTED, fontsize=8)
    return st.save(fig, "model_comparison")


def fig_importance():
    d = pd.read_csv(METRICS / "permutation_importance.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    for ax, design in zip(axes, DESIGN_TITLES):
        s = d[(d["design"] == design) & (d["kind"] == "feature")].nlargest(12, "rmse_increase").iloc[::-1]
        ax.barh(s["name"], s["rmse_increase"], height=0.6, color=st.BLUE)
        ax.set(title=DESIGN_TITLES[design], xlabel="Rise in test RMSE when shuffled (°C)")
        ax.grid(axis="y", visible=False)
    return st.save(fig, "permutation_importance")


def fig_predicted_vs_reference(cfg):
    cols = [TARGET, "date", *feature_sets(cfg)["core_season_weather"]]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharex=True, sharey=True, layout="constrained")
    lo, hi = 28, 58
    for ax, design in zip(axes, DESIGN_TITLES):
        bundle = load_models(design)
        t = load_split(design, ["test"], cols)
        p = bundle["models"][bundle["selected"]].predict(t)
        hb = ax.hexbin(t[TARGET], p, gridsize=60, bins="log", cmap=st.DENSITY, mincnt=1, extent=(lo, hi, lo, hi))
        ax.plot([lo, hi], [lo, hi], color=st.INK, lw=1)
        ax.set(title=DESIGN_TITLES[design], xlabel="Reference LST (°C)", xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
    axes[0].set_ylabel("Predicted LST (°C)")
    fig.colorbar(hb, ax=axes, label="Pixels per cell (log scale)")
    return st.save(fig, "predicted_vs_reference")


def fig_land_cover():
    d = pd.read_csv(METRICS / "by_land_cover.csv")
    sel = pd.read_csv(METRICS / "model_comparison.csv").query("selected")[["design", "model"]]
    d = d.merge(sel)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharex=True, layout="constrained")
    for ax, design in zip(axes, DESIGN_TITLES):
        s = d[(d["design"] == design) & (d["n"] >= 500)].sort_values("reference_mean")
        y = np.arange(len(s))
        ax.hlines(y, s["reference_mean"], s["predicted_mean"], color=st.GRIDLINE, lw=3)
        ax.plot(s["reference_mean"], y, "o", ms=8, color=st.BLUE, label="Reference")
        ax.plot(s["predicted_mean"], y, "o", ms=8, color=st.ORANGE, label="Predicted")
        ax.set_yticks(y, s["group"].str.capitalize())
        ax.set(title=DESIGN_TITLES[design], xlabel="Mean LST (°C)")
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower right")
    return st.save(fig, "land_cover_reference_vs_predicted")
