"""Exploratory figures and tables. Associations here are descriptive, not causal."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.config import DATASET, METRICS, PROCESSED, scene_date
from src.data.grid import make_grid, read_raster
from src.features.build_features import BANDS, INDICES, SEASON, TARGET, WEATHER, land_cover_features, normalized_difference
from src.visualization import style as st


def fig_scene_maps(cfg, grid):
    ids = [s["id"] for s in cfg["landsat"]["scenes"]]
    maps = [read_raster(PROCESSED / i / "surface_temperature_celsius.tif") for i in ids]
    vmin, vmax = st.robust_limits(*maps)
    cols = 9
    rows = -(-len(ids) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 2.75 * rows), layout="constrained", squeeze=False)
    for ax in axes.flat[len(ids):]:
        ax.axis("off")
    for ax, sid, m in zip(axes.flat, ids, maps):
        im = st.show_map(ax, m, grid, scene_date(sid), st.HEAT, vmin, vmax)
    fig.colorbar(im, ax=axes, shrink=0.6, label="Land surface temperature (°C)", extend="both")
    fig.suptitle(f"Landsat land surface temperature, all {len(ids)} scenes on one colour scale", x=0.01, ha="left", weight="bold")
    return st.save(fig, "eda_lst_by_scene")


def fig_study_layers(cfg, grid, sid):
    lst = read_raster(PROCESSED / sid / "surface_temperature_celsius.tif")
    sr = read_raster(PROCESSED / sid / "surface_reflectance_bands.tif")
    ndvi = normalized_difference(sr[3], sr[2])
    lc = read_raster(PROCESSED / "land_cover_aligned.tif")
    cmap, index = st.land_cover_map()
    shown = np.full(lc.shape, np.nan)
    for code, i in index.items():
        shown[(lc == code) & np.isfinite(lst)] = i
    names = cfg["worldcover"]["classes"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.4), layout="constrained")
    a = st.show_map(axes[0], lst, grid, f"Surface temperature, {scene_date(sid)}", st.HEAT, *st.robust_limits(lst))
    fig.colorbar(a, ax=axes[0], shrink=0.6, label="°C", extend="both")
    b = st.show_map(axes[1], ndvi, grid, f"NDVI, {scene_date(sid)}", st.GREEN, 0, 0.8)
    fig.colorbar(b, ax=axes[1], shrink=0.6, label="NDVI", extend="both")
    st.show_map(axes[2], shown, grid, "Majority land cover, WorldCover 2021", cmap, -0.5, len(index) - 0.5)
    axes[2].legend(handles=[Patch(facecolor=c, edgecolor=st.MUTED, linewidth=0.4, label=names[k].capitalize())
                            for k, c in st.LAND_COVER.items()], loc="center left", bbox_to_anchor=(1, 0.5))
    st.scale_bar(axes[0])
    return st.save(fig, "eda_lst_ndvi_landcover")


def _boxes(ax, groups, labels, horizontal=False):
    ax.boxplot(groups, orientation="horizontal" if horizontal else "vertical", tick_labels=labels, whis=(1, 99),
               showfliers=False, widths=0.55, patch_artist=True, boxprops=dict(facecolor="#b6d5f8", edgecolor=st.BLUE),
               medianprops=dict(color=st.INK, lw=1.5), whiskerprops=dict(color=st.BLUE), capprops=dict(color=st.BLUE))
    ax.grid(axis="y" if horizontal else "x", visible=False)


def fig_scene_distributions(df):
    dates = sorted(df["date"].astype(str).unique())
    means = df.groupby("date", observed=True)[TARGET].mean()
    fig, ax = plt.subplots(figsize=(12, 4))
    _boxes(ax, [df.loc[df["date"] == d, TARGET].to_numpy() for d in dates], dates)
    ax.set(ylabel="LST (°C)", title=f"Scene means range from {means.min():.0f} to {means.max():.0f} °C depending on the date")
    ax.tick_params(axis="x", rotation=60)
    ax.text(0, -0.36, "Box: quartiles. Whiskers: 1st to 99th percentile.", transform=ax.transAxes, color=st.MUTED, fontsize=8)
    return st.save(fig, "eda_lst_distribution_by_scene")


def fig_land_cover(df, names):
    anomaly = df[TARGET] - df.groupby("scene_id", observed=True)[TARGET].transform("mean")
    cls = df["land_cover"].map(names)
    n = cls.value_counts()
    order = [c for c in anomaly.groupby(cls).median().sort_values().index if n[c] >= 5000]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    _boxes(ax, [anomaly[cls == c].to_numpy() for c in order],
           [f"{c.capitalize()} ({100 * n[c] / len(df):.1f}%)" for c in order], horizontal=True)
    ax.axvline(0, color=st.MUTED, lw=1)
    ax.set(xlabel="LST minus that scene's mean (°C)", title="Surface temperature relative to the scene mean, by land cover")
    return st.save(fig, "eda_lst_by_land_cover")


def fig_index_relationships(df):
    s = df.sample(min(len(df), 400_000), random_state=0)
    anomaly = s[TARGET] - s.groupby("scene_id", observed=True)[TARGET].transform("mean")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), sharey=True, layout="constrained")
    for ax, c in zip(axes, INDICES):
        lo, hi = np.percentile(s[c], [0.5, 99.5])
        hb = ax.hexbin(s[c], anomaly, gridsize=55, bins="log", cmap=st.DENSITY, mincnt=1, extent=(lo, hi, -10, 10))
        # Scene means removed from both sides, as in eda_correlations.csv.
        within = s[c] - s.groupby("scene_id", observed=True)[c].transform("mean")
        ax.set(xlabel=c.upper(), title=f"{c.upper()}: within-scene r = {np.corrcoef(within, anomaly)[0, 1]:.2f}")
    axes[0].set_ylabel("LST minus scene mean (°C)")
    fig.colorbar(hb, ax=axes, label="Pixels per cell (log scale)")
    return st.save(fig, "eda_indices_vs_lst")


def tables(df, cfg):
    feats = BANDS + INDICES + land_cover_features(cfg) + SEASON + WEATHER
    q = df.groupby("date", observed=True)[TARGET].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99])
    q.to_csv(METRICS / "eda_lst_by_scene.csv", float_format="%.3f")
    # Quantiles and correlations use 2 million random rows to bound memory.
    df = df.sample(min(len(df), 2_000_000), random_state=0)
    z = df[[TARGET, *feats]].describe().T[["min", "mean", "50%", "max", "std"]]
    z["missing"] = df[z.index].isna().sum()
    iqr = df[z.index].quantile(0.75) - df[z.index].quantile(0.25)
    lo, hi = df[z.index].quantile(0.25) - 3 * iqr, df[z.index].quantile(0.75) + 3 * iqr
    z["extreme_fraction"] = [((df[c] < lo[c]) | (df[c] > hi[c])).mean() if iqr[c] > 0 else np.nan for c in z.index]
    z.to_csv(METRICS / "eda_feature_summary.csv", float_format="%.5f")
    within = df[[TARGET, *BANDS, *INDICES, *land_cover_features(cfg)]]
    within = within - within.groupby(df["scene_id"], observed=True).transform("mean")
    corr = pd.DataFrame({"pooled_r": df[feats].corrwith(df[TARGET]), "within_scene_r": within.drop(columns=TARGET).corrwith(within[TARGET])})
    corr.loc[feats].to_csv(METRICS / "eda_correlations.csv", float_format="%.3f")


def run(cfg):
    grid = make_grid(cfg)
    df = pd.read_parquet(DATASET, columns=["scene_id", "date", "land_cover", TARGET, *BANDS, *INDICES,
                                           *land_cover_features(cfg), *SEASON, *WEATHER])
    tables(df, cfg)
    fig_scene_maps(cfg, grid)
    fig_study_layers(cfg, grid, cfg["landsat"]["scenes"][0]["id"])
    fig_scene_distributions(df)
    fig_land_cover(df, cfg["worldcover"]["classes"])
    fig_index_relationships(df)
    print("EDA figures and tables written")
