"""Export reference and predicted LST rasters, quick-look figures and the web map."""
import folium
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

from src.config import MAPS, scene_date
from src.data.grid import make_grid, study_mask, write_raster
from src.data.preprocess import F32_NODATA
from src.evaluation.evaluate import load_models
from src.evaluation.spatial_split import block_ids, split_raster
from src.evaluation.temporal_split import scenes_by_period
from src.features.build_features import TARGET, scene_frame
from src.visualization import error_maps, style as st

SPLIT_CODES = {"train": 1, "val": 2, "test": 3, "buffer": 4, "outside": 0}


def to_raster(df, values, grid):
    out = np.full((grid.height, grid.width), np.nan, "float32")
    out[df["row"], df["col"]] = values
    return out


def export(path, array, grid, name, tags):
    write_raster(path, np.where(np.isfinite(array), array, F32_NODATA).astype("float32"), grid, F32_NODATA,
                 [name], {"units": "degC", **tags})


def export_splits(cfg, model_cfg, grid):
    sp = model_cfg["splits"]["spatial"]
    inside = study_mask(cfg, grid)
    labels = split_raster(block_ids(grid, inside, sp["block_size_m"]), inside, sp, grid.transform.a)
    codes = np.vectorize(SPLIT_CODES.get)(labels).astype("uint8")
    write_raster(MAPS / "spatial_split.tif", codes, grid, 0, ["1 train, 2 val, 3 test, 4 buffer"])
    colors = {"train": "#84b9f3", "val": st.AQUA, "test": st.ORANGE, "buffer": "#efefef"}
    rgba = np.ones((*codes.shape, 4))
    for k, c in colors.items():
        rgba[labels == k] = plt.matplotlib.colors.to_rgba(c)
    fig, ax = plt.subplots(figsize=(4.6, 6))
    st.show_map(ax, rgba, grid, "Spatial holdout blocks", None)
    ax.legend(handles=[Patch(facecolor=c, edgecolor=st.MUTED, linewidth=0.4, label=k.capitalize()) for k, c in colors.items()],
              loc="center left", bbox_to_anchor=(1, 0.5))
    st.scale_bar(ax)
    st.save(fig, "spatial_split_map")
    return labels


def overlay(m, array, grid, cmap, vmin, vmax, name, show):
    """Warp to Web Mercator so the image lines up with the base map."""
    dst_t, w, h = calculate_default_transform(grid.crs, "EPSG:3857", grid.width, grid.height, *grid.bounds)
    out = np.full((h, w), np.nan, "float32")
    reproject(array, out, src_transform=grid.transform, src_crs=grid.crs, dst_transform=dst_t, dst_crs="EPSG:3857",
              src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.nearest)
    left, top = dst_t.c, dst_t.f
    lon0, lat0, lon1, lat1 = transform_bounds("EPSG:3857", "EPSG:4326", left, top + dst_t.e * h, left + dst_t.a * w, top)
    rgba = cmap(Normalize(vmin, vmax, clip=True)(np.ma.masked_invalid(out)))
    rgba[~np.isfinite(out), 3] = 0
    folium.raster_layers.ImageOverlay((rgba * 255).astype("uint8"), [[lat0, lon0], [lat1, lon1]], name=name,
                                      opacity=0.75, show=show, overlay=True).add_to(m)


def _legend(title, cmap, lo, hi):
    stops = ",".join(plt.matplotlib.colors.to_hex(cmap(x)) for x in np.linspace(0, 1, 7))
    return (f"<div style='margin-bottom:8px'>{title}<div style='height:10px;width:200px;background:linear-gradient"
            f"(to right,{stops})'></div><div style='display:flex;justify-content:space-between;width:200px'>"
            f"<span>{lo:.0f}</span><span>{hi:.0f}</span></div></div>")


def web_map(layers, grid, limits, rlim, model_label):
    left, bottom, right, top = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)
    m = folium.Map([(bottom + top) / 2, (left + right) / 2], zoom_start=12, tiles="Esri.WorldGrayCanvas")
    for i, (date, ref, pred) in enumerate(layers):
        overlay(m, ref, grid, st.HEAT, *limits, f"{date}: Landsat reference", i == 0)
        overlay(m, pred, grid, st.HEAT, *limits, f"{date}: {model_label} prediction", False)
        overlay(m, ref - pred, grid, st.RESIDUAL, -rlim, rlim, f"{date}: residual (reference - prediction)", False)
    folium.LayerControl(collapsed=False).add_to(m)
    box = ("<div style='position:fixed;bottom:24px;left:12px;z-index:999;background:#fff;padding:10px 12px;"
           "font:12px sans-serif;color:#191919;border:1px solid #ccc;border-radius:6px;max-width:230px'>"
           + _legend("Land surface temperature (°C)", st.HEAT, *limits) + _legend("Residual (°C)", st.RESIDUAL, -rlim, rlim)
           + "Surface, not air, temperature. Dates shown were held out of training.</div>")
    m.get_root().html.add_child(folium.Element(box))
    m.save(str(MAPS / "interactive_map.html"))


def run(cfg, model_cfg):
    grid = make_grid(cfg)
    labels = export_splits(cfg, model_cfg, grid)
    featured = cfg["landsat"]["map_scenes"]
    for design, scenes in (("temporal", scenes_by_period(cfg)["test"]), ("spatial", featured)):
        bundle = load_models(design)
        model = bundle["models"][bundle["final"]]
        label = st.MODEL_LABELS[bundle["selected"]]
        layers = []
        for sid in scenes:
            df = scene_frame(cfg, sid)
            date = scene_date(sid)
            ref, pred = to_raster(df, df[TARGET], grid), to_raster(df, model.predict(df), grid)
            tags = dict(scene_id=sid, date=date, model=bundle["final"], holdout=design, trained_at_commit=bundle["commit"])
            folder = MAPS / design
            export(folder / f"{date}_reference_lst.tif", ref, grid, "reference_LST_degC", tags)
            export(folder / f"{date}_predicted_lst.tif", pred, grid, "predicted_LST_degC", tags)
            error_maps.export_residual(folder / f"{date}_residual.tif", ref, pred, grid, tags)
            if sid in featured:
                layers.append((date, ref, pred))
        limits = st.robust_limits(*[a for _, r, p in layers for a in (r, p)])
        rlim = error_maps.symmetric_limit([r - p for _, r, p in layers])
        error_maps.fig_triptych(layers, grid, limits, rlim, design, label, labels if design == "spatial" else None)
        if design == "temporal":
            web_map(layers, grid, limits, rlim, label)
    error_maps.fig_model_comparison()
    error_maps.fig_importance()
    error_maps.fig_predicted_vs_reference(cfg)
    error_maps.fig_land_cover()
    print(f"maps written to {MAPS}")
