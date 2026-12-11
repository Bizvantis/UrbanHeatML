"""Fill the generated tables in reports/final_report.md and README.md.

Anything between `<!-- table:NAME -->` and `<!-- /table -->` is overwritten from
outputs/metrics, so the numbers in tables always come from the latest run. The
surrounding prose is written by hand and must be re-read if results change.
"""
import json
import re

import pandas as pd

from src.config import METRICS, RAW, ROOT

LABELS = {"mean_baseline": "Mean baseline", "scene_mean_baseline": "Scene-mean baseline",
          "linear_regression": "Linear regression", "random_forest": "Random Forest", "lightgbm": "LightGBM"}
LABELS |= {f"{k}_refit": f"{v}, refitted" for k, v in list(LABELS.items())}
DOCS = ["reports/final_report.md", "README.md"]


def md(df: pd.DataFrame) -> str:
    numeric = [pd.api.types.is_numeric_dtype(df[c]) for c in df]
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join("---:" if n else "---" for n in numeric) + "|"]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in df.astype(object).itertuples(index=False)]
    return "\n".join(lines)


def _fmt(s, d=2):
    return s.map(lambda v: "–" if pd.isna(v) else f"{v:.{d}f}")


def _comparison(design):
    d = pd.read_csv(METRICS / "model_comparison.csv").query("design == @design")
    return pd.DataFrame({
        "Model": [f"**{LABELS[m]}** (final)" if s else LABELS[m] for m, s in zip(d["model"], d["final"])],
        "MAE °C": _fmt(d["mae"]),
        "RMSE °C [95% CI]": [f"{r:.2f} [{a:.2f}, {b:.2f}]" for r, a, b in zip(d["rmse"], d["rmse_lo"], d["rmse_hi"])],
        "R²": _fmt(d["r2"]), "Bias °C": d["bias"].map("{:+.2f}".format), "Pattern R²": _fmt(d["pattern_r2"]),
        "MAE gain vs mean": [f"{c:+.2f} °C ({p:+.0f}%)" for c, p in zip(d["mae_gain_c"], d["mae_gain_pct"])]})


def _final_only(name):
    d = pd.read_csv(METRICS / f"{name}.csv")
    return d.merge(pd.read_csv(METRICS / "model_comparison.csv").query("final")[["design", "model"]])


def tables() -> dict[str, pd.DataFrame]:
    inv = pd.read_csv(RAW / "scene_inventory.csv").merge(pd.read_csv(METRICS / "scene_quality.csv"), on=["scene_id", "date"])
    stats = pd.read_csv(METRICS / "eda_lst_by_scene.csv")
    inv = inv.merge(stats, on="date")
    split = pd.read_csv(METRICS / "split_counts.csv")
    scene, cover = _final_only("by_scene"), _final_only("by_land_cover")
    block = _final_only("by_block")
    cover = cover[(cover["n"] >= 500) & (cover["design"] != "combined")]
    scene = scene[scene["design"] != "spatial"]
    count = pd.read_csv(METRICS / "scene_count_comparison.csv").query("subset == 'all 2024 dates'")
    gain = pd.read_csv(METRICS / "scene_count_gain.csv")
    future = pd.read_csv(METRICS / "future_test_summary.csv")
    count = count.merge(gain, left_on=["design", "training"], right_on=["design", "after"], how="left")
    imp = pd.read_csv(METRICS / "permutation_importance.csv")
    sel = json.loads((METRICS / "selected_models.json").read_text())
    checks = json.loads((METRICS / "data_validation.json").read_text())
    out = {
        "scenes": pd.DataFrame({"Scene ID": "`" + inv["scene_id"] + "`", "Date": inv["date"], "Temporal split": inv["period"],
                                "Valid pixels": inv["valid_pixels"].map("{:,}".format),
                                "Valid %": _fmt(100 * inv["valid_fraction"], 1), "Mean LST °C": _fmt(inv["mean"], 1),
                                "SD °C": _fmt(inv["std"], 1)}),
        "splits": pd.DataFrame({"Design": split["design"], "Split": split["split"], "Pixels": split["pixels"].map("{:,}".format),
                                "Scenes": split["scenes"], "Blocks": split["blocks"]}),
        "by_scene": pd.DataFrame({"Design": scene["design"], "Date": scene["group"], "MAE °C": _fmt(scene["mae"]),
                                  "RMSE °C": _fmt(scene["rmse"]), "R²": _fmt(scene["r2"]),
                                  "Bias °C": scene["bias"].map("{:+.2f}".format)}),
        "scene_counts": pd.DataFrame({
            "Design": count["design"], "Trained on": count["training"], "MAE °C": _fmt(count["mae"]), "RMSE °C": _fmt(count["rmse"]),
            "R²": _fmt(count["r2"]), "Pattern R²": _fmt(count["pattern_r2"]),
            "MAE change [95% CI]": ["–" if pd.isna(c) else f"{c:+.2f} [{a:+.2f}, {b:+.2f}]"
                                    for c, a, b in zip(count["mae_change"], count["lo"], count["hi"])],
            "Dates improved": ["–" if pd.isna(c) else f"{c:.0f} of {d:.0f}" for c, d in zip(count["dates_improved"], count["dates_y"])]}),
        "future_test": pd.DataFrame({
            "Model": [LABELS[m] for m in future["model"]], "Mean MAE per date °C": _fmt(future["mean_date_mae"]),
            "MAE °C [95% CI]": [f"{m:.2f} [{a:.2f}, {b:.2f}]" for m, a, b in zip(future["mae"], future["mae_lo"], future["mae_hi"])],
            "RMSE °C": _fmt(future["rmse"]), "R²": _fmt(future["r2"]), "Bias °C": future["bias"].map("{:+.2f}".format),
            "Pattern R²": _fmt(future["pattern_r2"])}),
        "by_block": block.groupby("design", sort=False)["rmse"].describe()[["count", "min", "50%", "max"]].reset_index()
        .set_axis(["Design", "Test blocks", "Best RMSE °C", "Median RMSE °C", "Worst RMSE °C"], axis=1)
        .assign(**{"Test blocks": lambda d: d["Test blocks"].astype(int)}).round(2),
        "by_land_cover": pd.DataFrame({"Design": cover["design"], "Class": cover["group"], "Pixels": cover["n"].map("{:,}".format),
                                       "Reference °C": _fmt(cover["reference_mean"], 1), "Predicted °C": _fmt(cover["predicted_mean"], 1),
                                       "MAE °C": _fmt(cover["mae"]), "Bias °C": cover["bias"].map("{:+.2f}".format)}),
        "importance_groups": imp.query("kind == 'group'").pipe(lambda d: pd.DataFrame({
            "Design": d["design"], "Feature group": d["name"], "Rise in test RMSE °C": _fmt(d["rmse_increase"])})),
        "selected": pd.DataFrame([{"Design": d, "Model": LABELS[f], "Feature set": m["feature_set"], "Val RMSE °C": f"{m['val_rmse']:.2f}",
                                   "Settings": ", ".join(f"{k}={v}" for k, v in m["params"].items()) or "–"}
                                  for d, s in sel.items() for f, m in s["models"].items() if "baseline" not in f]),
        "validation": pd.DataFrame([{"Check": c["check"], "Result": "pass" if c["passed"] else "FAIL", "Detail": c["detail"]} for c in checks]),
    }
    return out | {f"comparison_{d}": _comparison(d) for d in ("spatial", "temporal", "combined")}


def run():
    t = {k: md(v) for k, v in tables().items()}
    pattern = re.compile(r"(<!-- table:(\w+) -->\n).*?(<!-- /table -->)", re.S)
    for doc in DOCS:
        path = ROOT / doc
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        path.write_text(pattern.sub(lambda m: f"{m[1]}{t[m[2]]}\n{m[3]}", text), encoding="utf-8", newline="\n")
        print(f"updated {len(pattern.findall(text))} tables in {doc}")
