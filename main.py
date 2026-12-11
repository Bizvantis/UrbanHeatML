"""UrbanHeatML command line.

    python main.py all                 run every stage in order
    python main.py download features   run only the named stages, in order
    python main.py future              rescore the frozen models on 2025-2026 (not part of `all`)
"""
import argparse
import time

from src.config import load_config

STAGES = ["download", "screen", "preprocess", "features", "validate", "eda", "train", "evaluate", "compare", "maps", "report"]
EXTRA = ["freeze", "future"]  # the one-shot 2025-2026 test; see configs/future_test.yaml


def run_stage(name, data_cfg, model_cfg, force):
    # Imported lazily so that, say, `download` does not need the ML stack.
    if name == "download":
        from src.data import download
        download.run(data_cfg, force)
    elif name == "screen":
        from src.data import download
        s = download.screen_scenes(data_cfg)
        print(f"{len(s)} candidates, {s['passes_rule'].sum()} pass the rule, {s['selected'].sum()} selected")
    elif name == "preprocess":
        from src.data import preprocess
        preprocess.run(data_cfg)
    elif name == "features":
        from src.features import build_features
        build_features.run(data_cfg, model_cfg)
    elif name == "validate":
        from src.data import validation
        validation.run(data_cfg, model_cfg)
    elif name == "eda":
        from src.visualization import eda
        eda.run(data_cfg)
    elif name == "train":
        from src.models import train
        train.run(data_cfg, model_cfg)
    elif name == "evaluate":
        from src.evaluation import evaluate
        evaluate.run(data_cfg, model_cfg)
    elif name == "compare":
        from src.evaluation import compare_scene_counts
        compare_scene_counts.run(data_cfg)
    elif name == "maps":
        from src.visualization import temperature_maps
        temperature_maps.run(data_cfg, model_cfg)
    elif name == "freeze":
        from src.evaluation import future_test
        future_test.freeze(data_cfg, model_cfg)
    elif name == "future":
        from src.evaluation import future_test
        future_test.score(data_cfg)
    elif name == "report":
        from src import reporting
        reporting.run()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stages", nargs="+", choices=["all", *STAGES, *EXTRA])
    p.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = p.parse_args()
    data_cfg, model_cfg = load_config("data"), load_config("model")
    for name in STAGES if "all" in args.stages else [s for s in STAGES + EXTRA if s in args.stages]:
        print(f"\n### {name}")
        start = time.time()
        run_stage(name, data_cfg, model_cfg, args.force)
        print(f"### {name} done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
