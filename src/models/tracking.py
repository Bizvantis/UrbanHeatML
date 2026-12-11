"""Experiment log: every run goes to MLflow and to a flat CSV that Git can diff."""
import json
import os
import subprocess
import uuid
from datetime import datetime, timezone

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import EXPERIMENTS, ROOT  # noqa: E402

RUNS_CSV = EXPERIMENTS / "runs.csv"


def git_commit() -> str:
    """Current commit, suffixed '-dirty' if code or configuration has changed since."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        dirty = git("status", "--porcelain", "--", "src", "configs", "main.py")
        return git("rev-parse", "--short=12", "HEAD") + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "uncommitted"


def setup(design: str) -> None:
    EXPERIMENTS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(EXPERIMENTS / 'mlflow.db').as_posix()}")
    name = f"urbanheatml-{design}"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(EXPERIMENTS / "mlartifacts" / design).as_uri())
    mlflow.set_experiment(name)


def log_run(design, stage, model, counts: dict, metrics: dict, seed, commit, artifacts=()) -> str:
    """Record one run. `metrics` keys carry their split, e.g. val_rmse or test_rmse."""
    run_id = uuid.uuid4().hex[:10]
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics = {k: float(v) for k, v in metrics.items() if v == v}
    with mlflow.start_run(run_name=f"{stage}-{model.family}-{run_id}"):
        mlflow.set_tags(dict(experiment_id=run_id, stage=stage, design=design, git_commit=commit))
        mlflow.log_params(dict(family=model.family, feature_set=model.feature_set, seed=seed,
                               n_features=len(model.features), **{f"n_{k}": v for k, v in counts.items()},
                               **{f"hp_{k}": v for k, v in model.params.items()}))
        mlflow.log_dict({"features": model.features}, "features.json")
        mlflow.log_metrics(metrics)
        for path in artifacts:
            mlflow.log_artifact(str(path))
    row = dict(experiment_id=run_id, timestamp_utc=stamp, git_commit=commit, design=design, stage=stage,
               family=model.family, feature_set=model.feature_set, params=json.dumps(model.params, sort_keys=True),
               seed=seed, split_definition=f"split_{design}",
               **{f"n_{s}": counts.get(s) for s in ("train", "val", "test")},
               **{f"{s}_{m}": metrics.get(f"{s}_{m}") for s in ("val", "test") for m in ("mae", "rmse", "r2", "bias")})
    pd.DataFrame([row]).to_csv(RUNS_CSV, mode="a", header=not RUNS_CSV.exists(), index=False)
    return run_id
