"""Local MLflow experiment tracking for walk-forward benchmarks and lambda ablations."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow

from src.config import MLFLOW_TRACKING_URI


def log_experiment_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    artifact_paths: list[Path] | None = None,
    experiment_name: str = "QuantRisk-AVP",
) -> str:
    """Log parameters, financial metrics, and model/plot artifacts to local MLflow."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        clean_metrics = {
            k: float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and math.isfinite(float(v))
        }
        mlflow.log_metrics(clean_metrics)
        if artifact_paths:
            for p in artifact_paths:
                if p.exists():
                    mlflow.log_artifact(str(p))
        return run.info.run_id
