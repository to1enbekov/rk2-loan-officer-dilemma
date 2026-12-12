"""Rebuild relocatable MLflow runs from the portable CSV measurements."""

import os
from pathlib import Path

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
import mlflow
import pandas as pd

root = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri((root / "mlruns_replayed").as_uri())
mlflow.set_experiment("rk2-replayed")
df = pd.read_csv(root / "results/performance.csv")
for seed, group in df.groupby("seed"):
    with mlflow.start_run(run_name=f"seed-{seed}"):
        mlflow.log_param("seed", int(seed))
        mlflow.log_param("origin", "portable executed results/performance.csv")
        for _, row in group.iterrows():
            mlflow.log_metrics(
                {f"{row.method}_{k}": float(row[k]) for k in ["auc", "accuracy", "balanced_accuracy", "cost"]}
            )
print("Replayed metrics; no models were retrained.")
