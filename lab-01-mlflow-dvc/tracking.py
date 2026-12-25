"""Write Avito validation metrics and deployable artifacts to MLflow."""
import hashlib
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.catboost
from mlflow.tracking import MlflowClient
import numpy as np


def log_run(tracking, experiment, report, model_path):
    mlflow.set_tracking_uri(tracking)
    client = MlflowClient()
    exp = mlflow.set_experiment(experiment)
    identity = hashlib.sha256(model_path.read_bytes()).hexdigest()
    run = client.search_runs([exp.experiment_id],
                             f"tags.model_sha256 = '{identity}'", max_results=1)
    if run and run[0].info.status == "FINISHED":
        return run[0].info.run_id
    with mlflow.start_run(run_name=report["name"]) as run:
        from catboost import CatBoostRanker
        model = CatBoostRanker().load_model(str(model_path))
        mlflow.set_tags({"model_sha256": identity, "task": "feed-ranking",
                         "validation_date_selection": "2026-09-22",
                         "validation_date_audit": "2026-09-24"})
        params = {k: v for k, v in report.items()
                  if isinstance(v, (int, float, str)) and not k.startswith(("ndcg", "baseline"))}
        params["trees"] = model.tree_count_
        mlflow.log_params(params)
        metrics = {k: v for k, v in report.items() if k.startswith(("ndcg", "baseline"))}
        mlflow.log_metrics(metrics)
        for step, point in report.get("curve", {}).items():
            for key, value in point.items():
                mlflow.log_metric(f"curve_ndcg_{key}", value, step=int(step))
        mlflow.log_dict(report, "reports/evaluation.json")
        importance = model.get_feature_importance(type="PredictionValuesChange")
        top = np.argsort(importance)[-12:]
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        ax.barh(np.array(model.feature_names_)[top], importance[top], color="#255f9a")
        ax.set(xlabel="PredictionValuesChange", title=report["name"])
        mlflow.log_figure(fig, "feature_importance.png")
        plt.close(fig)
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory) / "catboost_ranker"
            mlflow.catboost.save_model(model, str(local))
            mlflow.log_artifacts(str(local), artifact_path="catboost_ranker")
        return run.info.run_id
