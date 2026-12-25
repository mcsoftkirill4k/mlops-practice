"""Register the verified lab model in the live MLflow Model Registry."""
import argparse
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


def main(args):
    mlflow.set_tracking_uri(args.tracking)
    client = MlflowClient()
    run = client.get_run(args.run)
    client.log_artifact(args.run, str(args.onnx), "onnx")
    client.log_artifact(args.run, str(args.onnx.with_name("schema.json")), "onnx")
    client.log_artifact(args.run, str(args.onnx.with_name("onnx-parity.json")), "onnx")
    uri = f"runs:/{args.run}/catboost_ranker"
    model = mlflow.register_model(uri, args.name)
    client.transition_model_version_stage(args.name, model.version, "Staging")
    client.set_registered_model_alias(args.name, "candidate", model.version)
    current = client.get_model_version(args.name, model.version)
    print(f"experiment={run.info.experiment_id} run={args.run}")
    print(f"name={current.name} version={current.version} stage={current.current_stage}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("onnx", type=Path)
    p.add_argument("--tracking", default="http://127.0.0.1:15000")
    p.add_argument("--name", default="avito-orip-catboost-120k")
    main(p.parse_args())
