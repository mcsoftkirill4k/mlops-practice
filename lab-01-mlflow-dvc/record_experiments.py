"""Attach reproducible CatBoost runs to the existing Avito MLflow server."""
import argparse
import json
from pathlib import Path
import subprocess

from tracking import log_run


def main(args):
    for path in sorted(args.runs.glob("*.json")):
        info = json.loads(path.read_text(encoding="utf-8-sig"))
        model = path.with_suffix(".cbm")
        if not model.exists() or "ndcg_selection" not in info:
            continue
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip()
        info["dvc_pointer"] = Path("data/eval.dvc").read_text().splitlines()[1].strip()
        info["feature_set"] = info["name"]
        run_id = log_run(args.tracking, args.experiment, info, model)
        print(info["name"], run_id, flush=True)
        (path.with_suffix(".run")).write_text(run_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--tracking", default="http://127.0.0.1:15000")
    parser.add_argument("--experiment", required=True)
    main(parser.parse_args())
