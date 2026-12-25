"""Export an Avito ranker and validate ONNX ranking on unchanged candidates."""
import argparse
import json
from pathlib import Path
import time

from catboost import CatBoostRanker
import numpy as np
import onnx
import pandas as pd

from inference_onnx import ndcg, score


def export(checkpoint, data, destination):
    model = CatBoostRanker().load_model(str(checkpoint))
    names = model.feature_names_
    frame = pd.read_parquet(data)
    started = time.perf_counter()
    reference = model.predict(frame[names], thread_count=6).astype("float32")
    native_seconds = time.perf_counter() - started
    model.save_model(str(destination), format="onnx")
    graph = onnx.load(destination)
    # CatBoost declares [N]; TreeEnsembleRegressor actually returns [N, 1].
    graph.graph.output[0].type.tensor_type.shape.dim.add(dim_value=1)
    onnx.checker.check_model(graph)
    onnx.save(graph, destination)
    started = time.perf_counter()
    actual = score(destination, frame, names)
    onnx_seconds = time.perf_counter() - started
    summary = {"rows": len(frame), "feeds": int(frame.feed_id.nunique()),
               "trees": model.tree_count_, "features": len(names),
               "bytes": destination.stat().st_size, "native_seconds": native_seconds,
               "onnx_seconds": onnx_seconds,
               "max_abs_score_error": float(np.max(np.abs(reference - actual)))}
    for cutoff in (None, 10, 30):
        suffix = f"_at_{cutoff}" if cutoff else ""
        summary[f"native_ndcg{suffix}"] = ndcg(frame, reference, cutoff)
        summary[f"onnx_ndcg{suffix}"] = ndcg(frame, actual, cutoff)
        summary[f"ndcg_delta{suffix}"] = ndcg(frame, actual, cutoff) - ndcg(frame, reference, cutoff)
    report = destination.with_name("onnx-parity.json")
    report.write_text(json.dumps(summary, indent=2))
    destination.with_name("schema.json").write_text(json.dumps(names, indent=2))
    print(json.dumps(summary, indent=2))
    if max(abs(summary[k]) for k in summary if k.startswith("ndcg_delta")) > 1e-6:
        raise SystemExit("ONNX exceeded the NDCG tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("out/ranker.onnx"))
    args = parser.parse_args()
    export(args.checkpoint, args.data, args.output)
