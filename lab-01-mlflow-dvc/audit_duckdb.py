"""Recheck ONNX ranking on Avito validation and persist metrics in DuckDB."""
import argparse
import json
import os
from pathlib import Path
import platform
import time

import duckdb
import numpy as np

from inference_onnx import ndcg, score


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dates", type=Path)
    ap.add_argument("--day", default="2026-09-24")
    ap.add_argument("--database", type=Path, default=Path("out/validation.duckdb"))
    ap.add_argument("--model", type=Path, default=Path("out/ranker.onnx"))
    ap.add_argument("--native", type=Path, default=Path("out/fresh/control.cbm"))
    args = ap.parse_args()
    columns = json.loads(args.model.with_name("schema.json").read_text())
    selected = ", ".join('v."' + name.replace('"', '""') + '"'
                         for name in ["feed_id", "item_id", "target", *columns])
    with duckdb.connect(str(args.database)) as db:
        query = f"SELECT {selected} FROM read_parquet(?) AS v"
        parameters = [str(args.data)]
        if args.dates:
            query += " JOIN read_json_auto(?) AS d USING (feed_id) WHERE d.date = ?"
            parameters += [str(args.dates), args.day]
        query += " ORDER BY v.feed_id, v.item_id"
        frame = db.execute(query, parameters).fetchdf()
        from catboost import CatBoostRanker
        native = CatBoostRanker().load_model(str(args.native))
        start = time.perf_counter()
        reference = native.predict(frame[columns], thread_count=6).astype("float32")
        native_seconds = time.perf_counter() - start
        start = time.perf_counter()
        actual = score(args.model, frame, columns)
        result = {"platform": platform.platform(), "container": os.getenv("AUDIT_CONTAINER"),
                  "duckdb": duckdb.__version__, "rows": len(frame),
                  "feeds": int(frame.feed_id.nunique()), "native_seconds": native_seconds,
                  "onnx_seconds": time.perf_counter() - start,
                  "max_abs_score_error": float(np.max(np.abs(reference - actual)))}
        for k in (None, 10, 30):
            key = "ndcg" if k is None else f"ndcg_at_{k}"
            result[f"native_{key}"] = ndcg(frame, reference, k)
            result[f"onnx_{key}"] = ndcg(frame, actual, k)
            result[f"delta_{key}"] = result[f"onnx_{key}"] - result[f"native_{key}"]
        fields = ", ".join(f'? AS "{k}"' for k in result)
        db.execute(f"CREATE OR REPLACE TABLE verification AS SELECT {fields}",
                   list(result.values()))
        print(json.dumps(result, indent=2))
        if any(abs(v) > 1e-6 for k, v in result.items() if k.startswith("delta_")):
            raise SystemExit("NDCG parity failed")


if __name__ == "__main__":
    main()
