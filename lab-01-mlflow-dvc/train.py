"""Train short CatBoost residuals on Avito's fixed 120k-feed pool."""
import argparse
import gc
import json
from pathlib import Path
import time

from catboost import CatBoostRanker, Pool, sum_models
import numpy as np
import pandas as pd

from inference_onnx import ndcg

KEYS = ["feed_id", "item_id"]
VARIANTS = ["control", "svd", "lightgcn", "content", "ricci"]


def attach(frame, path, extra):
    df = pd.read_parquet(path, columns=KEYS + extra)
    result = frame.merge(df, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if len(df) != len(frame) or not result.pop("_merge").eq("both").all():
        raise ValueError(f"Candidate keys differ: {path}")
    return result


def train(args):
    start = time.monotonic()
    graph = args.avito / "runs/first-level-graph-120k"
    gnn = args.avito / "runs/gnn-features-120k"
    args.out.mkdir(parents=True, exist_ok=True)
    base = CatBoostRanker().load_model(str(graph / "control/model.cbm"))
    previous = json.loads((graph / "control/metrics.json").read_text())
    base.shrink(previous["best_tree"])
    names = base.feature_names_
    print("Frozen baseline:", base.tree_count_, "trees", flush=True)
    val = pd.read_parquet(args.valid, columns=KEYS + ["target"] + names)
    dates = pd.read_parquet(args.avito / "competition/val/impressions",
                            columns=["feed_id", "timestamp"])
    days = pd.to_datetime(dates.timestamp, unit="s", utc=True).dt.tz_convert("Europe/Moscow")
    date_by_feed = pd.Series(days.dt.strftime("%Y-%m-%d").array, index=dates.feed_id)
    val_day = val.feed_id.map(date_by_feed)
    masks = {"selection": val_day.eq("2026-09-22"), "audit": val_day.eq("2026-09-24")}
    reference = base.predict(val[names], thread_count=args.threads).astype("float32")
    base.save_model(str(args.out / "baseline.cbm"))
    print("Baseline", {k: ndcg(val.loc[m], reference[m]) for k, m in masks.items()}, flush=True)
    core = pd.read_parquet(graph / "train-base.parquet", columns=KEYS + ["target"] + names)
    feeds = core.feed_id.nunique()
    if feeds != 120_000:
        raise ValueError(f"Expected 120,000 train feeds, got {feeds}")
    initial = base.predict(core[names], thread_count=args.threads).astype("float32")
    print(f"Loaded {len(core):,} candidates in {feeds:,} feeds", flush=True)
    # Keep one feature family in RAM at a time; candidate keys must match.
    for variant in VARIANTS:
        tick = time.monotonic()
        if variant == "control":
            t, v, columns = core, val, names
        else:
            root, a, b = ((graph, "ricci-train.parquet", "ricci-val.parquet")
                          if variant == "ricci" else (gnn, "train.parquet", "val.parquet"))
            prefix = variant + "_"
            from pyarrow.parquet import ParquetFile
            extra = [n for n in ParquetFile(root / a).schema_arrow.names if n.startswith(prefix)]
            if not extra:
                raise ValueError(f"No features in {variant}")
            # Reuse the existing offline features and their original split.
            t = attach(core, root / a, extra)
            v = attach(val, root / b, extra)
            columns = names + extra
        fit = Pool(t[columns], label=t.target, group_id=t.feed_id,
                   baseline=initial, thread_count=args.threads)
        fit.quantize(border_count=32)
        print(f"{variant}: quantized {len(t):,} candidates, {len(columns)} features", flush=True)
        del t
        gc.collect()
        residual = CatBoostRanker(loss_function="YetiRank", depth=4, learning_rate=.1,
                                  iterations=args.trees, random_seed=42,
                                  thread_count=args.threads, allow_writing_files=False)
        residual.fit(fit, verbose=1)
        del fit
        scores = (reference.astype("float64") +
                  residual.predict(v[columns], thread_count=args.threads)).astype("float32")
        report = {"name": variant, "train_rows": len(core), "train_feeds": feeds,
                  "val_rows": len(v), "val_feeds": int(v.feed_id.nunique()),
                  "features": len(columns), "feature_names": columns,
                  "residual_trees": args.trees, "depth": 4, "learning_rate": .1,
                  "border_count": 32, "base_trees": base.tree_count_,
                  "seconds": time.monotonic() - tick}
        report["ndcg_full"] = ndcg(v, scores)
        for tag, m in masks.items():
            report[f"baseline_{tag}"] = ndcg(v.loc[m], reference[m])
            for cutoff, suffix in ((None, ""), (10, "_at_10"), (30, "_at_30")):
                report[f"ndcg_{tag}{suffix}"] = ndcg(v.loc[m], scores[m], cutoff)
        try:
            combined = sum_models([base, residual])
            rebuilt = combined.predict(v[columns].iloc[:10000], thread_count=args.threads)
            np.testing.assert_allclose(rebuilt, scores[:10000], atol=5e-7)
            combined.save_model(str(args.out / f"{variant}.cbm"))
            report["combined"] = True
        except Exception as exc:
            report["combined"] = False
            report["combine_error"] = str(exc)
        residual.save_model(str(args.out / f"{variant}-residual.cbm"))
        (args.out / f"{variant}.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        del residual, v, scores
        gc.collect()
    print(f"Finished in {(time.monotonic()-start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avito", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trees", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    train(parser.parse_args())
