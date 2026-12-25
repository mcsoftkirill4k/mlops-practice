"""Recompute the five existing 120k CatBoost checkpoints on identical Avito feeds."""
import argparse
import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostRanker

from inference_onnx import ndcg

VARIANTS = ("control", "svd", "lightgcn", "content", "ricci")
EXPERIMENT = "Avito - ORIP 120k - Checkpoint comparison"


def main(args):
    frame = pd.read_parquet(args.source / "valid.parquet")
    dates = pd.read_json(args.source / "dates.json", convert_dates=False)
    frame = frame.merge(dates, on="feed_id", validate="many_to_one")
    for feature_file in sorted((args.source / "feature-blocks").glob("*.parquet")):
        extra = pd.read_parquet(feature_file)
        joined = frame.merge(extra, on=["feed_id", "item_id"], how="left",
                             validate="one_to_one", indicator=True)
        if len(extra) != len(frame) or not joined.pop("_merge").eq("both").all():
            raise ValueError(f"Mismatched keys: {feature_file}")
        frame = joined
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for name in VARIANTS:
        original = args.source / "checkpoints" / name
        source = json.loads(original.with_suffix(".json").read_text())
        model = CatBoostRanker().load_model(str(original.with_suffix(".cbm")))
        model.shrink(source["best_tree"])
        path = args.out / f"{name}.cbm"
        model.save_model(str(path))
        names = model.feature_names_
        score = model.predict(frame[names], thread_count=6).astype("float32")
        info = {"name": name, "train_feeds": 120_000, "depth": 6,
                "learning_rate": .05, "trees": model.tree_count_,
                "features": len(names), "feature_names": names,
                "val_rows": len(frame), "val_feeds": int(frame.feed_id.nunique()),
                "curve": source["scores"], "ndcg_full": ndcg(frame, score)}
        for part, day in (("selection", "2026-09-22"), ("audit", "2026-09-24")):
            keep = frame.date.eq(day)
            for cutoff, suffix in ((None, ""), (10, "_at_10"), (30, "_at_30")):
                info[f"ndcg_{part}{suffix}"] = ndcg(frame.loc[keep], score[keep], cutoff)
        results.append(info)
        (args.out / f"{name}.json").write_text(json.dumps(info, indent=2))
        print(name, info["trees"], info["ndcg_selection"], info["ndcg_audit"], flush=True)
    # Export a compact, reproducible DVC slice with all feature families.
    for part, day in (("selection", "2026-09-22"), ("audit", "2026-09-24")):
        f = frame.loc[frame.date.eq(day)]
        ids = f.feed_id.drop_duplicates().sort_values().sample(600, random_state=42)
        f.loc[f.feed_id.isin(ids)].to_parquet(args.out / f"{part}.parquet",
                                             index=False, compression="zstd")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("out/checkpoints"))
    main(parser.parse_args())
