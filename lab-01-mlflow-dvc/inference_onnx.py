"""Score Avito candidates independently in ONNX Runtime."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def ndcg(frame, scores, cutoff=None):
    labels = frame.target.to_numpy()
    group = frame.feed_id.to_numpy()
    edges = np.r_[0, np.flatnonzero(group[1:] != group[:-1]) + 1, len(group)]
    discounts = 1 / np.log2(np.arange(2, np.diff(edges).max() + 2))
    result = []
    for left, right in zip(edges[:-1], edges[1:]):
        y = labels[left:right]
        rank = np.lexsort((y, -scores[left:right]))
        limit = min(len(y), cutoff or len(y))
        positives = int(y.sum())
        result.append(float(y[rank[:limit]] @ discounts[:limit] /
                            discounts[:min(positives, limit)].sum()) if positives else 1.)
    return float(np.mean(result))


def score(model, frame, names):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    x = frame[names].to_numpy(dtype=np.float32)
    return np.concatenate([session.run(None, {name: x[i:i + 8192]})[0].ravel()
                           for i in range(0, len(x), 8192)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("out/ranker.onnx"))
    parser.add_argument("--schema", type=Path, default=Path("out/schema.json"))
    parser.add_argument("--data", type=Path, default=Path("data/eval/audit.parquet"))
    args = parser.parse_args()
    names = json.loads(args.schema.read_text())
    frame = pd.read_parquet(args.data)
    scores = score(args.model, frame, names)
    print(f"ONNX Runtime | float32[N, {len(names)}] | {len(frame):,} candidates")
    print(f"Feeds: {frame.feed_id.nunique():,} | NDCG: {ndcg(frame, scores):.8f}")
    print("Top 5 candidates in the first feed (ordered by model score):")
    first = np.flatnonzero(frame.feed_id.to_numpy() == frame.feed_id.iloc[0])
    for idx in first[np.argsort(-scores[first], kind="stable")[:5]]:
        print(f"  item={frame.item_id.iloc[idx]} score={scores[idx]:+.7f}")


if __name__ == "__main__":
    main()
