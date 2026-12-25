"""Create reproducible, complete-feed DVC snapshots from the Avito validation export."""
import argparse
from pathlib import Path

import pandas as pd

DAYS = ("2026-09-22", "2026-09-24")


def prepare(features, dates, target, feeds_per_day):
    frame = pd.read_parquet(features)
    metadata = pd.read_json(dates, convert_dates=False)
    frame = frame.merge(metadata, on="feed_id", validate="many_to_one")
    target.mkdir(parents=True, exist_ok=True)
    for label, date in zip(("selection", "audit"), DAYS):
        partition = frame.loc[frame.date == date]
        keys = partition.feed_id.drop_duplicates().sort_values()
        selected = keys.sample(min(feeds_per_day, len(keys)), random_state=42)
        output = partition.loc[partition.feed_id.isin(selected)].reset_index(drop=True)
        output.to_parquet(target / f"{label}.parquet", index=False, compression="zstd")
        print(f"{label} {date}: {output.feed_id.nunique()} feeds, {len(output)} rows")
    print("Full source:", frame.groupby("date").agg(rows=("target", "size"),
                                                   feeds=("feed_id", "nunique")).to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("dates", type=Path)
    parser.add_argument("--target", type=Path, default=Path("out/snapshots"))
    parser.add_argument("--feeds-per-day", type=int, default=600)
    args = parser.parse_args()
    prepare(args.features, args.dates, args.target, args.feeds_per_day)
