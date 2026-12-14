"""Merge the per-(model, dataset) JSONL files and print completion statistics.

No answer-quality metric here (evaluation is a separate step); this only tells you whether
the runs are complete and healthy (errors, truncated contexts, empty predictions, ...).

    python experiments/aggregate.py [--in-dir results/qa_oss]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", default="results/qa_oss")
    args = p.parse_args()

    rows = []
    for path in sorted(Path(args.in_dir).glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:  # noqa: BLE001 - half-written last line
                    continue
    if not rows:
        print("no records found in", args.in_dir)
        return
    df = pd.DataFrame(rows).drop_duplicates(["model", "dataset", "context_mode", "row_id"], keep="last")
    df["empty_prediction"] = df["prediction"].fillna("").str.strip() == ""
    df["context_reduced"] = df["context_fraction"] < 1.0
    df["hit_max_tokens"] = df["finish_reason"] == "length"
    df["has_error"] = df["error"].notna()
    if "gold_in_context" not in df:
        df["gold_in_context"] = None
    df["gold_cut"] = df["gold_in_context"] == False  # noqa: E712 - gold passages removed by the context reduction
    summary = (
        df.groupby(["model", "dataset", "context_mode"])
        .agg(n=("row_id", "size"), errors=("has_error", "sum"), empty=("empty_prediction", "sum"),
             context_reduced=("context_reduced", "sum"), gold_cut=("gold_cut", "sum"), hit_max_tokens=("hit_max_tokens", "sum"),
             mean_prompt_tokens=("prompt_tokens", "mean"), mean_completion_tokens=("completion_tokens", "mean"))
        .round(1)
    )
    print(summary.to_string())
    out_dir = Path(args.in_dir)
    summary.to_csv(out_dir / "summary.csv")
    df.drop(columns=["raw_output"]).to_csv(out_dir / "all_predictions.csv", index=False)
    print(f"\nwrote {out_dir / 'summary.csv'} and {out_dir / 'all_predictions.csv'}")


if __name__ == "__main__":
    main()
