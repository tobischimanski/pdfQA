"""Reasoning ablation table (tab:gpt_oss_reasoning_result_on_syn): gpt-oss low vs medium reasoning.

    python experiments/judge.py run --set syn_medium        # first: judge the medium runs
    python experiments/reasoning_ablation_table.py

Both settings are scored on the questions of the main syn-pdfQA table (tab:full_result_on_syn): the
rows of syn-pdfQA-chatGPT answered by all five models (3,179). The low columns are therefore exactly
the gpt-oss columns of the main table. Mean plain score 1-5, overall and per file type; the change
in parentheses is relative to low. Writes results/qa_judge_syn_medium/reasoning_ablation.csv and
prints the LaTeX rows.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import judge  # noqa: E402

ROOT = judge.ROOT
DATASET = "syn-pdfQA-chatGPT.csv"
MODELS = ["gpt-oss-20b", "gpt-oss-120b"]  # column order of the paper's table
FILE_TYPES = [("financial reports", "financial reporting"), ("research articles", "research article"),
              ("sustainability disclosures", "sustainability disclosure"), ("books", "books")]


def scored(in_dir: Path, pattern: str, out_dir: Path) -> dict:
    """(model, row_id) -> (score, file folder) for answered rows of DATASET that have a score."""
    rows, scores = judge.load_answers(in_dir, pattern), judge.load_scores(out_dir)
    out = {}
    for key, r in rows.items():
        if r["dataset"] == DATASET and not r.get("error") and key in scores:
            out[(r["model"], r["row_id"])] = (scores[key]["score"], common.folder_for(r["file_type"]))
    return out


def main():
    low = scored(ROOT / "results" / "qa_oss_whole", "*__whole.jsonl", ROOT / "results" / "qa_judge")
    med = scored(ROOT / "results" / "qa_oss_whole", "*__whole__medium.jsonl", ROOT / "results" / "qa_judge_syn_medium")
    all_models = {m for m, _ in low}
    shared = {i for _, i in low if all((m, i) in low for m in all_models)}  # rows of the main table
    missing = [(m, i) for m in MODELS for i in shared if (m, i) not in med]
    if missing:
        raise SystemExit(f"{len(missing)} shared rows have no medium score yet (run judge.py run --set syn_medium)")
    print(f"{len(shared)} shared questions ({len(all_models)} models in the main table)\n")

    import pandas as pd

    table = []
    for label, folder in [("overall", None)] + [(lab, f) for f, lab in FILE_TYPES]:
        ids = [i for i in shared if folder is None or low[(MODELS[0], i)][1] == folder]
        row = {"row": label, "n": len(ids)}
        for m in MODELS:
            lo = sum(low[(m, i)][0] for i in ids) / len(ids)
            me = sum(med[(m, i)][0] for i in ids) / len(ids)
            row[f"{m} low"], row[f"{m} medium"], row[f"{m} change %"] = lo, me, 100 * (me / lo - 1)
        table.append(row)
    t = pd.DataFrame(table)
    out = ROOT / "results" / "qa_judge_syn_medium" / "reasoning_ablation.csv"
    t.round(3).to_csv(out, index=False)
    print(t.round(3).to_string(index=False), "\n")

    def cell(r, m):
        return f"{r[f'{m} low']:.3f} & {r[f'{m} medium']:.3f} ({r[f'{m} change %']:+.1f}\\%)"

    print("% LaTeX rows: overall, then file type")
    for r in table:
        name = "overall & --" if r["row"] == "overall" else f"& {r['row']}"
        print(f"{name} & {cell(r, MODELS[0])} & {cell(r, MODELS[1])} \\\\")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
