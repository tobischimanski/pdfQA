"""Parser ablation table (tab:gpt_oss_docling_parser_result_on_syn): PyMuPDF vs Docling text.

    python experiments/judge.py run --set syn_pymupdf
    python experiments/judge.py run --set syn_docling
    python experiments/parser_ablation_table.py

Both parsers are scored on the same questions: those of the main syn-pdfQA table (answered by all
five models, 3,179) whose document has a Docling text and fits the model window with both parsers
for both gpt-oss models. Mean plain score 1-5, overall and per file type; the change in parentheses
is relative to PyMuPDF. Writes results/qa_judge_syn_docling/parser_ablation.csv and prints the
LaTeX rows.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import reasoning_ablation_table as rat  # noqa: E402

ROOT = rat.ROOT
WHOLE = ROOT / "results" / "qa_oss_whole"
PARSERS = {"pymupdf": "qa_judge_syn_pymupdf", "docling": "qa_judge_syn_docling"}


def main():
    main_table = rat.scored(WHOLE, "*__whole.jsonl", ROOT / "results" / "qa_judge")
    all_models = {m for m, _ in main_table}
    shared = {i for _, i in main_table if all((m, i) in main_table for m in all_models)}
    runs = {p: rat.scored(WHOLE, f"*__parsed__{p}.jsonl", ROOT / "results" / out) for p, out in PARSERS.items()}
    if not all(runs.values()):
        raise SystemExit("no scores yet for " + ", ".join(p for p, r in runs.items() if not r))
    ids = sorted(i for i in shared if all((m, i) in runs[p] for p in PARSERS for m in rat.MODELS))
    folder = {i: main_table[(rat.MODELS[0], i)][1] for i in shared}
    print(f"comparable questions: {len(ids)} of the {len(shared)} in the main table "
          f"(the rest: no Docling text, or too long for the window with a parser)")
    print("per file type:", dict(collections.Counter(folder[i] for i in ids)), "\n")

    import pandas as pd

    table = []
    for label, fold in [("overall", None)] + [(lab, f) for f, lab in rat.FILE_TYPES]:
        sel = [i for i in ids if fold is None or folder[i] == fold]
        row = {"row": label, "n": len(sel)}
        for m in rat.MODELS:
            if not sel:
                row[f"{m} pymupdf"] = row[f"{m} docling"] = row[f"{m} change %"] = float("nan")
                continue
            a = sum(runs["pymupdf"][(m, i)][0] for i in sel) / len(sel)
            b = sum(runs["docling"][(m, i)][0] for i in sel) / len(sel)
            row[f"{m} pymupdf"], row[f"{m} docling"], row[f"{m} change %"] = a, b, 100 * (b / a - 1)
        table.append(row)
    t = pd.DataFrame(table)
    out = ROOT / "results" / "qa_judge_syn_docling" / "parser_ablation.csv"
    t.round(3).to_csv(out, index=False)
    print(t.round(3).to_string(index=False), "\n")

    def cell(r, m):
        return f"{r[f'{m} pymupdf']:.3f} & {r[f'{m} docling']:.3f} ({r[f'{m} change %']:+.1f}\\%)"

    print("% LaTeX rows: overall, then file type (n questions in the comment)")
    for r in table:
        name = "overall & --" if r["row"] == "overall" else f"& {r['row']}"
        print(f"{name} & {cell(r, rat.MODELS[0])} & {cell(r, rat.MODELS[1])} \\\\  % n={r['n']}")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
