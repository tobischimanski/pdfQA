"""Figure "Model performance on datasets in real-pdfQA" (Figures/dataset_by_model_reduced_v2.pdf).

    python experiments/plot_real_figure.py

Reads results/qa_judge_real/paper_table_shared_rows.csv (written by `judge.py report --set real`:
mean plain score 1-5 per dataset, on the questions answered by all models) and writes to
results/figures/:
  dataset_by_model_reduced_v2.pdf   gpt-oss-120b and llama3.1-8b, as in the paper
  dataset_by_model_v2.pdf           all five models
Same layout as the published figure: bars grouped by model, one colour per dataset, value on top.
"""
from __future__ import annotations

import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# legend order and colours of the published figure (two legend columns: first five, last four)
DATASETS = [("ClimateFinanceBench", "#a9bccc"), ("ClimRetrieve", "#f5a623"), ("FinanceBench", "#7ed96b"),
            ("FinQA", "#cdd5c4"), ("FeTaQA", "#f28cc4"), ("NaturalQuestions", "#a593a6"),
            ("PaperTab", "#fdd3b8"), ("PaperText", "#c7d0ec"), ("Tat-QA", "#e6ebbf")]
LABELS = {"gpt-oss-120b": "gpt-oss-120b", "gpt-oss-20b": "gpt-oss-20b", "qwen3-next": "qwen3-next",
          "gemma3-27b": "gemma3-27b", "llama3.1-8b": "llama3.1-8b"}


def one_decimal(y: float) -> str:
    """Round half up (4.25 -> 4.3), from the 3-decimal value shown in the table."""
    return str(Decimal(f"{y:.3f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def plot(table, models, path: Path, size, font=7):
    """size in inches at print size (one column ~3.1 in, full width ~6.3 in), so fonts print at `font` pt."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": font, "pdf.fonttype": 42})
    scores = table.set_index("row")
    n = len(DATASETS)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=size)
    for j, (name, color) in enumerate(DATASETS):
        xs = [i + (j - (n - 1) / 2) * width for i in range(len(models))]
        ys = [scores.at[name, m] for m in models]
        bars = ax.bar(xs, [y - 1 for y in ys], width * 0.92, bottom=1, color=color, label=name)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y + 0.04, one_decimal(y), ha="center", va="bottom",
                    fontsize=font - 2.5)
    ax.set_xticks(range(len(models)), [LABELS.get(m, m) for m in models])
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(1, 5)
    ax.set_yticks([1 + 0.5 * k for k in range(9)])
    ax.set_ylabel("g-eval score")
    ax.legend(ncol=2, fontsize=font - 2, loc="upper right", frameon=True, handlelength=1.2, columnspacing=0.8,
              borderpad=0.3, labelspacing=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", type=Path, default=ROOT / "results" / "qa_judge_real" / "paper_table_shared_rows.csv")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "figures")
    args = p.parse_args()

    import pandas as pd

    table = pd.read_csv(args.table)
    missing = {d for d, _ in DATASETS} - set(table["row"])
    if missing:
        raise SystemExit(f"datasets missing from {args.table}: {sorted(missing)}")
    plot(table, ["gpt-oss-120b", "llama3.1-8b"], args.out_dir / "dataset_by_model_reduced_v2.pdf",
         size=(3.1, 2.0))
    plot(table, ["gpt-oss-120b", "gpt-oss-20b", "qwen3-next", "gemma3-27b", "llama3.1-8b"],
         args.out_dir / "dataset_by_model_v2.pdf", size=(6.3, 2.3))


if __name__ == "__main__":
    main()
