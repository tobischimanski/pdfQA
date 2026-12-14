"""Build the real-pdfQA judge input: one answers file per model, with the gold answer attached.

    python experiments/prepare_real_judge.py                      # all five models
    python experiments/prepare_real_judge.py --skip llama3.1-8b   # e.g. while an answer file is incomplete
    python experiments/judge.py estimate --set real               # then judge exactly like syn-pdfQA
    python experiments/judge.py run --set real
    python experiments/judge.py report --set real

Inputs (repo root):
  real-pdfQA-prompts.jsonl.gz   the 1,824 prompts of the real-pdfQA run (experiments/extract_real_prompts.py)
  real-pdfQA.parquet            gold answers (2,041 rows: dataset, file_name, question, answer, source_text)
  results/qa_oss/{gpt-oss-120b,gpt-oss-20b,llama3.1-8b}__real-pdfQA-prompts__prompts.jsonl
      our runs (experiments/run_qa.py --context-mode prompts; gpt-oss with reasoning low)
  real-pdfQA/all_answers_Real_{Qwen3-Next,gemma3-27b}.json   earlier run, same prompts
Output: results/qa_oss_real/<model>__real-pdfQA.jsonl and gold_alignment.csv.

Gold join. The answer files carry no ids and are not in parquet order, so every prompt is matched
in two steps; the script stops if a step is not one-to-one:
1. Document: the document text inside the prompt is compared with the parsed gold files
   (real-pdfQA/01.1_Input_Files_Non_PDF/<dataset>/<file_name>__pymupdf.txt of the HF dataset,
   downloaded once into --docs-dir). A document is accepted only if exactly one gold file of the
   prompt's dataset has the identical text (read as text, i.e. with line endings normalized; this
   holds for all 490 documents) and that file holds all questions asked about the document.
2. Row: (dataset, file_name, question). The source datasets ask some questions twice about the
   same file with different gold answers; such prompts are identical, so they are paired with
   the gold rows in file order (counted in the printout).

Empty answers: they count as wrong answers (the judge gives score 1), except for the models in
--empty-not-answered (default gemma3-27b: the earlier run returned nothing for 168 mostly very long
documents). Those rows get error "no_answer" and are left out, like prompt_too_long rows, so they
also drop out of the rows shared by all models.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from download_docs import DATASET_REVISION  # noqa: E402  (pinned pdfqa/pdfQA-Benchmark revision)

ROOT = Path(__file__).resolve().parent.parent
DOC_URL = "https://huggingface.co/datasets/{repo}/resolve/{rev}/real-pdfQA/01.1_Input_Files_Non_PDF/{path}"

# dataset keys of the answer files -> dataset names of real-pdfQA.parquet (and of the paper)
SUBSET = {"FinQA": "FinQA", "FinanceBench": "FinanceBench", "ClimateFinanceBench": "ClimateFinanceBench",
          "ClimRetrieve": "ClimRetrieve", "UDA_feta": "FeTaQA", "UDA_nq": "NaturalQuestions",
          "UDA_papertab": "PaperTab", "UDA_papertext": "PaperText", "UDA_tat": "Tat-QA"}

# model name (as in experiments/models.py) -> answers file
# (the earlier Llama answers, real-pdfQA/all_answers_Real_llama3-8b.json, had a bug: Llama is rerun)
NEW_RUNS = {m: f"results/qa_oss/{m}__real-pdfQA-prompts__prompts.jsonl"
            for m in ("gpt-oss-120b", "gpt-oss-20b", "llama3.1-8b")}
OLD_RUNS = {"qwen3-next": "real-pdfQA/all_answers_Real_Qwen3-Next.json",
            "gemma3-27b": "real-pdfQA/all_answers_Real_gemma3-27b.json"}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def doc_path(docs_dir: Path, subset: str, file_name: str) -> Path:
    return docs_dir / subset / f"{file_name}__pymupdf.txt"


def download_gold_docs(gold, docs_dir: Path, repo=common.HF_DATASET_REPO, rev=DATASET_REVISION) -> None:
    """Fetch the parsed text of every gold file that is not in docs_dir yet (public dataset)."""
    todo = [(s, f) for s, f in gold[["dataset", "file_name"]].drop_duplicates().itertuples(index=False)
            if not doc_path(docs_dir, s, f).exists()]
    if not todo:
        return
    print(f"downloading {len(todo)} parsed gold documents -> {docs_dir}", flush=True)

    def get(item):
        subset, file_name = item
        url = DOC_URL.format(repo=repo, rev=rev, path=urllib.parse.quote(f"{subset}/{file_name}__pymupdf.txt"))
        data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "pdfqa-eval"}), timeout=120).read()
        dst = doc_path(docs_dir, subset, file_name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dst)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(get, todo))


def identify_documents(prompts, contexts: dict, gold, docs_dir: Path) -> dict:
    """(ctx_id, subset) -> file_name. Raises if a document has no unique gold file."""
    texts = {}
    for subset, file_name in gold[["dataset", "file_name"]].drop_duplicates().itertuples(index=False):
        p = doc_path(docs_dir, subset, file_name)
        if not p.exists():
            raise SystemExit(f"missing parsed gold document {p} (run without --no-download)")
        texts[(subset, file_name)] = p.read_text(encoding="utf-8")
    by_hash = collections.defaultdict(list)
    for (subset, file_name), text in texts.items():
        by_hash[(subset, sha(text))].append(file_name)
    questions = gold.groupby(["dataset", "file_name"])["question"].agg(set).to_dict()

    found, problems = {}, []
    for (cid, source), rows in prompts.groupby(["ctx_id", "source_dataset"]):
        subset, asked = SUBSET[source], set(rows["question"])
        text = contexts[cid].replace("\r\n", "\n").replace("\r", "\n")  # as read_text() does
        cands = [f for f in by_hash.get((subset, sha(text)), []) if asked <= questions[(subset, f)]]
        if len(cands) != 1:
            problems.append(f"{subset} document {cid} ({len(text)} chars, {len(rows)} questions): "
                            f"gold file candidates {cands}")
            continue
        found[(cid, subset)] = cands[0]
    if problems:
        raise SystemExit("documents without a unique gold file:\n  " + "\n  ".join(problems))
    return found


def align_gold(prompts, contexts: dict, gold, docs_dir: Path):
    """One gold row per prompt row -> DataFrame indexed by row_id."""
    import pandas as pd

    docs = identify_documents(prompts, contexts, gold, docs_dir)
    gold = gold.reset_index(drop=True)
    pool = collections.defaultdict(list)  # (subset, file, question) -> gold positions in file order
    for i, (subset, file_name, question) in enumerate(gold[["dataset", "file_name", "question"]].itertuples(index=False)):
        pool[(subset, file_name, question)].append(i)

    rows, problems = [], []
    keyed = collections.defaultdict(list)
    for r in prompts.sort_values("row_id").itertuples():
        subset = SUBSET[r.source_dataset]
        keyed[(subset, docs[(r.ctx_id, subset)], r.question)].append(r)
    for key, items in keyed.items():
        cands = pool[key]
        if len(items) > len(cands):
            problems.append(f"{key}: {len(items)} prompts but {len(cands)} gold rows")
            continue
        for r, g in zip(items, cands):  # duplicates: identical prompts, paired in file order
            rows.append({"row_id": r.row_id, "source_dataset": r.source_dataset, "source_index": r.source_index,
                         "subset": key[0], "file_name": key[1], "question": r.question, "gold_index": g,
                         "gold": gold.at[g, "answer"], "same_question_rows": len(cands)})
    if problems:
        raise SystemExit("gold rows could not be paired:\n  " + "\n  ".join(problems))
    out = pd.DataFrame(rows).set_index("row_id").sort_index()
    if len(out) != len(prompts) or out["gold_index"].duplicated().any():
        raise SystemExit("gold alignment is not one-to-one")
    return out


def load_new_run(path: Path, model: str, prompts) -> dict:
    """run_qa.py output -> {row_id: (prediction, error)}; newest record per row wins."""
    if not path.exists():
        raise SystemExit(f"{model}: {path} not found")
    recs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["row_id"]] = r
    by_id = prompts.set_index("row_id")
    if set(recs) != set(by_id.index):
        raise SystemExit(f"{model}: {path} has {len(recs)} rows, expected {len(by_id)}")
    for rid, r in recs.items():
        if r["question"] != by_id.at[rid, "question"] or r.get("model") != model:
            raise SystemExit(f"{model}: row {rid} of {path} does not belong to this prompts file / model")
    return {rid: (r.get("prediction") or "", r.get("error")) for rid, r in recs.items()}


def load_old_run(path: Path, model: str, prompts, contexts: dict) -> dict:
    """Earlier answer file {dataset: [prompts, answers]} -> {row_id: (prediction, None)}; every prompt
    must be byte-identical to the prompts file, so row ids are positions in file order."""
    if not path.exists():
        raise SystemExit(f"{model}: {path} not found")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SystemExit(f"{model}: {path} is not complete JSON ({path.stat().st_size / 1e6:.0f} MB, {e}); "
                         "copy it again, or leave the model out with --skip") from None
    expected = prompts.sort_values("row_id")
    out, row_id = {}, 0
    for dataset, (msgs, answers) in data.items():
        if len(msgs) != len(answers):
            raise SystemExit(f"{model}: {dataset} has {len(msgs)} prompts but {len(answers)} answers")
        for i, (m, a) in enumerate(zip(msgs, answers)):
            if row_id >= len(expected):
                raise SystemExit(f"{model}: more prompts than in the prompts file")
            e = expected.iloc[row_id]
            if (e.source_dataset, e.source_index) != (dataset, i) or \
                    m[0]["content"] != e.prefix + contexts[e.ctx_id] + e.suffix:
                raise SystemExit(f"{model}: prompt {dataset}[{i}] differs from the prompts file")
            out[int(e.row_id)] = (a or "", None)
            row_id += 1
    if row_id != len(expected):
        raise SystemExit(f"{model}: {row_id} prompts, expected {len(expected)}")
    return out


def build_records(model: str, answers: dict, aligned, empty_is_not_answered: bool):
    """Judge input records (judge.py format) + counts of empty answers and errors."""
    records, counts = [], collections.Counter()
    for rid, a in aligned.iterrows():
        prediction, error = answers[rid]
        if not error and not prediction.strip():
            counts["empty"] += 1
            if empty_is_not_answered:
                error = "no_answer"
        if error:
            counts[error] += 1
        records.append({"model": model, "dataset": "real-pdfQA", "row_id": int(rid), "subset": a.subset,
                        "source_dataset": a.source_dataset, "source_index": int(a.source_index),
                        "file_name": a.file_name, "answer_type": "", "question": a.question, "gold": a.gold,
                        "prediction": prediction, "error": error})
    return records, counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", type=Path, default=ROOT / "real-pdfQA-prompts.jsonl.gz")
    p.add_argument("--gold", type=Path, default=ROOT / "real-pdfQA.parquet")
    p.add_argument("--docs-dir", type=Path, default=ROOT / "results" / "real_docs")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "qa_oss_real")
    p.add_argument("--skip", nargs="*", default=[], help="models to leave out")
    p.add_argument("--empty-not-answered", nargs="*", default=["gemma3-27b"],
                   help="models whose empty answers are left out instead of scored 1")
    p.add_argument("--no-download", action="store_true", help="do not fetch missing gold documents")
    args = p.parse_args()

    import pandas as pd

    prompts, contexts = common.load_prompts(args.prompts)
    gold = pd.read_parquet(args.gold)
    if not args.no_download:
        download_gold_docs(gold, args.docs_dir)
    aligned = align_gold(prompts, contexts, gold, args.docs_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    aligned.drop(columns=["gold"]).to_csv(args.out_dir / "gold_alignment.csv")
    dup = aligned[aligned["same_question_rows"] > 1]
    print(f"gold aligned for {len(aligned)} prompts on {aligned.groupby(['subset', 'file_name']).ngroups} "
          f"(dataset, document) pairs, all with identical document text | rows whose question occurs more than once in its file: {len(dup)} "
          f"({dup.groupby(['subset', 'file_name', 'question'])['gold'].nunique().gt(1).sum()} groups with different gold answers)")

    for model in [m for m in [*NEW_RUNS, *OLD_RUNS] if m not in args.skip]:
        if model in NEW_RUNS:
            answers = load_new_run(ROOT / NEW_RUNS[model], model, prompts)
        else:
            answers = load_old_run(ROOT / OLD_RUNS[model], model, prompts, contexts)
        records, counts = build_records(model, answers, aligned, model in args.empty_not_answered)
        path = args.out_dir / f"{model}__real-pdfQA.jsonl"
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        tmp.replace(path)
        print(f"{model}: {len(records)} rows -> {path.name} | {dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
