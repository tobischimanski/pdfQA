"""Judge the open-model answers with gpt-6-luna (G-Eval correctness 1-5), via the OpenAI API.

Run from the repo root. Live mode (no queue, standard price):

    python experiments/judge.py run --limit 200   # first check: key, parameters, speed
    python experiments/judge.py run               # everything, 50 parallel requests, resumable
    python experiments/judge.py report

real-pdfQA: build the answers with experiments/prepare_real_judge.py, then add `--set real` to every
command (answers results/qa_oss_real, scores results/qa_judge_real; default is `--set syn`).
`--set syn_medium` judges the gpt-oss medium-reasoning runs (reasoning ablation, experiments/reasoning_ablation_table.py).
`--set syn_docling` / `--set syn_pymupdf` judge the parser ablation runs (experiments/parser_ablation_table.py).
`python experiments/judge.py estimate [--set real]` prints the rows to send and the cost (no API call).

Alternative: Batch API (half price, up to 24 h), in this order:

    python experiments/judge.py prepare          # offline: build request files, print counts + cost estimate
    python experiments/judge.py test             # 5 live requests: checks the key and the parameters
    python experiments/judge.py submit           # upload + create the batches (costs money)
    python experiments/judge.py status           # repeat until all batches are finished
    python experiments/judge.py fetch            # download results -> results/qa_judge/scores.jsonl
    python experiments/judge.py report           # tables per model / dataset

Failed or unparsable requests: run prepare + submit again, only unscored rows are re-sent.
The key is read from apikey.env (or the OPENAI_API_KEY environment variable) and never printed.

Scoring follows syn-pdfQA/04_Difficulty_Filter.py: same prompt, temperature 0, and
geval_weighted = score * probability of the score token. Rows without a prediction
(prompt_too_long, document_not_available; real-pdfQA: no_answer) are not judged. Empty predictions (the model
never produced an answer) are not sent to the API and get score 1.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JUDGE_MODEL = "gpt-6-luna"
ENDPOINT = "/v1/chat/completions"

# verbatim from syn-pdfQA/04_Difficulty_Filter.py (g_eval_prompt); test_judge.py checks this
G_EVAL_PROMPT = """You will be given a question, a proposed answer, and a ground truth answer.

Your task is to rate the correctness of the proposed answer. Please make sure you read and understand these instructions carefully.

Evaluation Criteria:
Correctness (1-5) - This evaluates whether the proposed answer is factually correct based on the ground truth. Your task is to determine if the proposed answer is aligned with and entailed by the ground truth answer.


Evaluation Steps:
1. Read the question and ground truth answer: Understand the key facts and details provided in the ground truth answer that are relevant to the question.
2. Compare the proposed answer to the ground truth answer: Check if the proposed answer is factually accurate, consistent, and aligned with the ground truth answer.
3. Assign a correctness score (1-5):
   - 1: The proposed answer is factually incorrect or contradicts the ground truth.
   - 2: The proposed answer contains multiple factual errors or significant inaccuracies.
   - 3: The proposed answer is partially correct but includes some factual errors or omissions.
   - 4: The proposed answer is mostly correct with minor factual deviations.
   - 5: The proposed answer is fully correct and strictly aligns with the ground truth.


Question:
-----
{Question}
-----

Ground Truth Answer:
-----
{Ground_Truth_Answer}
-----

Proposed Answer:
-----
{Proposed_Answer}
-----

Evaluation Form (output ONLY a single score - nothing else):
- Correctness:
"""

# USD per 1M tokens, Batch API, from developers.openai.com/api/docs/pricing (checked 2026-11-30)
PRICE_IN, PRICE_OUT = 0.05, 0.25
PRICE_DATE = "2026-11-30"
LIVE_FACTOR = 2  # standard (live) prices are twice the Batch prices
# measured on the syn-pdfQA run (35,638 live requests): prompt characters per token, output tokens
CHARS_PER_TOKEN, OUT_TOKENS = 4.66, 4

# answers directory, answers file pattern, scores directory (under results/)
SETS = {"syn": ("qa_oss_whole", "*__whole.jsonl", "qa_judge"),
        "real": ("qa_oss_real", "*__real-pdfQA.jsonl", "qa_judge_real"),
        # reasoning ablation: gpt-oss with medium reasoning on syn-pdfQA-chatGPT (run_qa.py --tag medium)
        "syn_medium": ("qa_oss_whole", "*__whole__medium.jsonl", "qa_judge_syn_medium"),
        # parser ablation: gpt-oss on syn-pdfQA-chatGPT with Docling / PyMuPDF text (run_qa.py --context-mode parsed)
        "syn_docling": ("qa_oss_whole", "*__parsed__docling.jsonl", "qa_judge_syn_docling"),
        "syn_pymupdf": ("qa_oss_whole", "*__parsed__pymupdf.jsonl", "qa_judge_syn_pymupdf")}
# real-pdfQA rows and columns in the order of the paper's table
REAL_SUBSETS = ["ClimRetrieve", "ClimateFinanceBench", "FinQA", "FinanceBench", "FeTaQA", "NaturalQuestions",
                "PaperTab", "PaperText", "Tat-QA"]
MODEL_ORDER = ["gpt-oss-120b", "gpt-oss-20b", "qwen3-next", "gemma3-27b", "llama3.1-8b"]


# ---------------------------------------------------------------- pure helpers
def request_body(question: str, gold: str, proposed: str) -> dict:
    prompt = G_EVAL_PROMPT.format(Question=question, Ground_Truth_Answer=gold, Proposed_Answer=proposed)
    # temperature and logprobs are only accepted by gpt-6-luna with reasoning_effort "none"
    return {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "none",
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 5,
        "max_completion_tokens": 16,
    }


def key_of(rec: dict) -> str:
    return f"{rec['model']}|{rec['dataset']}|{rec['row_id']}"


def parse_response(body: dict) -> dict:
    """Chat Completions response body -> score fields. The output must be a score 1-5, optionally
    echoing the prompt's form line ("- Correctness: 4"); anything else gives score None. The
    probability is taken from the token that holds the digit, not from the echoed prefix."""
    choice = body["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    m = re.fullmatch(r"(?:-\s*)?(?:Correctness:\s*)?([1-5])\.?", text)
    score = int(m.group(1)) if m else None
    prob, top = None, None
    tokens = (choice.get("logprobs") or {}).get("content") or []
    token = next((t for t in tokens if m and t["token"].strip() == m.group(1)), None)
    if token:
        prob = math.exp(token["logprob"])
        top = [[t["token"], round(math.exp(t["logprob"]), 6)] for t in token.get("top_logprobs", [])]
    usage = body.get("usage") or {}
    return {
        "score": score,
        "geval_weighted": score * prob if score is not None and prob is not None else None,
        "score_prob": prob,
        "top_logprobs": top,
        "judge_raw": text,
        "judge_model": body.get("model"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # half-written line from an interrupted run
    return out


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_answers(in_dir: Path, pattern: str = "*__whole.jsonl") -> dict[str, dict]:
    rows: dict[str, dict] = {}
    files = sorted(in_dir.glob(pattern))
    if not files:
        raise SystemExit(f"no {pattern} files in {in_dir}")
    for path in files:
        for r in read_jsonl(path):
            rows[key_of(r)] = r  # newest record per row wins
    return rows


def load_scores(out_dir: Path) -> dict[str, dict]:
    return {s["key"]: s for s in read_jsonl(out_dir / "scores.jsonl") if s.get("score") is not None}


def load_state(out_dir: Path) -> dict:
    p = out_dir / "state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"batches": []}


def save_state(out_dir: Path, state: dict) -> None:
    tmp = out_dir / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, out_dir / "state.json")


def make_client(key_file: Path):
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key and key_file.exists():
        for line in key_file.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "OPENAI_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit(f"no API key: put OPENAI_API_KEY=... into {key_file}")
    try:
        from openai import OpenAI
    except ImportError:
        raise SystemExit("the openai package is missing: pip install openai")
    return OpenAI(api_key=key, max_retries=5)


def pending_rows(rows: dict, scored: dict, in_flight: set):
    """Split the unscored rows into (empty predictions -> score 1 records, rows to send,
    number of rows without a prediction, which are never judged)."""
    empty, todo, skipped = [], [], 0
    for key, r in rows.items():
        if r.get("error"):
            skipped += 1
        elif key in scored or key in in_flight:
            continue
        elif not (r.get("prediction") or "").strip():
            empty.append({"key": key, "score": 1, "geval_weighted": 1.0, "judge_model": None,
                          "judge_raw": "", "source": "empty_prediction"})
        else:
            todo.append((key, r))
    return empty, todo, skipped


def in_flight_keys(out_dir: Path, state: dict) -> set:
    """Rows that sit in a submitted Batch API batch which has not been fetched yet."""
    keys = set()
    for b in state["batches"]:
        if not b.get("fetched"):
            keys |= {r["custom_id"] for r in read_jsonl(out_dir / "requests" / b["request_file"])}
    return keys


def cost_estimate(todo: list) -> tuple[float, float, float]:
    """(input tokens, Batch USD, live USD) for the requests of the given rows."""
    chars = sum(len(request_body(r["question"], r["gold"], r["prediction"])["messages"][0]["content"]) for _, r in todo)
    tokens_in, tokens_out = chars / CHARS_PER_TOKEN, len(todo) * OUT_TOKENS
    batch = (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6
    return tokens_in, batch, batch * LIVE_FACTOR


# ---------------------------------------------------------------- commands
def cmd_estimate(args):
    """Offline and without side effects: what `run` / `prepare` would send and what it costs."""
    rows = load_answers(args.in_dir, args.pattern)
    scored = load_scores(args.out_dir)
    empty, todo, skipped = pending_rows(rows, scored, in_flight_keys(args.out_dir, load_state(args.out_dir)))
    tokens_in, batch, live = cost_estimate(todo)
    print(f"rows: {len(rows)} | not judged (error, e.g. no_answer / prompt_too_long): {skipped} | already scored: "
          f"{len(scored)} | empty -> score 1: {len(empty)} | to send: {len(todo)}")
    for model, n in sorted(collections.Counter(r["model"] for _, r in todo).items()):
        print(f"  {model}: {n}")
    print(f"about {tokens_in / 1e6:.2f}M input + {len(todo) * OUT_TOKENS / 1e6:.3f}M output tokens -> "
          f"live (run) ${live:.2f}, Batch API ${batch:.2f}  (prices of {PRICE_DATE}; check the pricing page)")


def cmd_run(args):
    """Live API with --concurrency parallel requests. Every result is saved as soon as it arrives,
    so the command can be stopped and started again: saved rows are never re-sent."""
    rows = load_answers(args.in_dir, args.pattern)
    scored = load_scores(args.out_dir)
    empty, todo, _ = pending_rows(rows, scored, in_flight_keys(args.out_dir, load_state(args.out_dir)))
    scores_path = args.out_dir / "scores.jsonl"
    append_jsonl(scores_path, empty)
    if args.limit:
        todo = todo[: args.limit]
    print(f"already scored: {len(scored)} | empty -> score 1: {len(empty)} | to send now: {len(todo)} "
          f"| parallel requests: {args.concurrency}", flush=True)
    if not todo:
        return
    client = make_client(args.key_file)

    def call(item):
        key, r = item
        resp = client.chat.completions.create(**request_body(r["question"], r["gold"], r["prediction"]))
        return {"key": key, **parse_response(resp.model_dump()), "source": "live"}

    ok = bad = n_in = n_out = 0
    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=args.concurrency)
    try:
        futures = [pool.submit(call, item) for item in todo]
        for i, future in enumerate(as_completed(futures), 1):
            try:
                result = future.result()
            except Exception as e:  # noqa: BLE001 - one failed row must not stop the run
                bad += 1
                if bad <= 5:
                    print(f"[error] {type(e).__name__}: {str(e)[:300]}", flush=True)
            else:
                append_jsonl(scores_path, [result])  # only this thread writes
                n_in += result["prompt_tokens"] or 0
                n_out += result["completion_tokens"] or 0
                ok += result["score"] is not None
                bad += result["score"] is None
            if ok == 0 and bad >= 20:
                print("20 failures and no success (wrong key, parameters or quota?) -> stopping")
                break
            if i % 500 == 0 or i == len(futures):
                cost = (n_in * PRICE_IN + n_out * PRICE_OUT) * LIVE_FACTOR / 1e6
                print(f"{i}/{len(futures)} done | scored {ok} | failed {bad} | {n_in / 1e6:.2f}M in, "
                      f"{n_out / 1e6:.2f}M out, about ${cost:.2f} | {time.time() - t0:.0f}s", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if bad:
        print(f"{bad} rows have no score yet; run the same command again to retry them")


def cmd_prepare(args):
    rows = load_answers(args.in_dir, args.pattern)
    scored = load_scores(args.out_dir)
    state = load_state(args.out_dir)
    req_dir = args.out_dir / "requests"
    req_dir.mkdir(parents=True, exist_ok=True)
    submitted = {b["request_file"] for b in state["batches"]}
    for old in req_dir.glob("*.jsonl"):
        if old.name not in submitted:
            old.unlink()  # never sent -> rebuilt below
    in_flight = in_flight_keys(args.out_dir, state)

    empty, todo, skipped = pending_rows(rows, scored, in_flight)
    append_jsonl(args.out_dir / "scores.jsonl", empty)
    groups = {}
    for key, r in todo:
        groups.setdefault((r["model"], Path(r["dataset"]).stem), []).append((key, r))

    run = len(state["batches"])
    total = 0
    for (model, ds), items in sorted(groups.items()):
        for part in range(0, len(items), args.batch_size):
            chunk = items[part:part + args.batch_size]
            path = req_dir / f"{model}__{ds}__r{run:03d}_p{part // args.batch_size:02d}.jsonl"
            lines = []
            for key, r in chunk:
                body = request_body(r["question"], r["gold"], r["prediction"])
                lines.append({"custom_id": key, "method": "POST", "url": ENDPOINT, "body": body})
            append_jsonl(path, lines)
            total += len(lines)
            print(f"  {path.name}: {len(lines)} requests, {path.stat().st_size / 1e6:.1f} MB")
    print(f"rows: {len(rows)} | without prediction (not judged): {skipped} | already scored: {len(scored)} "
          f"| in unfetched batches: {len(in_flight)} | empty -> score 1: {len(empty)} | to send: {total}")
    tokens_in, batch, _ = cost_estimate(todo)
    print(f"estimate: {tokens_in / 1e6:.2f}M input tokens, about ${batch:.2f} at Batch prices of {PRICE_DATE} "
          f"(check the current pricing page)")


def cmd_test(args):
    files = sorted((args.out_dir / "requests").glob("*.jsonl"))
    if not files:
        raise SystemExit("run `prepare` first")
    client = make_client(args.key_file)
    sample = [read_jsonl(f)[0] for f in files][: args.n]
    ok = 0
    for req in sample:
        resp = client.chat.completions.create(**req["body"])
        res = parse_response(resp.model_dump())
        ok += res["score"] is not None and res["score_prob"] is not None
        print(f"{req['custom_id']}: raw={res['judge_raw']!r} score={res['score']} prob={res['score_prob']} "
              f"model={res['judge_model']} tokens={res['prompt_tokens']}+{res['completion_tokens']}")
    print(f"{ok}/{len(sample)} gave a parsable score with logprobs" + ("" if ok == len(sample) else "  <-- do NOT submit yet"))


def cmd_submit(args):
    client = make_client(args.key_file)
    state = load_state(args.out_dir)
    done = {b["request_file"] for b in state["batches"]}
    todo = [f for f in sorted((args.out_dir / "requests").glob("*.jsonl")) if f.name not in done]
    if args.max_batches:
        todo = todo[: args.max_batches]
    if not todo:
        print("nothing to submit (run `prepare` first)")
        return
    for path in todo:
        with open(path, "rb") as f:
            uploaded = client.files.create(file=f, purpose="batch")
        batch = client.batches.create(input_file_id=uploaded.id, endpoint=ENDPOINT, completion_window="24h")
        state["batches"].append({"id": batch.id, "request_file": path.name, "fetched": False})
        save_state(args.out_dir, state)  # after every batch, so a crash cannot cause double submission
        print(f"submitted {path.name} -> {batch.id}")


def cmd_status(args):
    client = make_client(args.key_file)
    for b in load_state(args.out_dir)["batches"]:
        if b.get("fetched"):
            print(f"{b['request_file']}: fetched")
            continue
        info = client.batches.retrieve(b["id"])
        c = info.request_counts
        errors = "; ".join(f"{e.code}: {e.message}" for e in (info.errors.data if info.errors else []) or [])
        print(f"{b['request_file']}: {info.status} ({c.completed}/{c.total} done, {c.failed} failed) {errors}")


def cmd_fetch(args):
    client = make_client(args.key_file)
    state = load_state(args.out_dir)
    for b in state["batches"]:
        if b.get("fetched"):
            continue
        info = client.batches.retrieve(b["id"])
        if info.status not in ("completed", "failed", "expired", "cancelled"):
            print(f"{b['request_file']}: still {info.status}")
            continue
        scores, failed = [], 0
        if info.output_file_id:
            text = client.files.content(info.output_file_id).text
            raw_path = args.out_dir / "raw" / f"{b['id']}.jsonl"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(text, encoding="utf-8")
            for line in text.splitlines():
                item = json.loads(line)
                resp = item.get("response") or {}
                if resp.get("status_code") != 200:
                    failed += 1
                    continue
                res = parse_response(resp["body"])
                failed += res["score"] is None
                scores.append({"key": item["custom_id"], **res, "source": b["id"]})
        append_jsonl(args.out_dir / "scores.jsonl", scores)
        b["fetched"] = True
        b["final_status"] = info.status
        save_state(args.out_dir, state)
        n_req = len(read_jsonl(args.out_dir / "requests" / b["request_file"]))
        n_ok = sum(s["score"] is not None for s in scores)
        print(f"{b['request_file']}: {info.status}, {n_ok}/{n_req} scored, {failed} bad responses")
    missing = len([1 for k, r in load_answers(args.in_dir, args.pattern).items() if not r.get("error")]) - len(load_scores(args.out_dir))
    print(f"answered rows still without a score: {missing}" + ("  (run prepare + submit again after all batches are fetched)" if missing else ""))


def cmd_report(args):
    import pandas as pd

    rows = load_answers(args.in_dir, args.pattern)
    scores = load_scores(args.out_dir)
    recs = []
    for key, r in rows.items():
        if r.get("error"):
            continue
        s = scores.get(key)
        recs.append({"model": r["model"], "dataset": r["dataset"], "row_id": r["row_id"], "answer_type": r["answer_type"],
                     "subset": r.get("subset", ""),
                     "file_name": r["file_name"], "question": r["question"], "gold": r["gold"], "prediction": r["prediction"],
                     "score": s and s["score"], "geval_weighted": s and s["geval_weighted"]})
    df = pd.DataFrame(recs)
    df["score"] = pd.to_numeric(df["score"])
    df["geval_weighted"] = pd.to_numeric(df["geval_weighted"])
    missing = int(df["score"].isna().sum())
    if missing:
        print(f"WARNING: {missing} answered rows have no score yet; the tables below are incomplete\n")

    n_models = df.groupby("dataset")["model"].nunique()
    per_row = df.dropna(subset=["score"]).groupby(["dataset", "row_id"])["model"].nunique()
    shared = {k for k, v in per_row.items() if v == n_models[k[0]]}
    df["shared"] = [(d, i) in shared for d, i in zip(df["dataset"], df["row_id"])]

    def table(x, by):
        return (x.dropna(subset=["score"]).groupby(by)
                .agg(n=("score", "size"), mean_score=("score", "mean"), mean_weighted=("geval_weighted", "mean"),
                     pct_5=("score", lambda s: 100 * (s == 5).mean()), pct_4_or_5=("score", lambda s: 100 * (s >= 4).mean()),
                     pct_1=("score", lambda s: 100 * (s == 1).mean()))
                .round(2).reset_index())

    out = {
        "summary_shared_rows": table(df[df["shared"]], ["dataset", "model"]),
        "summary_all_answered_rows": table(df, ["dataset", "model"]),
    }
    if df["answer_type"].astype(bool).any():
        out["by_answer_type_shared_rows"] = table(df[df["shared"]], ["dataset", "answer_type", "model"])
    if df["subset"].astype(bool).any():  # real-pdfQA: one table row per source dataset
        out["by_subset_shared_rows"] = table(df[df["shared"]], ["dataset", "subset", "model"])
        out["paper_table_shared_rows"] = paper_table(df[df["shared"]])
    for name, t in out.items():
        t.to_csv(args.out_dir / f"{name}.csv", index=False)
        print(f"== {name}\n{t.to_string(index=False)}\n")
    df.to_csv(args.out_dir / "all_scored.csv", index=False)
    print(f"written to {args.out_dir}")


def paper_table(df):
    """Mean plain score (1-5) over the given rows: overall (mean over questions) + one row per
    real-pdfQA dataset; models as columns, in the paper's order."""
    import pandas as pd

    df = df.dropna(subset=["score"])
    models = [m for m in MODEL_ORDER if m in set(df["model"])] + sorted(set(df["model"]) - set(MODEL_ORDER))
    subsets = [s for s in REAL_SUBSETS if s in set(df["subset"])] + sorted(set(df["subset"]) - set(REAL_SUBSETS))
    rows = [("overall", df)] + [(s, df[df["subset"] == s]) for s in subsets]
    t = pd.DataFrame([{"row": name, "n_questions": part["row_id"].nunique(),
                       **{m: part.loc[part["model"] == m, "score"].mean() for m in models}} for name, part in rows])
    return t.round(3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "estimate", "prepare", "test", "submit", "status", "fetch", "report"])
    p.add_argument("--set", choices=sorted(SETS), default="syn", help="syn-pdfQA (default) or real-pdfQA")
    p.add_argument("--in-dir", type=Path, default=None, help="answers directory (default: from --set)")
    p.add_argument("--out-dir", type=Path, default=None, help="scores directory (default: from --set)")
    p.add_argument("--key-file", type=Path, default=ROOT / "apikey.env")
    p.add_argument("--batch-size", type=int, default=5000, help="requests per batch (prepare)")
    p.add_argument("--max-batches", type=int, default=None, help="submit only the next N batches")
    p.add_argument("-n", type=int, default=5, help="number of live requests for `test`")
    p.add_argument("--concurrency", type=int, default=50, help="parallel live requests (run)")
    p.add_argument("--limit", type=int, default=None, help="only send the next N rows (run)")
    args = p.parse_args()
    in_name, args.pattern, out_name = SETS[args.set]
    args.in_dir = args.in_dir or ROOT / "results" / in_name
    args.out_dir = args.out_dir or ROOT / "results" / out_name
    args.out_dir.mkdir(parents=True, exist_ok=True)
    {"run": cmd_run, "estimate": cmd_estimate, "prepare": cmd_prepare, "test": cmd_test, "submit": cmd_submit, "status": cmd_status,
     "fetch": cmd_fetch, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
