"""Run one open-source model over one QA csv with vLLM (greedy decoding), resumable.

    python experiments/run_qa.py --model llama3.1-8b --dataset syn-pdfQA-chatGPT.csv \
        --context-mode whole --docs-dir <docs-dir>

Output: <out-dir>/<model>__<dataset>__<context-mode>.jsonl (one record per question,
appended per document; finished row_ids are skipped on restart) plus a .meta.<jobid>.json.

"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from models import LLAMA_DATE_STRING, MODELS, PINNED_DATE  # noqa: E402

RESERVE_TOKENS = 2048  # room for chat-template overhead + question + guideline


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--dataset", required=True, help="path to syn-pdfQA-*.csv")
    p.add_argument("--out-dir", default="results/qa_oss")
    p.add_argument("--context-mode", choices=["whole", "full", "source_text", "prompts", "parsed"], default="whole",
                   help="whole: the entire document, never shortened; a document that does not fit the model window is recorded as error=prompt_too_long. "
                        "full: legacy, randomly drops chunks of too-long documents (earlier runs). "
                        "source_text: only the gold passages from the csv (oracle context). "
                        "prompts: --dataset is a prompts file from extract_real_prompts.py; its user messages are used verbatim. "
                        "parsed: the whole document as parsed from its PDF (--docs-dir holds <doc>.txt from prepare_parsed_docs.py, "
                        "e.g. Docling or PyMuPDF); documents without a text are recorded as error=document_not_available")
    p.add_argument("--docs-dir", default=None, help="needed for --context-mode whole/full/parsed")
    p.add_argument("--tp", type=int, default=None, help="tensor parallel size (= #GPUs)")
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--reasoning-effort", default=None, help="gpt-oss only: low|medium|high")
    p.add_argument("--gpu-mem-util", type=float, default=0.90)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke test)")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--temperature", type=float, default=None, help="default: the model's value in models.py")
    p.add_argument("--tag", default="", help="suffix for the output file name, to keep a different configuration apart")
    p.add_argument("--retry-truncated", action="store_true",
                   help="regenerate rows whose earlier record hit a smaller token cap than the current max_new_tokens")
    return p.parse_args()


def pin_template_date(date_iso: str) -> None:
    """Chat templates (gpt-oss, Llama 3.2+) may call strftime_now(); pin it so reruns give
    byte-identical prompts."""
    pinned = dt.date.fromisoformat(date_iso)

    class _PinnedDatetime(dt.datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: D102
            return cls(pinned.year, pinned.month, pinned.day)

    try:
        from transformers.utils import chat_template_utils as ctu

        # transformers >= 5 defines strftime_now() *inside* _compile_jinja_template and calls
        # datetime.now() via the module-level name, looked up at call time -> swap that name.
        # (The smoke test showed that replacing ctu.strftime_now has no effect.)
        ctu.datetime = _PinnedDatetime
        ctu.strftime_now = lambda fmt: pinned.strftime(fmt)  # older transformers
    except Exception as e:  # noqa: BLE001
        print(f"[warn] could not pin strftime_now: {e}", flush=True)


def assert_no_todays_date(rendered: str) -> None:
    today = dt.date.today()
    if today.isoformat() == PINNED_DATE:
        return
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%B %d, %Y"):
        if today.strftime(fmt) in rendered:
            raise RuntimeError(f"today's date leaked into the chat template ({fmt}); prompts would not be reproducible")


def visible_gpu_count() -> int:
    """Count GPUs without initialising CUDA in this process (initialising it before vLLM
    forks its workers can break them). Slurm's cgroup limits what nvidia-smi lists."""
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL)
        return sum(1 for line in out.splitlines() if line.startswith("GPU "))
    except Exception:  # noqa: BLE001
        return 0


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main():
    args = parse_args()
    cfg = dict(MODELS[args.model])
    tp = args.tp or cfg["tp"]
    max_model_len = args.max_model_len or cfg["max_model_len"]
    max_new_tokens = args.max_new_tokens or cfg["max_new_tokens"]
    template_kwargs = dict(cfg["template_kwargs"])
    if args.reasoning_effort:
        template_kwargs["reasoning_effort"] = args.reasoning_effort
    if args.context_mode in ("whole", "full", "parsed") and not args.docs_dir:
        sys.exit("--docs-dir is required for --context-mode whole/full/parsed")

    dataset_name = Path(args.dataset).name.removesuffix(".gz").removesuffix(".jsonl").removesuffix(".csv")
    out_dir = Path(args.out_dir)
    out_path = out_dir / f"{args.model}__{dataset_name}__{args.context_mode}{('__' + args.tag) if args.tag else ''}.jsonl"
    temperature = cfg["temperature"] if args.temperature is None else args.temperature

    prompt_contexts = None
    if args.context_mode == "prompts":
        df, prompt_contexts = common.load_prompts(args.dataset)
    else:
        df = common.load_dataset(args.dataset)
    df = df.sort_values(["file_name", "row_id"], kind="stable")  # same document -> adjacent -> prefix cache hits
    if args.limit:
        df = df.head(args.limit)
    done = common.read_done_ids(out_path, max_new_tokens if args.retry_truncated else None)
    todo = df[~df["row_id"].isin(done)]
    print(f"[info] {len(df)} rows selected, {len(done)} already done, {len(todo)} to do -> {out_path}", flush=True)
    if todo.empty:
        return

    # heavy imports only now, so --help and the unit tests work without vLLM
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    n_gpu = visible_gpu_count()
    print(f"[info] vllm={vllm.__version__} transformers={transformers.__version__} torch={torch.__version__} gpus={n_gpu}", flush=True)
    if n_gpu != tp:
        sys.exit(f"tensor_parallel_size={tp} but {n_gpu} GPU(s) visible: request --gpus=A100:{tp}")

    pin_template_date(PINNED_DATE)
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])

    def render_ids(user: str):
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            date_string=LLAMA_DATE_STRING,
            **template_kwargs,
        )
        # the template already contains BOS & co -> add_special_tokens=False avoids a double BOS
        return rendered, tok(rendered, add_special_tokens=False)["input_ids"]

    budget = max_model_len - max_new_tokens - RESERVE_TOKENS
    llm = LLM(
        model=cfg["hf_id"],
        revision=cfg["revision"],
        tokenizer=cfg["hf_id"],
        tokenizer_revision=cfg["revision"],
        tensor_parallel_size=tp,
        max_model_len=max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_caching=not args.no_prefix_caching,
        max_num_seqs=args.max_num_seqs,
        seed=args.seed,
        **cfg["llm_kwargs"],
    )
    sp_kwargs = dict(temperature=temperature, top_p=1.0, max_tokens=max_new_tokens, seed=args.seed)
    if cfg["family"] == "gptoss":
        sp_kwargs.update(skip_special_tokens=False, stop=["<|return|>", "<|call|>"])
    sampling = SamplingParams(**sp_kwargs)

    meta = dict(
        model=args.model, hf_id=cfg["hf_id"], revision=cfg["revision"], dataset=args.dataset,
        context_mode=args.context_mode, tp=tp, max_model_len=max_model_len, max_new_tokens=max_new_tokens,
        template_kwargs=template_kwargs, sampling=sp_kwargs, prefix_caching=not args.no_prefix_caching,
        vllm=vllm.__version__, transformers=transformers.__version__, torch=torch.__version__,
        git_commit=git_commit(), slurm_job_id=os.environ.get("SLURM_JOB_ID", "local"),
        pinned_date=PINNED_DATE, started=dt.datetime.now().isoformat(timespec="seconds"),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"{out_path.stem}.meta.{meta['slurm_job_id']}.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    printed_example = False
    t0 = time.time()
    n_written = 0
    groups = list(todo.groupby("file_name", sort=True))
    for g_i, (file_name, rows) in enumerate(groups):
        records, gen_rows, gen_ids = [], [], []

        # ---- context for this document -------------------------------------------------
        doc_context, fraction, doc_error, kept_ids = None, 1.0, None, set()
        doc_too_long = False
        if args.context_mode in ("whole", "full"):
            path = common.find_doc_path(args.docs_dir, rows["file_type"].iloc[0], file_name)
            if path is None:
                doc_error = "document_not_available"
            else:
                chunks, chunk_ids = common.load_chunks_with_ids(path)
                counts = [len(x) for x in tok(chunks, add_special_tokens=False)["input_ids"]]
                if args.context_mode == "whole":
                    keep, fraction = list(range(len(chunks))), 1.0  # never drop anything
                    # skip building prompts for documents that obviously cannot fit (avoids tokenising multi-million-token books once per row)
                    doc_too_long = sum(counts) > max_model_len
                else:
                    keep, fraction = common.select_chunks(counts, budget)
                kept_ids = {chunk_ids[i] for i in keep}
                doc_context = common.CHUNK_SEPARATOR.join(chunks[i] for i in keep)
        elif args.context_mode == "prompts":
            doc_context = prompt_contexts[file_name]
            doc_too_long = len(tok(doc_context, add_special_tokens=False)["input_ids"]) > max_model_len
        elif args.context_mode == "parsed":
            path = common.parsed_doc_path(args.docs_dir, file_name)
            if path is None:
                doc_error = "document_not_available"
            else:
                doc_context = path.read_text(encoding="utf-8")
                doc_too_long = len(tok(doc_context, add_special_tokens=False)["input_ids"]) > max_model_len

        for row in rows.itertuples(index=False):
            extra = ({"source_dataset": row.source_dataset, "source_index": int(row.source_index)}
                     if args.context_mode == "prompts" else {})
            base = dict(
                row_id=int(row.row_id), dataset=Path(args.dataset).name, model=args.model, hf_id=cfg["hf_id"],
                revision=cfg["revision"], context_mode=args.context_mode, file_name=file_name,
                file_type=row.file_type, answer_type=row.answer_type, question=row.question, gold=row.answer,
                context_fraction=fraction, max_new_tokens=max_new_tokens, temperature=temperature, reasoning_effort=template_kwargs.get("reasoning_effort"),
                # False = the question's gold passages were cut out of the context (the model cannot
                # answer from the document); filter on this in the analysis. In source_text mode the
                # gold passages ARE the context, so always True.
                gold_in_context=(True if args.context_mode == "source_text"
                                 else None if args.context_mode in ("prompts", "parsed")
                                 else (common.gold_in_context(row.sources, kept_ids) if not doc_error else None)),
                **extra,
            )
            if doc_error:
                records.append({**base, "prediction": "", "raw_output": "", "finish_reason": None,
                                "prompt_tokens": None, "completion_tokens": None, "prompt_hash": None,
                                "error": doc_error})
                continue
            if doc_too_long:
                records.append({**base, "prediction": "", "raw_output": "", "finish_reason": None,
                                "prompt_tokens": None, "completion_tokens": None, "prompt_hash": None,
                                "error": "prompt_too_long"})
                continue
            if args.context_mode == "prompts":
                user = row.prefix + doc_context + row.suffix  # the earlier run's user message, verbatim
            else:
                context = (doc_context if args.context_mode in ("whole", "full", "parsed")
                           else common.source_text_context(row.source_text))
                user = common.build_user_message(context, row.question, row.answer_type)
            rendered, ids = render_ids(user)
            if not printed_example:
                assert_no_todays_date(rendered)
                print("[info] first rendered prompt (head / tail):\n" + rendered[:1200] + "\n [...] \n" + rendered[-500:], flush=True)
                printed_example = True
            if len(ids) + max_new_tokens > max_model_len:
                records.append({**base, "prediction": "", "raw_output": "", "finish_reason": None,
                                "prompt_tokens": len(ids), "completion_tokens": None,
                                "prompt_hash": common.prompt_hash(rendered), "error": "prompt_too_long"})
                continue
            gen_rows.append((base, common.prompt_hash(rendered), len(ids)))
            gen_ids.append({"prompt_token_ids": ids})

        # ---- generate ------------------------------------------------------------------
        if gen_ids:
            outputs = llm.generate(gen_ids, sampling, use_tqdm=False)
            for (base, phash, n_prompt), out in zip(gen_rows, outputs):
                raw = out.outputs[0].text
                records.append({**base, "prediction": common.to_prediction(raw, cfg["family"]), "raw_output": raw,
                                "finish_reason": out.outputs[0].finish_reason, "prompt_tokens": n_prompt,
                                "completion_tokens": len(out.outputs[0].token_ids), "prompt_hash": phash,
                                "error": None})

        common.append_records(out_path, records)
        n_written += len(records)
        print(f"[progress] doc {g_i + 1}/{len(groups)} {file_name}: +{len(records)} rows "
              f"(context kept {fraction:.0%}) total_new={n_written} elapsed={time.time() - t0:.0f}s", flush=True)

    print(f"[done] {n_written} new rows in {time.time() - t0:.0f}s -> {out_path}", flush=True)


if __name__ == "__main__":  # guard required: vLLM spawns worker processes
    main()
