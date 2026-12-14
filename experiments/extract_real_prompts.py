"""Turn an earlier real-pdfQA answer file into a compact prompts file for run_qa.py.

    python experiments/extract_real_prompts.py real-pdfQA/all_answers_Real_GPT-OSS-20B-medium.json \
        --check real-pdfQA/all_answers_Real_GPT-OSS-120B-medium.json --out real-pdfQA-prompts.jsonl.gz

The answer files map each source dataset (FinQA, UDA_tat, ...) to [prompts, answers]; every prompt
is a one-message chat whose user content already contains the PyMuPDF document text, the question
and the guideline. The rerun reuses these user messages byte for byte, so only the model setting
changes. Each document is stored once (490 distinct documents behind 1,824 prompts).

row_id = position in the answer file (datasets in file order, prompts in list order);
source_dataset + source_index point back to the original file for joining the gold answers.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402


def iter_user_messages(answer_file):
    data = json.loads(Path(answer_file).read_text(encoding="utf-8"))
    for dataset, (prompts, _answers) in data.items():
        for i, messages in enumerate(prompts):
            if len(messages) != 1 or messages[0]["role"] != "user":
                raise ValueError(f"{dataset}[{i}]: expected one user message")
            yield dataset, i, messages[0]["content"]


def md5s(answer_file):
    return [hashlib.md5(m.encode("utf-8")).hexdigest() for _, _, m in iter_user_messages(answer_file)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("answer_file")
    p.add_argument("--check", nargs="*", default=[], help="other answer files that must contain identical prompts")
    p.add_argument("--out", default="real-pdfQA-prompts.jsonl.gz")
    args = p.parse_args()

    contexts, rows, reference = {}, [], []
    for row_id, (dataset, i, message) in enumerate(iter_user_messages(args.answer_file)):
        prefix, context, suffix = common.split_prompt(message)
        if prefix + context + suffix != message:
            raise AssertionError(f"{dataset}[{i}]: split does not reproduce the prompt")
        cid = common.context_id(context)
        if contexts.setdefault(cid, context) != context:
            raise AssertionError(f"context id collision at {dataset}[{i}]")
        rows.append(dict(type="row", row_id=row_id, source_dataset=dataset, source_index=i, ctx_id=cid,
                         prefix=prefix, suffix=suffix, question=common.question_from_suffix(suffix)))
        reference.append(hashlib.md5(message.encode("utf-8")).hexdigest())
    print(f"{len(rows)} prompts, {len(contexts)} distinct documents", flush=True)

    for other in args.check:
        if md5s(other) != reference:
            sys.exit(f"prompts differ from {other}")
        print(f"identical prompts in {other}", flush=True)

    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for cid, text in contexts.items():
            f.write(json.dumps(dict(type="context", ctx_id=cid, text=text), ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df, ctx = common.load_prompts(args.out)  # read back and compare with the originals
    rebuilt = [hashlib.md5((r.prefix + ctx[r.ctx_id] + r.suffix).encode("utf-8")).hexdigest()
               for r in df.sort_values("row_id").itertuples()]
    if rebuilt != reference:
        sys.exit("written file does not reproduce the prompts")
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB); all prompts reproduce exactly")


if __name__ == "__main__":
    main()
