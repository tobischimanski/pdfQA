"""Pure-python helpers for the open-model QA runs.

No vLLM / torch import here, so everything in this file can be unit-tested on a CPU box
(see test_common.py).

The prompt and the answer-type guidelines are copied verbatim from
syn-pdfQA/04_Difficulty_Filter.py (`prompt_template_answering`, `guidelines`), including
the original wording ("stricly"), so results stay comparable with the gpt-4o-mini run.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------------------
# Prompt (verbatim from syn-pdfQA/04_Difficulty_Filter.py; the repo calls the question
# placeholder `query_str`)
# --------------------------------------------------------------------------------------
PROMPT_TEMPLATE = """Your task is to answer the QUESTION with the given CONTEXT INFORMATION.

CONTEXT INFORMATION:
---------------------
{context_str}
---------------------

QUESTION: {query_str}

Given the CONTEXT INFORMATION and not prior knowledge, answer the QUESTION.

Follow the following guideline when answering the QUESTION:
{guideline}
"""

# Only the answer type is passed on as guideline (not difficulty / modality / reasoning).
GUIDELINES = {
    "yes-no-question": "The QUESTION must be answered by stricly only a 'Yes' or 'No'.",
    "value-question": "The QUESTION must be answered by a single value.",
    "word-answer": "The QUESTION must be answered by one to five words, without forming a full sentence.",
    "one-sentence-answer": "The QUESTION must be answered by a single sentence.",
    "open-ended-question-short": "The QUESTION must be answered by a short open-ended answer.",
    "open-ended-question-long": "The QUESTION must be answered by a long open-ended answer.",
}

CHUNK_SEPARATOR = "\n\n\n"  # same as open_raw_file() in 04_Difficulty_Filter.py

# The two CSVs spell file_type inconsistently; map every spelling to the folder name used
# in the Hugging Face dataset (syn-pdfQA/01.3_Input_Files_CSV/<folder>/...).
FOLDER_BY_FILE_TYPE = {
    "book": "books",
    "books": "books",
    "financial reporting": "financial reports",
    "financial reports": "financial reports",
    "research article": "research articles",
    "research articles": "research articles",
    "sustainability disclosure": "sustainability disclosures",
    "sustainability disclosures": "sustainability disclosures",
}

HF_DATASET_REPO = "pdfqa/pdfQA-Benchmark"
HF_DOC_SUBDIR = "syn-pdfQA/01.3_Input_Files_CSV"
_STRIP_EXT = (".xls", ".xlsx", ".htm", ".html", ".tex", ".pdf")


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
def load_dataset(csv_path) -> pd.DataFrame:
    """Read a QA csv as strings (keep_default_na=False so gold answers like 'None'/'NA'
    are not turned into NaN) and add a stable `row_id` (= row position in the file)."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    df["row_id"] = range(len(df))
    return df


def guideline_for(answer_type: str) -> str:
    return GUIDELINES[answer_type]  # KeyError on purpose: never silently guess


def build_user_message(context: str, question: str, answer_type: str) -> str:
    return PROMPT_TEMPLATE.format(
        context_str=context, query_str=question, guideline=guideline_for(answer_type)
    )


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _split_python_list_repr(text: str) -> list[str] | None:
    """Parse "['a', 'b']" AND numpy-style "['a' 'b']" (no commas) into separate strings.
    ast.literal_eval would silently glue the numpy-style literals together ('a' 'b' ->
    'ab'), which happens in ~1,100 rows of syn-pdfQA-chatGPT.csv, so tokenize instead."""
    import io
    import tokenize

    items: list[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.STRING:
                items.append(ast.literal_eval(tok.string))
            elif tok.type == tokenize.OP and tok.string in "[],":
                continue
            elif tok.type in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT):
                continue
            else:
                return None
    except Exception:
        return None
    return items or None


def parse_listish(value) -> list[str]:
    """`source_text` is stored as a list repr: JSON ('["a","b"]'), a python repr
    ("['a', 'b']"), a numpy-style repr ("['a' 'b']") or occasionally something unparsable.
    Return a list of strings."""
    if not isinstance(value, str):
        return [str(value)]
    text = value.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
        if isinstance(parsed, str):
            return [parsed]
    except Exception:
        pass
    if text.startswith("["):
        items = _split_python_list_repr(text)
        if items is not None:
            return items
    return [value]


def source_text_context(source_text: str) -> str:
    return CHUNK_SEPARATOR.join(parse_listish(source_text))


# --------------------------------------------------------------------------------------
# Full-document context (from the Hugging Face 01.3 csv files: one row per chunk)
# --------------------------------------------------------------------------------------
def folder_for(file_type: str) -> str:
    return FOLDER_BY_FILE_TYPE[file_type.strip().lower()]


def doc_relative_candidates(file_type: str, file_name: str) -> list[Path]:
    """Possible relative paths of a document csv. 11 sustainability reports are called
    'xxx.xls' in the QA csv but 'xxx.csv' in the dataset, hence the stripped variant."""
    folder = folder_for(file_type)
    stems = [file_name]
    for ext in _STRIP_EXT:
        if file_name.lower().endswith(ext):
            stems.append(file_name[: -len(ext)])
    return [Path(folder) / f"{stem}.csv" for stem in stems]


def find_doc_path(docs_dir, file_type: str, file_name: str) -> Path | None:
    """Look in the mirrored HF layout first, then in a flat <folder>/<file>.csv layout."""
    docs_dir = Path(docs_dir)
    for rel in doc_relative_candidates(file_type, file_name):
        for base in (docs_dir / HF_DOC_SUBDIR, docs_dir):
            if (base / rel).is_file():
                return base / rel
    return None


def doc_stem(file_name: str) -> str:
    """Document name without a file extension ('entire_va_ar1314.xls' -> 'entire_va_ar1314')."""
    for ext in _STRIP_EXT:
        if file_name.lower().endswith(ext):
            return file_name[: -len(ext)]
    return file_name


def parsed_doc_path(docs_dir, file_name: str) -> Path | None:
    """A whole document parsed from its PDF (context mode `parsed`): <docs_dir>/<doc_stem>.txt,
    as written by prepare_parsed_docs.py. None if that document has no parsed text."""
    path = Path(docs_dir) / f"{doc_stem(file_name)}.txt"
    return path if path.is_file() else None


def _source_number(identifier: str) -> int:
    m = re.search(r"(\d+)", str(identifier))
    return int(m.group(1)) if m else 10**9


def load_chunks_with_ids(path) -> tuple[list[str], list[str]]:
    """Chunks (the `content` column) and their ids ('Source_N') in document order
    (numeric Source_N order)."""
    df = pd.read_csv(path, usecols=["content", "source_identifier"], dtype=str, keep_default_na=False)
    df = df[df["content"].str.strip() != ""]
    order = sorted(range(len(df)), key=lambda i: _source_number(df["source_identifier"].iloc[i]))
    return [df["content"].iloc[i] for i in order], [df["source_identifier"].iloc[i] for i in order]


def load_chunks(path) -> list[str]:
    return load_chunks_with_ids(path)[0]


def gold_in_context(gold_sources_field, kept_ids: set[str]) -> bool:
    """True iff every gold source chunk of the question survived the context reduction."""
    sources = parse_listish(gold_sources_field)
    return bool(sources) and all(s in kept_ids for s in sources)


def select_chunks(token_counts: list[int], budget: int, seed: int = 42, step: float = 0.1):
    """Mirror of the repo's fallback for documents that are too long: keep a random
    1-0.1, 1-0.2, ... fraction of the chunks (seed 42, original order preserved) until the
    document fits `budget` tokens. Returns (kept_indices, fraction_kept)."""
    n = len(token_counts)
    if n == 0:
        return [], 1.0
    sep = 2  # rough token cost of the chunk separator
    frac = 1.0
    while True:
        if frac >= 1.0:
            idx = list(range(n))
        else:
            k = max(1, round(n * frac))
            idx = sorted(random.Random(seed).sample(range(n), k))
        total = sum(token_counts[i] for i in idx) + sep * len(idx)
        if total <= budget or len(idx) == 1:
            return idx, round(len(idx) / n, 4)
        frac = round(frac - step, 10)
        if frac <= 0:
            frac = 1e-9  # -> k = 1


# --------------------------------------------------------------------------------------
# Ready-made prompts (real-pdfQA: the exact user messages of the earlier run, reused verbatim)
# --------------------------------------------------------------------------------------
_CONTEXT_OPEN = "\nCONTEXT INFORMATION:\n---------------------\n"
_CONTEXT_CLOSE = "\n---------------------\n\nQUESTION: "


def split_prompt(user_message: str) -> tuple[str, str, str]:
    """Split a user message built from PROMPT_TEMPLATE into (prefix, context, suffix) with
    prefix + context + suffix == user_message. The context is the part between the first
    opening and the LAST closing dashed line, so dashed lines inside a document stay in it."""
    a = user_message.index(_CONTEXT_OPEN) + len(_CONTEXT_OPEN)
    b = user_message.rindex(_CONTEXT_CLOSE)
    if b < a:
        raise ValueError("prompt does not follow the answering template")
    return user_message[:a], user_message[a:b], user_message[b:]


def question_from_suffix(suffix: str) -> str:
    m = re.match(re.escape(_CONTEXT_CLOSE) + r"(.*?)\n\nGiven the CONTEXT INFORMATION", suffix, re.S)
    if not m:
        raise ValueError("no QUESTION in prompt suffix")
    return m.group(1)


def context_id(context: str) -> str:
    return hashlib.sha256(context.encode("utf-8")).hexdigest()[:16]


def load_prompts(path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read a prompts file written by extract_real_prompts.py (.jsonl or .jsonl.gz): context
    records {"type": "context", "ctx_id", "text"} and row records {"type": "row", "row_id",
    "source_dataset", "source_index", "ctx_id", "prefix", "suffix", "question"}. Returns the rows
    in the column layout run_qa.py expects (file_name = ctx_id, so rows of one document are
    adjacent) plus {ctx_id: context}."""
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    contexts, rows = {}, []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["type"] == "context":
                contexts[rec["ctx_id"]] = rec["text"]
            else:
                rows.append(rec)
    df = pd.DataFrame(rows)
    missing = set(df["ctx_id"]) - set(contexts)
    if missing:
        raise ValueError(f"{len(missing)} rows reference a missing context")
    df = df.assign(file_name=df["ctx_id"], file_type=df["source_dataset"], answer_type="", answer="", sources="")
    return df, contexts


# --------------------------------------------------------------------------------------
# Model output parsing
# --------------------------------------------------------------------------------------
_HARMONY_FINAL = "<|channel|>final<|message|>"
_HARMONY_END = ("<|return|>", "<|end|>", "<|call|>", "<|start|>")


def extract_gptoss_final(raw: str) -> str | None:
    """gpt-oss emits harmony text: '<|channel|>analysis<|message|>...<|end|><|start|>
    assistant<|channel|>final<|message|>ANSWER<|return|>'. Return ANSWER, or None when
    there is no final channel (e.g. generation hit max_tokens while still reasoning)."""
    pos = raw.rfind(_HARMONY_FINAL)
    if pos < 0:
        return None
    answer = raw[pos + len(_HARMONY_FINAL):]
    cut = min((answer.find(m) for m in _HARMONY_END if m in answer), default=-1)
    if cut >= 0:
        answer = answer[:cut]
    return answer.strip()


def to_prediction(raw: str, family: str) -> str:
    if family == "gptoss":
        final = extract_gptoss_final(raw)
        return final if final is not None else ""
    return raw.strip()


# --------------------------------------------------------------------------------------
# Resumable JSONL output
# --------------------------------------------------------------------------------------
def read_done_ids(path, retry_truncated_below: int | None = None) -> set[int]:
    """row_ids already written. With `retry_truncated_below=N`, a row that stopped at the token
    cap (finish_reason == "length") under a cap below N is NOT done, so it gets regenerated with
    the larger cap. Records without a `max_new_tokens` field come from the first runs (cap 1024
    for the non-gpt-oss models) and count as cap-limited if truncated. The newest record of a
    row decides, so a row that is still truncated at the new cap is not retried again."""
    latest: dict[int, dict] = {}
    path = Path(path)
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                latest[int(rec["row_id"])] = rec
            except Exception:
                continue  # half-written last line after a preemption
    if retry_truncated_below is None:
        return set(latest)
    return {
        rid for rid, rec in latest.items()
        if not (rec.get("finish_reason") == "length" and (rec.get("max_new_tokens") or 0) < retry_truncated_below)
    }


def ensure_trailing_newline(path) -> None:
    """A preempted job can leave a half-written last line; make sure the next append
    starts on a fresh line instead of gluing two records together."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, 2)
        if f.read(1) != b"\n":
            f.write(b"\n")


def append_records(path, records: list[dict]) -> None:
    import os

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ensure_trailing_newline(path)
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
