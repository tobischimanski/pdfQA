"""Build the release files for pdfqa/pdfQA-Annotations (and the GitHub parquet) from the local data.

    python tools/export_annotations.py [--out results/release/pdfQA-Annotations] [--no-check]

Inputs (repo root; the two csv files are not part of the GitHub repository):
  syn-pdfQA-chatGPT.csv   syn-pdfQA as in the paper (5,373 QA pairs, difficulty filter GPT-4o-mini)
  syn-pdfQA-gemini.csv    difficulty-filter ablation (filter Gemini-2.5-Flash-Lite, 6,359 QA pairs)
  real-pdfQA.parquet      real-pdfQA (2,041 QA pairs)

Output, mirroring the layout of pdfqa/pdfQA-Annotations:
  syn-pdfQA/<file type>/<document>.json    one list of QA entries per document
  real-pdfQA/<dataset>/<document>.json
  syn-pdfQA.parquet, real-pdfQA.parquet    all rows in one table (row order = the csv / parquet order)
  ablations/syn-pdfQA-gemini-filtered.parquet
  documents.csv                            one row per document of syn-pdfQA / real-pdfQA: number of
                                           questions and the paths of its PDF, raw file and paragraph csv
                                           in pdfqa/pdfQA-Benchmark (empty if missing; available = has a PDF)

Cleaning: file_type is normalised to the dataset folder names ("books", "financial reports",
"research articles", "sustainability disclosures"); file_name is the document name without
extension, as in pdfqa/pdfQA-Benchmark; `sources` / `source_text` become real lists; the csv index
column is dropped. Duplicate QA pairs are kept (the paper counts them).

documents.csv needs the file lists of pdfqa/pdfQA-Benchmark (public API, no token); --no-check skips it.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import common  # noqa: E402

SYN_COLUMNS = ["file_type", "file_name", "question", "answer", "sources", "source_text", "answer_type",
               "answer_length", "reasoning", "question_difficulty", "modalities", "num_sources", "file_length",
               "sources_position", "source_spread"]
INT_COLUMNS = ["answer_length", "num_sources", "file_length", "sources_position", "source_spread"]
REAL_COLUMNS = ["dataset", "file_name", "question", "answer", "source_text", "num_sources"]
SYN_FOLDERS = ["books", "financial reports", "research articles", "sustainability disclosures"]
API = "https://huggingface.co/api/datasets/pdfqa/pdfQA-Benchmark/tree/main/{path}"
UA = {"User-Agent": "pdfqa-export"}
DOC_FOLDERS = {"pdf": "01.2_Input_Files_PDF", "raw": "01.1_Input_Files_Non_PDF", "csv": "01.3_Input_Files_CSV"}


def clean_syn(csv_path: Path, allow_missing: tuple[str, ...] = ()) -> pd.DataFrame:
    """allow_missing: integer columns that may be empty (kept as missing values, nullable Int64)."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    df["file_type"] = df["file_type"].map(common.folder_for)
    df["file_name"] = df["file_name"].map(common.doc_stem)
    for col in ("sources", "source_text"):
        df[col] = df[col].map(common.parse_listish)
    for col in INT_COLUMNS:  # the Gemini csv stores some of them as floats ('75.0')
        values = pd.to_numeric(df[col].replace("", None))
        if (values.isna().any() and col not in allow_missing) or (values.dropna() % 1 != 0).any():
            raise ValueError(f"{csv_path.name}: {col} has missing or non-integer values")
        df[col] = values.astype("Int64" if col in allow_missing else int)
    return df[SYN_COLUMNS].reset_index(drop=True)


def clean_real(parquet_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    df["source_text"] = df["source_text"].map(lambda v: [str(x) for x in v])
    df["num_sources"] = df["source_text"].map(len)
    return df[REAL_COLUMNS].reset_index(drop=True)


def to_records(df: pd.DataFrame) -> list[dict]:
    """JSON-ready records: numpy ints -> int, lists stay lists."""
    out = []
    for rec in df.to_dict(orient="records"):
        out.append({k: (int(v) if hasattr(v, "item") and not isinstance(v, (list, str)) else v)
                    for k, v in rec.items()})
    return out


def write_json_per_doc(df: pd.DataFrame, group_col: str, out_dir: Path) -> int:
    n_files = 0
    for (group, doc), part in df.groupby([group_col, "file_name"], sort=True):
        path = out_dir / group / f"{doc}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(to_records(part), ensure_ascii=False, indent=2), encoding="utf-8")
        n_files += 1
    return n_files


def hf_listing(path: str) -> set[str]:
    """File names (without folder) in one pdfQA-Benchmark folder; follows pagination."""
    names, url = set(), API.format(path=urllib.parse.quote(path))
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
            names |= {e["path"].rsplit("/", 1)[-1] for e in json.load(r) if e["type"] == "file"}
            link = r.headers.get("Link") or ""
        url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return names


def file_stem(name: str) -> str:
    """Document name of a pdfQA-Benchmark file: 'AAL_2010__pymupdf.csv' -> 'AAL_2010', '2510.22211v1.tex' -> '2510.22211v1'."""
    base = name.rsplit(".", 1)[0] if "." in name else name
    return base[: -len("__pymupdf")] if base.endswith("__pymupdf") else base


def build_documents(tables: list[tuple[str, pd.DataFrame, str]]) -> pd.DataFrame:
    """One row per document used by the QA pairs, with its paths in pdfQA-Benchmark ('' if missing)."""
    rows = []
    for category, df, group_col in tables:
        for group, part in df.groupby(group_col, sort=True):
            by_kind = {}
            for kind, folder in DOC_FOLDERS.items():
                stems = collections.defaultdict(list)
                for name in hf_listing(f"{category}/{folder}/{group}"):
                    stems[file_stem(name)].append(name)
                by_kind[kind] = (folder, stems)
            for doc, n in part.groupby("file_name").size().items():
                row = {"category": category, "dataset": group, "file_name": doc, "num_questions": int(n)}
                for kind, (folder, stems) in by_kind.items():
                    names = sorted(stems.get(doc, []))
                    if len(names) > 1:
                        print(f"note: several {kind} files for {category}/{group}/{doc}: {names}; using {names[0]}")
                    row[f"{kind}_path"] = f"{category}/{folder}/{group}/{names[0]}" if names else ""
                row["available"] = bool(row["pdf_path"])
                rows.append(row)
    cols = ["category", "dataset", "file_name", "num_questions", "available", "pdf_path", "raw_path", "csv_path"]
    return pd.DataFrame(rows)[cols]


def summary(name: str, df: pd.DataFrame, group_col: str) -> None:
    counts = df.groupby(group_col).agg(rows=("question", "size"), docs=("file_name", "nunique"))
    dups = int(df.duplicated(["file_name", "question"]).sum())
    print(f"{name}: {len(df)} rows, {df['file_name'].nunique()} documents, "
          f"{dups} duplicate (document, question) pairs kept")
    print(counts.to_string(), "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "release" / "pdfQA-Annotations")
    p.add_argument("--no-check", action="store_true", help="skip the lookup in pdfqa/pdfQA-Benchmark")
    args = p.parse_args()

    syn = clean_syn(ROOT / "syn-pdfQA-chatGPT.csv")
    # sources_position is empty for 3,103 rows of the Gemini csv (as delivered); kept as missing
    gemini = clean_syn(ROOT / "syn-pdfQA-gemini.csv", allow_missing=("sources_position",))
    print(f"note: gemini-filtered sources_position missing in {gemini['sources_position'].isna().sum()} rows")
    real = clean_real(ROOT / "real-pdfQA.parquet")
    assert set(syn["file_type"]) <= set(SYN_FOLDERS) and set(gemini["file_type"]) <= set(SYN_FOLDERS)
    bad = (syn["num_sources"] != syn["sources"].map(len)).sum()
    if bad:
        print(f"note: {bad} syn rows where num_sources != len(sources)")

    summary("syn-pdfQA", syn, "file_type")
    summary("syn-pdfQA gemini-filtered (ablation)", gemini, "file_type")
    summary("real-pdfQA", real, "dataset")

    out = args.out
    n_syn = write_json_per_doc(syn, "file_type", out / "syn-pdfQA")
    n_real = write_json_per_doc(real, "dataset", out / "real-pdfQA")
    syn.to_parquet(out / "syn-pdfQA.parquet", index=False)
    real.to_parquet(out / "real-pdfQA.parquet", index=False)
    (out / "ablations").mkdir(exist_ok=True)
    gemini.to_parquet(out / "ablations" / "syn-pdfQA-gemini-filtered.parquet", index=False)
    print(f"wrote {n_syn} syn + {n_real} real JSON files and 3 parquet files to {out}")

    if args.no_check:
        print("--no-check: documents.csv not written")
        return
    extra = set(gemini["file_name"]) - set(syn["file_name"])
    if extra:
        print(f"note: {len(extra)} documents of the Gemini-filtered set are not in syn-pdfQA: {sorted(extra)}")
    docs = build_documents([("syn-pdfQA", syn, "file_type"), ("real-pdfQA", real, "dataset")])
    docs.to_csv(out / "documents.csv", index=False)
    print(f"documents.csv: {len(docs)} documents, {int(docs['available'].sum())} with a PDF in pdfqa/pdfQA-Benchmark")
    for kind in DOC_FOLDERS:
        missing = docs.loc[docs[f"{kind}_path"] == "", ["category", "dataset", "file_name"]]
        print(f"  without {kind} file: {len(missing)}", missing.astype(str).agg("/".join, axis=1).tolist()[:10])


if __name__ == "__main__":
    main()
