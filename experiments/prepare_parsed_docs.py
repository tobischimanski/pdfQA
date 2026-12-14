"""Parser ablation (Docling vs PyMuPDF): one whole-document text per syn-pdfQA document and parser.

    python experiments/prepare_parsed_docs.py --docling-zip syn-pdfQA/Synthethic-20261213T213058Z-1-001.zip

Writes results/parsed_docs/{docling,pymupdf}/<doc>.txt (<doc> = the dataset's file_name without
extension; read by run_qa.py --context-mode parsed) and results/parsed_docs/manifest.csv.
Only documents that have a Docling text are prepared, and both parsers get exactly the same set:
- docling: the Docling texts from the zip (<folder>/<doc>__docling.txt), unchanged;
- pymupdf: the same PDFs from the HF dataset (syn-pdfQA/01.2_Input_Files_PDF, pinned revision),
  downloaded once into --pdf-dir and parsed with PyMuPDF (plain page text, pages joined by newlines).
Names are matched case-insensitively, ignoring punctuation and the extension ('entire-va-crr20'
in the zip = 'entire_va_crr20.xls' in the dataset); the script stops if a match is ambiguous.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
from download_docs import DATASET_REVISION  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PDF_SUBDIR = "syn-pdfQA/01.2_Input_Files_PDF"
API = "https://huggingface.co/api/datasets/{repo}/tree/{rev}/{path}"
RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
UA = {"User-Agent": "pdfqa-eval"}


def norm(name: str) -> str:
    """Comparable document key: file name only, no extension, lower case, letters and digits only."""
    name = re.sub(r"__docling\.txt$", "", name.replace("\\", "/").rsplit("/", 1)[-1])
    name = re.sub(r"\.(pdf|txt)$", "", name, flags=re.I)
    return re.sub(r"[^a-z0-9]", "", common.doc_stem(name).lower())


def unique_index(names, what: str) -> dict:
    out = {}
    for n in names:
        k = norm(Path(n).name)
        if k in out and out[k] != n:
            raise SystemExit(f"ambiguous {what} names: {out[k]} / {n}")
        out[k] = n
    return out


def docling_members(zip_path: Path) -> dict:
    with zipfile.ZipFile(zip_path) as z:
        return unique_index([m for m in z.namelist() if m.endswith("__docling.txt")], "Docling")


def hf_pdfs(folder: str, rev: str) -> dict:
    url = API.format(repo=common.HF_DATASET_REPO, rev=rev, path=urllib.parse.quote(f"{PDF_SUBDIR}/{folder}"))
    entries = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read())
    return unique_index([e["path"] for e in entries if e["type"] == "file" and e["path"].lower().endswith(".pdf")], "PDF")


def download(hf_path: str, dst: Path, rev: str) -> None:
    if dst.is_file():
        return
    url = RESOLVE.format(repo=common.HF_DATASET_REPO, rev=rev, path=urllib.parse.quote(hf_path))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    tmp.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600).read())
    tmp.replace(dst)


def pymupdf_text(pdf: Path) -> str:
    import pymupdf

    with pymupdf.open(pdf) as doc:
        return "\n".join(page.get_text() for page in doc)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, default=ROOT / "syn-pdfQA-chatGPT.csv")
    p.add_argument("--docling-zip", type=Path, required=True)
    p.add_argument("--pdf-dir", type=Path, default=ROOT / "results" / "syn_pdfs")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "parsed_docs")
    p.add_argument("--revision", default=DATASET_REVISION)
    args = p.parse_args()

    import pandas as pd

    df = common.load_dataset(args.dataset)
    docs = (df.assign(folder=df["file_type"].map(common.folder_for))
              .drop_duplicates("file_name")[["file_name", "folder"]].sort_values("file_name"))
    members = docling_members(args.docling_zip)
    pdfs = {folder: hf_pdfs(folder, args.revision) for folder in sorted(docs["folder"].unique())}

    rows = []
    with zipfile.ZipFile(args.docling_zip) as z:
        for d in docs.itertuples(index=False):
            key, stem = norm(d.file_name), common.doc_stem(d.file_name)
            member, pdf = members.get(key), pdfs[d.folder].get(key)
            row = {"file_name": d.file_name, "folder": d.folder, "docling_file": member, "pdf": pdf}
            if member is None or pdf is None:
                row["status"] = "no docling text" if member is None else "no pdf"
                rows.append(row)
                continue
            local_pdf = args.pdf_dir / d.folder / Path(pdf).name
            download(pdf, local_pdf, args.revision)
            texts = {"docling": z.read(member).decode("utf-8"), "pymupdf": pymupdf_text(local_pdf)}
            for parser, text in texts.items():
                out = args.out_dir / parser / f"{stem}.txt"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text, encoding="utf-8")
                row[f"chars_{parser}"] = len(text)
            row["status"] = "ok"
            rows.append(row)
            print(f"  {d.folder}/{stem}: docling {len(texts['docling']):,} chars, pymupdf {len(texts['pymupdf']):,} chars",
                  flush=True)

    m = pd.DataFrame(rows)
    m.to_csv(args.out_dir / "manifest.csv", index=False)
    ok = m[m["status"] == "ok"]
    q = df["file_name"].isin(set(ok["file_name"]))
    print(f"\n{len(ok)} of {len(m)} documents prepared for both parsers ({int(q.sum())} of {len(df)} questions)")
    print(m.groupby("folder")["status"].value_counts().unstack(fill_value=0).to_string())
    unused = set(members) - {norm(f) for f in docs["file_name"]}
    print(f"Docling texts not used by {args.dataset.name}: {len(unused)}")
    print(f"-> {args.out_dir}/docling, {args.out_dir}/pymupdf, manifest.csv")


if __name__ == "__main__":
    main()
