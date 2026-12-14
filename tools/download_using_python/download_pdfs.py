from __future__ import annotations

import argparse
import glob
import os
from typing import List

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

KINDS = ["pdf", "raw", "csv"]


def main() -> None:
    """
    Download the documents of the pdfQA benchmark: by default the PDFs that the QA pairs refer to
    (716 PDFs, ~3 GB), listed in documents.csv of pdfqa/pdfQA-Annotations.

    Examples:
      python download_pdfs.py                                   # all PDFs used by the QA pairs
      python download_pdfs.py --category syn-pdfQA              # only syn-pdfQA
      python download_pdfs.py --dataset FinQA Tat-QA            # only some datasets
      python download_pdfs.py --types pdf raw csv               # also raw source files and paragraph csvs
      python download_pdfs.py --all                             # every PDF in pdfQA-Benchmark (4,622, ~10 GB)

    Files keep their repository paths: <local-dir>/<category>/01.2_Input_Files_PDF/<dataset>/<file_name>.pdf

    Install:
      pip install -U huggingface_hub pandas
    """
    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", default=os.environ.get("REPO_ID", "pdfqa/pdfQA-Benchmark"),
                    help="HF dataset repo with the documents (default: pdfqa/pdfQA-Benchmark).")
    ap.add_argument("--annotations-repo-id", default="pdfqa/pdfQA-Annotations",
                    help="HF dataset repo with documents.csv (default: pdfqa/pdfQA-Annotations).")
    ap.add_argument("--documents-csv", help="Use a local documents.csv instead of downloading it.")
    ap.add_argument("--local-dir", default=os.environ.get("LOCAL_DIR", "downloads_pdfs"),
                    help="Where to write files (default: downloads_pdfs).")
    ap.add_argument("--category", choices=["syn-pdfQA", "real-pdfQA"], help="Only this category.")
    ap.add_argument("--dataset", nargs="+", help="Only these datasets (e.g., FinQA 'financial reports').")
    ap.add_argument("--types", nargs="+", choices=KINDS, default=["pdf"],
                    help="pdf (default), raw (original source format), csv (paragraph csv).")
    ap.add_argument("--all", action="store_true",
                    help="All PDFs in the repo, including documents without QA pairs (ignores the other filters).")
    args = ap.parse_args()

    print(f"==> Repo:      {args.repo_id}")
    print(f"==> Local dir: {args.local_dir}")

    if args.all:
        allow_patterns = ["*/01.2_Input_Files_PDF/**"]
        print("==> Files:     every PDF in the repository")
    else:
        docs_csv = args.documents_csv or hf_hub_download(
            repo_id=args.annotations_repo_id, repo_type="dataset", filename="documents.csv")
        docs = pd.read_csv(docs_csv, keep_default_na=False)
        if args.category:
            docs = docs[docs["category"] == args.category]
        if args.dataset:
            docs = docs[docs["dataset"].isin(args.dataset)]
        missing = docs[~docs["available"]]
        if len(missing):
            print(f"==> Note: {len(missing)} documents are not distributed (copyright): "
                  + ", ".join(missing["file_name"]))
        paths: List[str] = []
        for kind in args.types:
            paths += [p for p in docs[f"{kind}_path"] if p]
        paths = list(dict.fromkeys(paths))
        if not paths:
            raise SystemExit("Error: no documents match the filters.")
        allow_patterns = [glob.escape(p) for p in paths]  # exact paths, not patterns
        print(f"==> Files:     {len(paths)} ({', '.join(args.types)}) of {len(docs)} documents")

    print("==> Downloading...")
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=args.local_dir,
        allow_patterns=allow_patterns,
    )
    print(f"\n✅ Done: {args.local_dir}/")


if __name__ == "__main__":
    main()
