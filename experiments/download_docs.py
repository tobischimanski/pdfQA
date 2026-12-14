"""Download the documents referenced by the QA csvs (HF dataset, 01.3 chunk csv files).

Run on a machine with internet access, with the env python:
    python experiments/download_docs.py --docs-dir <docs-dir> \
        --csv syn-pdfQA-chatGPT.csv syn-pdfQA-gemini.csv

Files land in <docs-dir>/syn-pdfQA/01.3_Input_Files_CSV/<folder>/<name>.csv (~190 MB for
the 201 documents). Documents that do not exist in the dataset are listed at the end
(known: 2 books, 978-981-19-6375-9 and 978-981-96-2436-2); full-context runs mark their
rows `document_not_available`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

DATASET_REVISION = "90f787ebee0ba278bd6b8b750a69ed90386bfdf5"  # pdfqa/pdfQA-Benchmark, as of 2026-11-09


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--docs-dir", required=True)
    p.add_argument("--csv", nargs="+", required=True)
    p.add_argument("--revision", default=DATASET_REVISION)
    args = p.parse_args()

    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    wanted = {}
    for csv in args.csv:
        df = common.load_dataset(csv)
        for ft, fn in df[["file_type", "file_name"]].drop_duplicates().itertuples(index=False):
            wanted[fn] = ft
    print(f"{len(wanted)} unique documents referenced", flush=True)

    ok, missing = 0, []
    for fn, ft in sorted(wanted.items()):
        got = False
        for rel in common.doc_relative_candidates(ft, fn):
            try:
                hf_hub_download(
                    repo_id=common.HF_DATASET_REPO, repo_type="dataset", revision=args.revision,
                    filename=f"{common.HF_DOC_SUBDIR}/{rel.as_posix()}", local_dir=args.docs_dir,
                )
                got = True
                break
            except EntryNotFoundError:
                continue
        ok += got
        if not got:
            missing.append((ft, fn))
    print(f"downloaded/present: {ok}; not in dataset: {len(missing)}")
    for ft, fn in missing:
        print("  missing:", ft, "|", fn)


if __name__ == "__main__":
    main()
