"""Pre-download model weights (pinned revisions) into HF_HOME (on a machine with internet access).

    export HF_HOME=<weights-dir>/hf_home                 # must be set BEFORE starting python (~300 GB)
    export HF_TOKEN=...                                  # needed for gemma3 and llama3.1 (gated, licence accepted)
    python experiments/download_models.py --models llama3.1-8b gpt-oss-20b

The token is read by huggingface_hub from the environment; this script never prints it.
`original/` and `metal/` folders (duplicate weights) are skipped.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import DOWNLOAD_IGNORE_PATTERNS, MODELS  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=sorted(MODELS))
    args = p.parse_args()

    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        sys.exit("Set HF_HOME to a directory with enough space for the weights before running.")
    print(f"HF_HOME={hf_home}; HF_TOKEN {'set' if os.environ.get('HF_TOKEN') else 'NOT set'}", flush=True)

    from huggingface_hub import snapshot_download

    for key in args.models:
        cfg = MODELS[key]
        print(f"== {key}: {cfg['hf_id']} @ {cfg['revision']}", flush=True)
        path = snapshot_download(
            repo_id=cfg["hf_id"], revision=cfg["revision"], ignore_patterns=DOWNLOAD_IGNORE_PATTERNS
        )
        print("   ->", path, flush=True)


if __name__ == "__main__":
    main()
