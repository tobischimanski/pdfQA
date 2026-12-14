"""Model registry for the open-model QA runs.

Revisions are the commit hashes returned by the Hugging Face API on 2026-11-09. The GPU
counts (`tp`) were chosen from the weight sizes below and used for all runs of the paper:
  gpt-oss-120b : ~65 GB (MXFP4)  -> A100:2 (one 80 GB card leaves almost no KV cache)
  gpt-oss-20b  : ~14 GB          -> A100:1
  qwen3-next   : ~163 GB (bf16)  -> A100:4  (FP8 variant ~81 GB would fit A100:2, but
                                    Ampere has no FP8 tensor cores -> slower, not used)
  gemma3-27b   : ~55 GB (bf16)   -> A100:2  (A100:1 leaves only ~17 GB for KV at 128k)
  llama3.1-8b  : ~16 GB          -> A100:1
"""

MAX_MODEL_LEN = 131072  # identical for all models so long documents are cut the same way

MODELS = {
    "gpt-oss-120b": dict(
        hf_id="openai/gpt-oss-120b",
        revision="b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
        family="gptoss",
        tp=2,
        max_model_len=MAX_MODEL_LEN,
        max_new_tokens=4096,  # same cap for every model; gpt-oss also needs room for its analysis channel
        template_kwargs={"reasoning_effort": "low"},
        temperature=0.0,  # greedy for every model (decision: accept loops)
        llm_kwargs={},
    ),
    "gpt-oss-20b": dict(
        hf_id="openai/gpt-oss-20b",
        revision="6cee5e81ee83917806bbde320786a8fb61efebee",
        family="gptoss",
        tp=1,
        max_model_len=MAX_MODEL_LEN,
        max_new_tokens=4096,
        template_kwargs={"reasoning_effort": "low"},
        temperature=0.0,  # greedy for every model (decision: accept loops)
        llm_kwargs={},
    ),
    "qwen3-next": dict(
        hf_id="Qwen/Qwen3-Next-80B-A3B-Instruct",
        revision="9c7f2fbe84465e40164a94cc16cd30b6999b0cc7",
        family="chat",
        tp=4,
        max_model_len=MAX_MODEL_LEN,
        max_new_tokens=4096,
        template_kwargs={},
        temperature=0.0,  # greedy
        llm_kwargs={},
    ),
    "gemma3-27b": dict(
        hf_id="google/gemma-3-27b-it",
        revision="005ad3404e59d6023443cb575daa05336842228a",
        family="chat",
        tp=2,
        max_model_len=MAX_MODEL_LEN,
        max_new_tokens=4096,
        template_kwargs={},
        temperature=0.0,  # greedy
        llm_kwargs={"limit_mm_per_prompt": {"image": 0}},  # text only: don't reserve vision memory
    ),
    "llama3.1-8b": dict(
        hf_id="meta-llama/Llama-3.1-8B-Instruct",
        revision="0e9e39f249a16976918f6564b8830bc894c89659",
        family="chat",
        tp=1,
        max_model_len=MAX_MODEL_LEN,
        max_new_tokens=4096,
        template_kwargs={},
        temperature=0.0,  # greedy
        llm_kwargs={},
    ),
}

# Skip duplicate weight formats (the gpt-oss and Llama repos also ship `original/`, and
# gpt-oss ships `metal/`, each roughly the size of the safetensors weights).
DOWNLOAD_IGNORE_PATTERNS = ["original/*", "metal/*", "*.pth", "*.pt", "*.gguf", "*.onnx", "*.msgpack", "*.h5"]

# Pinned so reruns render identical prompts (Llama 3.x and gpt-oss templates can embed a date).
PINNED_DATE = "2026-01-01"
LLAMA_DATE_STRING = "26 Jul 2024"
