# experiments: open-model QA experiments of the pdfQA paper

Code for the baseline experiments: five open-source models answer the pdfQA questions with the
whole document as context, and gpt-6-luna judges the answers with the G-Eval correctness prompt (1-5).
The paper runs used vLLM on A100 GPUs.

| file | purpose |
|---|---|
| `common.py` | prompt (verbatim from `syn-pdfQA/04_Difficulty_Filter.py`), answer-type guidelines, document loading, output parsing, resumable JSONL |
| `models.py` | the 5 models: pinned revisions, number of GPUs (`tp`), `max_new_tokens` 4096, context window 131,072 tokens |
| `run_qa.py` | one model x one dataset -> `results/qa_oss/<model>__<dataset>__<context-mode>.jsonl` |
| `download_docs.py`, `download_models.py` | downloads (documents from pdfQA-Benchmark, model weights) |
| `env_qa-oss-vllm.yaml` | conda environment (vLLM 0.32) |
| `aggregate.py` | merges outputs and prints completion statistics |
| `extract_real_prompts.py`, `prepare_real_judge.py` | real-pdfQA: prompts and gold answers for the judge |
| `judge.py` | gpt-6-luna judge (OpenAI API, live or Batch), cost estimate and result tables |
| `reasoning_ablation_table.py` | ablation: gpt-oss with low vs medium reasoning effort |
| `prepare_parsed_docs.py`, `parser_ablation_table.py` | ablation: documents parsed with PyMuPDF vs Docling |
| `plot_real_figure.py` | real-pdfQA figure of the paper |
| `test_*.py` | unit tests: `python -m unittest discover -s experiments -p "test_*.py"` |

## Setup of the paper

Whole document as context (`--context-mode whole`); a document that does not fit the 128k window is
not shortened but recorded as `prompt_too_long`, so results are reported on the questions answered by
all models. Greedy decoding (temperature 0) for every model; gpt-oss with `low` reasoning effort, the
other models are instruction-tuned without a reasoning phase. Answers without a final answer within
4,096 tokens are scored 1.

Other context modes: `source_text` (only the gold passages), `parsed` (the whole document parsed from
its PDF, used for the parser ablation), `prompts` (prompts given verbatim, used for real-pdfQA).

## Running

From the repository root, on a machine with GPUs (the Slurm job scripts we used are cluster-specific
and not part of the repository):

``` bash
conda env create -f experiments/env_qa-oss-vllm.yaml && conda activate qa-oss-vllm
export PYTHONNOUSERSITE=1                # use only the packages of the environment
export HF_HOME=<weights-dir>/hf_home     # model weights (~300 GB for all five models)
export HF_TOKEN=...                      # gemma3 and llama3.1 are gated on Hugging Face

python experiments/download_models.py --models gpt-oss-20b
python experiments/download_docs.py --docs-dir <docs-dir> --csv <qa-csv>
python experiments/run_qa.py --model gpt-oss-20b --dataset <qa-csv> --context-mode whole --docs-dir <docs-dir>
```

`run_qa.py` takes the number of GPUs from `models.py` (override with `--tp`), is resumable, and
`--limit 20` gives a quick smoke test. Judging and tables:

``` bash
python experiments/judge.py estimate     # rows to send and cost, no API call
python experiments/judge.py run          # needs OPENAI_API_KEY (or apikey.env)
python experiments/judge.py report
```

`--set real`, `--set syn_medium`, `--set syn_docling` and `--set syn_pymupdf` select real-pdfQA and the
ablation runs; `reasoning_ablation_table.py` and `parser_ablation_table.py` build the ablation tables.

Two inputs are not public: the real-pdfQA prompts (`extract_real_prompts.py`) were taken from earlier
answer files of the project, and the Docling texts of the parser ablation (`prepare_parsed_docs.py`)
come from a separate Docling run. The scripts document how the paper numbers were produced.
Outputs are written to `results/` (gitignored).
