# pdfQA: Diverse, Challenging, and Realistic Question Answering over PDFs

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pdfQA-logo-dark.png">
    <img src="assets/pdfQA-logo-light.png" width="570" alt="pdfQA logo">
  </picture>
</p>

<p align="center">
  <b>Structured Benchmark for Document-Level QA over PDFs</b><br>
  Financial Reports · Sustainability Disclosures · Research Articles · Books
</p>

------------------------------------------------------------------------

## 📄 Paper

This repository accompanies the paper:

**pdfQA: Diverse, Challenging, and Realistic Question Answering over
PDFs**\
Tobias Schimanski, Imene Kolli, Yu Fan, Ario Saeid Vaghefi, Jingwei Ni,
Elliott Ash, Markus Leippold (2026)\
https://arxiv.org/abs/2601.02285

------------------------------------------------------------------------

## 🤗 Official Dataset on Hugging Face

The complete benchmark is hosted on Hugging Face in two datasets:

👉 https://huggingface.co/datasets/pdfqa/pdfQA-Annotations — the QA pairs (the benchmark itself) and `documents.csv`, the list of the documents they refer to

👉 https://huggingface.co/datasets/pdfqa/pdfQA-Benchmark — the documents (PDFs, raw source files, parsed CSVs)

We strongly recommend downloading the dataset from Hugging Face. The previous release is available
in both datasets as tag `v1.0`.

All QA pairs are also included in this repository as `syn-pdfQA.parquet` (5,373 QA pairs) and
`real-pdfQA.parquet` (2,041 QA pairs). The data of the difficulty-filter ablation (Gemini-filtered
syn-pdfQA, 6,359 QA pairs) is in pdfQA-Annotations under `ablations/`.

> ⚠️ Due to copyright, two books of `syn-pdfQA` (`978-981-19-6375-9` and `978-981-96-2436-2`) are not
> included in pdfQA-Benchmark. Their 92 QA pairs and evidence snippets are part of the annotations.

The repository supports:

-   PDF-only download of the benchmark documents
-   Full dataset download
-   Category-level download
-   Dataset-level download
-   Folder-based download
-   File-based download

All official download scripts are provided in:

    tools/
     ├── download_using_bash/
     └── download_using_python/

#### Download the PDFs of the Benchmark

``` bash
pip install -U huggingface_hub pandas
python tools/download_using_python/download_pdfs.py                       # 716 PDFs used by the QA pairs (~3 GB)
python tools/download_using_python/download_pdfs.py --category syn-pdfQA   # only syn-pdfQA
python tools/download_using_python/download_pdfs.py --types pdf raw csv   # also raw source files and parsed CSVs
python tools/download_using_python/download_pdfs.py --all                 # every PDF, incl. documents without QA pairs (~10 GB)
```

#### Direct Hugging Face API

``` python
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="pdfqa/pdfQA-Benchmark",
    repo_type="dataset",
    filename="syn-pdfQA/01.2_Input_Files_PDF/books/file1.pdf"
)
```

------------------------------------------------------------------------

# Overview

`pdfQA` is a structured benchmark collection for **document-level
question answering and PDF understanding research**.

Unlike many QA benchmarks, pdfQA preserves:

-   Original PDFs\
-   Structured CSV annotations\
-   Raw source formats (HTML, TEX, XLSX, etc.)

This enables reproducible evaluation across preprocessing pipelines. It is particularly useful for:

-   Studying preprocessing impact
-   Comparing parsing strategies
-   OCR vs native PDF pipelines
-   Table extraction evaluation
-   End-to-end RAG benchmarking
-   Robustness to format variation

------------------------------------------------------------------------

# Dataset Structure

The repository follows a strict hierarchical layout:

    <category>/<type>/<dataset>/...

## Categories

-   `real-pdfQA/` --- Real-world benchmark datasets\
-   `syn-pdfQA/` --- Synthetic benchmark datasets

## File Types

Each dataset contains three subfolders:

-   `01.1_Input_Files_Non_PDF/` --- Raw source formats\
-   `01.2_Input_Files_PDF/` --- Original PDF documents\
-   `01.3_Input_Files_CSV/` --- Structured QA annotations

## Included Datasets

#### Real-World Benchmarks

-   ClimateFinanceBench
-   ClimRetrieve
-   FeTaQA
-   FinanceBench
-   FinQA
-   NaturalQuestions
-   PaperTab
-   PaperText
-   Tat-QA

#### Synthetic Benchmarks

-   books
-   financial reports
-   sustainability disclosures
-   research articles

------------------------------------------------------------------------

## Data Fields

Each QA entry contains (depending on category):

| Field | Description |
|-------|-------------|
| file_type | Source dataset category (`dataset` in real-pdfQA) |
| file_name | Document file name |
| question | Question text |
| answer | Ground-truth answer |
| sources* | Identifiers linking to raw data |
| source_text | Supporting spans |
| answer_type* | yes/no, value, word, one-sentence, short or long open-ended |
| answer_length* | Length of answer |
| reasoning* | Replication vs reasoning |
| question_difficulty* | simple / medium / complex |
| modalities* | text / table / multimodal |
| num_sources | Number of supporting spans |
| source_spread* | Distance between first and last span |
| sources_position* | Positional clustering proxy |
| file_length* | Document length |

\* available for synthetic benchmarks

------------------------------------------------------------------------

## Experiments

The code for the experiments of the paper (open-source models answering the questions with the
whole document as context, gpt-6-luna as judge, reasoning and parser ablations) is in
[`experiments/`](experiments/README.md). `tools/export_annotations.py` builds the files of pdfQA-Annotations
from the QA tables.

------------------------------------------------------------------------

# Why pdfQA?

This dataset is intended for:

- PDF parsing and layout understanding
- Financial and sustainability document QA
- Retrieval-augmented generation (RAG)
- Multi-modal document pipelines
- Table extraction and structured reasoning
- Robustness evaluation across preprocessing pipelines



------------------------------------------------------------------------

# Citation
If you use **pdfQA**, please cite:

``` bibtex
@misc{schimanski2026pdfqa,
      title={pdfQA: Diverse, Challenging, and Realistic Question Answering over PDFs}, 
      author={Tobias Schimanski and Imene Kolli and Yu Fan and Ario Saeid Vaghefi and Jingwei Ni and Elliott Ash and Markus Leippold},
      year={2026},
      eprint={2601.02285},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2601.02285}, 
}
```

------------------------------------------------------------------------

# Links

Paper: https://arxiv.org/abs/2601.02285

Hugging Face Dataset: https://huggingface.co/datasets/pdfqa/pdfQA-Benchmark

GitHub Repository: https://github.com/tobischimanski/pdfQA

------------------------------------------------------------------------

# Contact

For questions, please open an issue or contact:

tobias.schimanski@df.uzh.ch
