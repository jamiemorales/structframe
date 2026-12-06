# structframe

This repository contains the code and artifacts for reproducing the results for the paper:

**A Study in Structures: Evaluating Large Language Models Against the Perturbed Tabular Web**

*How does LLM robustness change under structural perturbations in extractive table question answering (TQA)?* To answer this, we implement *StructFrame*, a structural perturbation-evaluation framework that (a) applies typed and leveled programmatic perturbations to tabular input data and (b) evaluates model performance through complementary metric layers.

We instantiate the metric layers and measure model performance using:
- Exact Match (EM)
- Token overlap F1
- LLM-as-Judge (LaJ) accuracy, an effective judge accuracy computed over every example, not only the subset actually sent to the judge

We find that:
- Performance under structural perturbation varies across perturbation types and levels.
- Cell degradation is concentrated when answer-bearing cells are perturbed.
- Models with similar clean performance can exhibit different patterns of perturbation responses.


## Quick Start

The shortest path from cloning the repository to reproducing the results.

### 1. Clone the repository

```bash
git clone https://github.com/jamiemorales/structframe.git
cd structframe
```

### 2. Install the environment using uv

This project uses `uv` for dependency management.

```bash
uv sync
```

The Python version requirement and all dependencies are defined in:

- `pyproject.toml`

### 3. Run the pipeline

`main.py` is the entry point for the full pipeline: prep, perturb, infer and eval.

```bash
python main.py
```

Infer makes real, billed calls to the OpenAI and Hugging Face router APIs, so before committing to a full run (1000 questions x 7 dataset variants x 6 models x 2 datasets), a cheaper check that runs the whole pipeline end to end is available:

```bash
python main.py --smoke_test
```

This runs all 4 stages at a tiny scale (20 questions, 3 per combination), fully isolated under `data/smoke/`.

`OPENAI_API_KEY` and `HF_TOKEN` are read from a local `.env` file (not committed).


## Repository Structure

```text
.
├── code/
│   ├── 00_prep/
│   │   ├── extract_wikisql.py
│   │   ├── extract_wtq.py
│   │   └── qualify_wtq.py
│   ├── 01_perturb/
│   │   ├── perturb_cell.py
│   │   ├── perturb_cell_gold_audit.py
│   │   ├── perturb_col.py
│   │   ├── perturb_col_gold_audit.py
│   │   ├── perturb_hdr.py
│   │   ├── perturb_hdr_gold_audit.py
│   │   ├── perturb_row.py
│   │   └── perturb_row_gold_audit.py
│   ├── 02_infer.py
│   ├── 03_eval.py
│   └── 04_significance.py
├── data/
│   ├── eval_and_significance/
│   ├── infer/
│   │   ├── result_wikisql/
│   │   └── result_wtq/
│   └── prep_and_perturb/
│       ├── wikisql/
│       └── wtq/
├── main.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## Models

| Model key | Provider | Model identifier |
|---|---|---|
| gpt5.2 | OpenAI | `gpt-5.2-2025-12-11` |
| gpt5-mini | OpenAI | `gpt-5-mini-2025-08-07` |
| gpt5-nano | OpenAI | `gpt-5-nano-2025-08-07` |
| gpt-oss-120b | Hugging Face router | `openai/gpt-oss-120b` |
| gpt-oss-20b | Hugging Face router | `openai/gpt-oss-20b` |
| llama3.3-70b | Hugging Face router | `meta-llama/Llama-3.3-70B-Instruct` |


## Dataset

Both datasets are sampled down to 1000 questions each. Every example has one answer and an explicit gold answer cell recorded as a `(row, col)` position in its source table.

Datasets
- **WikiSQL**: sampled from the train split; constrained to lookup questions with one WHERE condition and no aggregation and the answer is the selected column's value in the one matching row.
- **WTQ**: sampled from paired table/QA CSVs; constrained only to questions whose answer matches exactly one cell in the table body.

### Example

A WikiSQL question, from `data/prep_and_perturb/wikisql/wikisql_clean_1k/wikisql_clean_1k.questions.jsonl`:
```json
{
  "id": "1-1341472-12::0::1::c465877c781ede57",
  "table_id": "1-1341472-12",
  "question": "Who was the incumbent of district Georgia 2?",
  "gold_cell": [0, 1],
  "gold_answer": "Sanford Bishop"
}
```

A WTQ question, from `data/prep_and_perturb/wtq/wtq_clean_1k/wtq_clean_1k.questions.jsonl`:
```json
{
  "id": "203-639::nt-10234::3::8::3a8b421fb3dd30ed",
  "table_id": "203-639",
  "question": "who as the first rmc club president of the 20th century?",
  "gold_cell": [3, 8],
  "gold_answer": "Robert Cartwright"
}
```

## License

The code in this repository is released under the MIT License. See `LICENSE`.

The datasets keep their original licenses:
- **WikiSQL** (Zhong et al., 2017) is released under the BSD 3-Clause License by Salesforce: https://github.com/salesforce/WikiSQL
- **WikiTableQuestions** (Pasupat and Liang, 2015) is released under CC BY-SA 4.0: https://ppasupat.github.io/WikiTableQuestions/

The WTQ files in `data/`, including the perturbed versions, are shared under CC BY-SA 4.0.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{morales2026structframe,
  title     = {A Study in Structures: Evaluating Large Language Models Against the Perturbed Tabular Web},
  author    = {Morales, Jamie and Hu, Qinmin Vivian},
  booktitle = {2026 IEEE/WIC International Conference on Web Intelligence and Intelligent Agent Technology (WI-IAT)},
  pages     = {624--629},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/WI-IAT71278.2026.00116}
}
```
