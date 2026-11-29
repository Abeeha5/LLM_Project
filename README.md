# MMCultureQA: SemEval-2027 Task 6, Subtask 2 (textual visual QA, en / msa / arz / ajp)

**Team:** Group 3 (Humna Tariq, Abeha Hussain, Meerab Chaudhry, Laibh Noor)

Open-ended answer generation for culturally grounded image questions from the MENA region, in four tracks:
English (`en`), Modern Standard Arabic (`msa`), Egyptian Arabic (`arz`) and Levantine Arabic (`ajp`).
The dev split (1,000 items per track) is the test proxy.

## Assignments

**Assignment 1: EDA and baselines** (repository root). Exploratory data analysis (`eda.py`, `outputs/`,
`EDA_figures.pdf`), image-free floors and a TF-IDF retrieval + reranker baseline (`mmcqa_eval.py`,
`baseline_a.py`), and Baseline B, zero-shot Qwen2.5-VL-3B-Instruct with and without the image
(`mmcqa_baseline_b.ipynb`, `score_b.py`). Error analysis and the dialect probe are in `error_analysis.py` and
`dialect_probe.py`, and the report tables are in `latex_tables/`. Run order is below.

**Assignment 2: LoRA, retrieval and gate** ([`assignment2/`](assignment2/)). LoRA fine-tuning of the
vision-language model per track, a retrieval system, and a gate that chooses between components, all run on
Kaggle. The rules (splits, seed 13, leakage, prediction schema, official scorer) are in
[`assignment2/CONTRACT.md`](assignment2/CONTRACT.md), settings are in
[`assignment2/config.yaml`](assignment2/config.yaml), and official scores are in
[`assignment2/results.csv`](assignment2/results.csv).

**Assignment 3: beam/MBR decoding and retrieval-augmented LoRA** ([`assignment3/`](assignment3/)). Beam
search and MBR selection over sampled candidates, plus RA-LoRA: the two most similar training questions and
their answers go into the prompt, both when the adapter is trained and at inference. The folder holds the
scripts, the Kaggle notebooks, the results, the predictions and the devtest submissions. See
[`assignment3/README.md`](assignment3/README.md) for details, significance tests and reproduction.

## Dev results

BERTScore F1, official scorer configuration (mmBERT-base, layer 17), 1,000 items per track.

| System | en | msa | arz | ajp |
|---|---|---|---|---|
| Random floor | 0.6633 | 0.6191 | 0.6197 | 0.6175 |
| A1 Baseline B (image) | 0.8217 | 0.7288 | 0.6880 | 0.6960 |
| A2 LoRA greedy | 0.8452 | 0.7571 | 0.7451 | 0.7518 |
| **A3 RA-LoRA + beam-4** | **0.8544** | **0.7715** | **0.7589** | **0.7633** |

The A3 numbers come from a re-implementation of the official configuration (`assignment3/scripts/a3_mbr.py`).
It reproduces the official A2 numbers to within 0.0006; see `assignment3/README.md`.

## Data

The data is CC-BY-NC-4.0 and is not in this repository. `fetch_data.py` downloads the parquet files from the
task's Hugging Face dataset into `data/`, and `fetch_data.fetch_devtest()` fetches only the devtest files. The
Hugging Face train/dev files no longer carry the `country`, `category` and `subcategory` columns that the A1
EDA slices on, so don't run the full fetch over a `data/` folder that already has them.

## Assignment 1: run order

Python 3.14, `pip install -r requirements.txt`, seed 13 everywhere. Run from the repository root.
Everything except Baseline B runs on a CPU.

```bash
python fetch_data.py --out data --no-images            # 1. data (see the note above)
python eda.py --data data --out outputs                # 2. EDA: stats.json, flags, features, EDA_figures.pdf
python make_tex_tables.py                              # 3. EDA tables     -> latex_tables/
python mmcqa_eval.py --data data --out outputs/part3   # 4. floors and A1  -> preds/, results.csv
python baseline_a.py --data data --out outputs/part3   # 5. A2, A2 no-pivot, oracle
# 6. mmcqa_baseline_b.ipynb on Kaggle           -> outputs/part3/preds_b/
# 7. mmcqa_baseline_b_fp32_fix.ipynb on Kaggle  -> outputs/part3/preds_b_fix/
python score_b.py --data data --out outputs/part3      # 8. score B, apply preds_b_fix/, bootstrap
python error_analysis.py --out outputs/part3           # 9. error-analysis slices
python make_part3_tables.py                            # 10. result tables -> latex_tables/
python dialect_probe.py                                # 11. dialect probe -> outputs/part3/, latex_tables/
```

Baseline B ran on Kaggle (2x T4) with `Qwen/Qwen2.5-VL-3B-Instruct`, float16, greedy decoding, seed 13.
`mmcqa_baseline_b_fp32_fix.ipynb` reruns in float32 the 16 image answers (4 per track) that came out
degenerate in float16. Both notebooks' outputs are included, so steps 8 to 11 run without a GPU.

The A1 scripts score with the bert-score library defaults (`mmcqa_eval.py`). The organisers' official
scorer was used from A2 on, and `assignment2/results.csv` also holds the official rescoring of the A1
systems.
