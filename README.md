# SemEval 2027 MMCultureQA, Task 2 (Textual Visual QA): EDA, baselines and evaluation

Code and supporting outputs for our SemEval 2027 MMCultureQA Task 2 report. The task is open-ended answer
generation for culturally grounded image questions from the MENA region, in four language tracks:
English (`en`), Modern Standard Arabic (`msa`), Egyptian Arabic (`arz`) and Levantine Arabic (`ajp`).
The dev split is the test proxy, with 1,000 items per track.

## Folder layout

| Path | Contents |
|---|---|
| `fetch_data.py` | Downloads the 8 Task 2 text files (train and dev, 4 tracks) from Hugging Face into `data/` |
| `textutils.py` | Shared tokeniser, Arabic normaliser, cue lexicons, question intent rules, ROUGE-L and token F1 |
| `eda.py` | Exploratory data analysis. Writes `outputs/stats.json`, `outputs/flags/`, `outputs/features/`, figures and `outputs/EDA_figures.pdf` |
| `make_tex_tables.py` | Dataset and EDA LaTeX tables from `outputs/stats.json` |
| `mmcqa_eval.py` | The single scorer used by every system, the image-free floors (random answer, copy-question, and A1 nearest-neighbour answer) and the paired bootstrap |
| `baseline_a.py` | Baseline A, classical retrieval: A2 TF-IDF retrieval with a logistic-regression reranker, A2 without pivot features (Arabic tracks), and the top-20 oracle |
| `mmcqa_baseline_b.ipynb` | Kaggle notebook for Baseline B: Qwen2.5-VL-3B-Instruct, zero-shot, float16, with and without the image, writes `preds_b/` |
| `mmcqa_baseline_b_fp32_fix.ipynb` | Kaggle notebook that reruns in float32 the 4 items per track whose float16 image answer was only exclamation marks (ids in `FAILED_PREFIXES`), writes `preds_b_fix/` |
| `score_b.py` | Scores the Baseline B (Qwen2.5-VL-3B-Instruct) predictions with the same scorer, applies the float32 reruns and runs the bootstrap comparisons |
| `error_analysis.py` | Slices per-item scores by intent, category, length, dialect markers and nearest-neighbour similarity |
| `make_part3_tables.py` | Results, auxiliary metric, bootstrap, coefficient and error-analysis LaTeX tables from `outputs/part3/` |
| `dialect_probe.py` | How far BERTScore separates a dialect reference from a same-meaning MSA answer |
| `EDA_figures.pdf` | All EDA plots, one per page (11 pages), no captions |
| `outputs/stats.json` | Every dataset statistic quoted in the report |
| `outputs/flags/quality_flags.csv` | Items flagged by the quality checks. Nothing was deleted from the data; only the 24 `untranslated_answer` MSA training items are skipped by the baselines |
| `outputs/features/{train,dev}_{en,msa,arz,ajp}.csv` | Per-item feature matrices (see below) |
| `outputs/part3/results.csv` | One row per (system, track): ROUGE-L, token F1, BLEU, BERTScore P/R/F1, chance-rescaled BERTScore and the scorer hash |
| `outputs/part3/preds/*.jsonl` | Per-item predictions with gold answer and per-item scores, 1,000 lines per file (see below) |
| `outputs/part3/preds_b/` | Raw Baseline B output from Kaggle plus `run_config.json` (model, prompts, decoding, versions) |
| `outputs/part3/preds_b_fix/` | Float32 reruns of the 16 Baseline B image answers (4 per track) that came out degenerate in float16 |
| `outputs/part3/a2_coefs_*.csv`, `a2_cv_*.json` | A2 standardised coefficients and cross-validation choice of C |
| `outputs/part3/a2_bootstrap.csv`, `b_bootstrap.csv` | Paired bootstrap differences with 95% confidence intervals |
| `outputs/part3/b_diagnostics.csv` | Baseline B diagnostics per track: empty answers, missing final punctuation, wrong-language answers, seconds per item |
| `outputs/part3/ea_*.csv`, `ea_examples.md` | Error-analysis slices, length buckets, dialect marker rates and qualitative examples |
| `outputs/part3/dialect_probe.csv`, `dialect_probe_items.csv` | Dialect probe summary and per-item scores |
| `latex_tables/` | The LaTeX tables used in the report, regenerated from `outputs/` by the three table scripts |

Prediction files are named `{system}_{track}.jsonl`:

| System | File prefix |
|---|---|
| Random training answer (floor) | `floor_random_answer` |
| Copy the question (floor) | `floor_copy_question` |
| A1, nearest-neighbour answer | `floor_nn_answer` |
| A2, TF-IDF retrieval and reranker | `a2_rerank` |
| A2 without pivot features (msa, arz, ajp only) | `a2_rerank_nopivot` |
| Baseline B, text only | `b_qwen3b_textonly` |
| Baseline B, with image | `b_qwen3b_image` |
| Oracle, best of the top 20 retrieved answers by token F1 against gold (analysis only) | `oracle_top20` |

## Environment

* Python 3.14. Install the dependencies with `pip install -r requirements.txt`.
* Everything except Baseline B runs on a CPU. BERTScore scoring is much faster on a GPU.
* The random seed is 13 everywhere (`mmcqa_eval.SEED`, the bootstraps, and the Baseline B run).

## Data

The data is not bundled. `fetch_data.py` downloads the eight parquet files from the task's Hugging Face
dataset into `data/` (this needs access to huggingface.co). The scripts find the files anywhere under `--data`
as long as the names end in `{split}_{track}.parquet`. Image files are not needed for anything here except
Baseline B.

## Run order

Run all commands from this folder. The defaults match the paths below.

```bash
python fetch_data.py --out data --no-images            # 1. data
python eda.py --data data --out outputs                # 2. EDA: stats.json, flags, features, EDA_figures.pdf
python make_tex_tables.py                              # 3. EDA tables     -> latex_tables/
python mmcqa_eval.py --data data --out outputs/part3   # 4. floors and A1  -> preds/, results.csv
python baseline_a.py --data data --out outputs/part3   # 5. A2, A2 no-pivot, oracle
# 6. mmcqa_baseline_b.ipynb on Kaggle           -> outputs/part3/preds_b/      (see below)
# 7. mmcqa_baseline_b_fp32_fix.ipynb on Kaggle  -> outputs/part3/preds_b_fix/  (see below)
python score_b.py --data data --out outputs/part3      # 8. score B, apply preds_b_fix/, bootstrap
python error_analysis.py --out outputs/part3           # 9. error-analysis slices
python make_part3_tables.py                            # 10. result tables -> latex_tables/
python dialect_probe.py                                # 11. dialect probe -> outputs/part3/, latex_tables/
```

Drop `--no-images` in step 1 to also build `data/image_meta.csv`. If that file exists, `eda.py` adds an image
plot (`11_images`). Without it that page is skipped, which is why the plot numbering jumps from 10 to 12.

`eda.py` writes `EDA_figures.pdf` into `outputs/`. The submitted copy is the one at the root of this folder.

### Baseline B (Kaggle)

Baseline B was run on Kaggle (2x T4 GPUs) with `Qwen/Qwen2.5-VL-3B-Instruct`, frozen weights, float16, greedy
decoding and seed 13, with and without the image. Generation used transformers 5.16.1 and PyTorch 2.11.0. Both
notebooks download the dev text files and the dev image archive from Hugging Face themselves. Scoring is not
done on Kaggle.

1. **`mmcqa_baseline_b.ipynb`** generates all 1,000 dev answers per track in both conditions (image and text
   only). With `RUN_FULL = False` (the saved default) it runs a smoke test on 8 items per track. Set
   `RUN_FULL = True` for the full run. Download the `preds_b` folder from the Output tab and place it at
   `outputs/part3/preds_b/`. The run writes `run_config.json` with the exact system prompt, instructions,
   token limits and pixel limits.
2. **`mmcqa_baseline_b_fp32_fix.ipynb`** reruns, in float32 and the image condition only, the 4 items per
   track (16 in total) whose float16 answer was only exclamation marks. These are the ids listed in
   `FAILED_PREFIXES` inside the notebook, the same 4 images in all four tracks. Prompt, decoding, token caps
   and pixel limits are identical to the main run. Download `preds_b_fix` and place it at
   `outputs/part3/preds_b_fix/`.
3. **`score_b.py`** substitutes the float32 answers for the failed float16 ones and scores everything with
   the same scorer as all other systems.

The outputs of both notebooks are included, so steps 8 to 11 run without a GPU.

## Scoring

The organisers' official scoring script was not available, so BERTScore uses the bert-score library
defaults: `roberta-large` layer 17 for English and `bert-base-multilingual-cased` layer 9 for the three Arabic
tracks, with no IDF weighting and no baseline rescaling. All scoring used bert-score 0.3.12 (the version is
recorded in the `bs_hash` column of `results.csv`). ROUGE-L, token F1 and BLEU use the tokeniser in
`textutils.py`, so Arabic text is not dropped. Every prediction is stored per item, so all numbers can be
rescored with the official script later without rerunning any model.

## Report item -> file

All files under `outputs/part3/` unless a path is given. "A -> B" means script A writes the data and script B
turns it into the LaTeX table.

| Report item | Script | Data -> LaTeX table |
|---|---|---|
| Table 2, integrity and quality checks | `eda.py` -> `make_tex_tables.py` | `outputs/stats.json` (flag counts) -> `latex_tables/integrity.tex`; the flagged items themselves are listed in `outputs/flags/quality_flags.csv` |
| Table 12, A2 reranker coefficients (pivot variant) | `baseline_a.py` -> `make_part3_tables.py` | `a2_coefs_{track}_a2_rerank.csv` -> `latex_tables/p3_coefs.tex` (the `_nopivot` coefficient files are supplementary and not in the table) |
| Table 14, dialect probe (dev, bert-base-multilingual-cased layer 9) | `dialect_probe.py` | `dialect_probe.csv` (per item: `dialect_probe_items.csv`) -> `latex_tables/p4_dialect_probe.tex` |
| Table 15, dev results (BERTScore F1, raw and chance-rescaled) | `mmcqa_eval.py`, `baseline_a.py`, `score_b.py` -> `make_part3_tables.py` | `results.csv` -> `latex_tables/p3_results.tex` |
| Table 16, ROUGE-L and BLEU | same as Table 15 | `results.csv` -> `latex_tables/p3_aux.tex` |
| Table 17, paired bootstrap comparisons | `baseline_a.py`, `score_b.py` -> `make_part3_tables.py` | `a2_bootstrap.csv`, `b_bootstrap.csv` -> `latex_tables/p3_bootstrap.tex` |
| Table 18, image gain by question intent | `error_analysis.py` -> `make_part3_tables.py` | `ea_slices.csv` (slice `intent`) -> `latex_tables/p3_intent.tex` |
| Table 19, dialect and MSA marker rates | `error_analysis.py` -> `make_part3_tables.py` | `ea_dialect.csv` -> `latex_tables/p3_dialect.tex` |
| Table 20, Baseline B minus A1 by nearest-neighbour similarity | `error_analysis.py` -> `make_part3_tables.py` | `ea_slices.csv` (slice `nn_sim_bin`) -> `latex_tables/p3_nnsim.tex` |
| Other EDA tables: lengths, metadata, intents, overlap, categories, vocabulary and script, metadata reliability | `eda.py` -> `make_tex_tables.py` | `outputs/stats.json` -> `latex_tables/{lengths,metadata,intents,overlap,categories,vocab_script,meta_reliability}.tex` |
| EDA figures | `eda.py` | `EDA_figures.pdf` |
| Dataset statistics quoted in the text | `eda.py` | `outputs/stats.json` |
| Qualitative error examples | `error_analysis.py` | `ea_examples.md` |

## Feature matrices

`outputs/features/{split}_{track}.csv` hold one row per item. Only question-side columns are model inputs:
`q_tok`, `q_chr`, `intent`, `compound_q`, `deixis_q`, `country_q`, `q_latin_share`, `ar_wh`. Answer-side
columns (`a_*`, `copy_*`, `hedge_a`, `country_a`, `new_ent`, `n_new_ent`, `same_answer_as_en`,
`len_ratio_vs_en`) and the dev-only `nn_*` scores are used only to slice the results, because they are not
available at test time. The `country`, `category` and `subcategory` metadata are withheld at test time and are
also used only for slicing.
