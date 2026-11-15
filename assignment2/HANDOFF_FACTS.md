# A2 handoff facts (LoRA track)

Facts only. All scores are PRELIMINARY (one seed, truncated run, no significance test). As of 2026-11-13.

## 1. Files A2 added

```
fetch_data.py                               (A1 file, extended) fetch_devtest(): devtest parquets, id/image/question only
.gitignore                                  (A1 file, extended) kaggle_upload/, third_party/, kaggle_runs zips
assignment2/
  CONTRACT.md                               rules: splits, leakage, prediction schema, export, scorer, Kaggle Dataset
  config.yaml                               all settings: data, splits, model, lora, train, inference, scorer pins
  requirements-a2.txt                       local + Kaggle package pins, torchao note
  HANDOFF_FACTS.md                          this file
  results.csv                               official-scorer rows (CONTRACT §5), note=PRELIMINARY
  results/section9_lora_r16_n8000.md        section 9 write-up: run table, scores, examples, issues
  results/per_item/<split>/<system>_<track>.csv   per-item BERTScore P/R/F1 + ROUGE-L (12 files)
  scores/<split>/<system>_<track>.json      raw score.py output per file (12 files)
  splits/heldout_ids_{en,msa,arz,ajp}.txt   500 held-out train ids (identical in all tracks)
  splits/lora_train_ids_{en,msa,arz,ajp}.txt  remaining train ids (msa minus the 24 untranslated)
  notebooks/mmcqa_a2_kaggle.ipynb           Kaggle notebook (7 cells): install, settings, inputs, images, train+generate, fp32 fix, summary
  notebooks/build_notebook.py               generates the notebook; edit cells here, then rerun
  scripts/make_splits.py                    draws the splits once (seed 13)
  scripts/a2_common.py                      shared: A1 prompt (verbatim), data/split loading, label masking, schema, records
  scripts/train_lora.py                     LoRA training (fp16 + GradScaler, frozen vision, NaN skip, checkpoints, resume, time budget)
  scripts/generate.py                       greedy generation (base fp16 + adapter or zero-shot), fp32 fix mode, gen_config
  scripts/kaggle_pipeline.py                bash script per GPU, fail-fast per step
  scripts/kaggle_summary.py                 notebook cell 7 summary (robust to missing fields), language check
  scripts/pack_kaggle_inputs.py             builds kaggle_upload/mmcqa-a2-inputs.zip (Dataset)
  scripts/validate_predictions.py           checks prediction files against CONTRACT §3
  scripts/score_official.py                 export + format check + official score.py + results.csv; --per-item
  scripts/per_item_scores.py                per-item scores from the scorer internals (runs in the scorer env)
  tests/conftest.py                         fixtures: config, processor, script runner
  tests/test_prompt.py                      prompt == A1 notebook cell 5
  tests/test_contract.py                    schema in code == CONTRACT table
  tests/test_label_mask.py                  loss only on answer tokens + <|im_end|> (real processor)
  tests/test_dry_run.py                     tiny-model train/generate/fp32-fix/resume/NaN/abort/time budget
  tests/test_pipeline.py                    pipeline fail-fast exit codes (needs Git Bash)
  tests/test_summary.py                     notebook cell 7 on dry-run outputs, missing fields/files
  tests/test_validate_predictions.py        good file passes; duplicate/missing id, leftover needs_fp32 fail
  tests/test_per_item.py                    per-item mean == score.py aggregate on a 5-item toy (needs scorer env)
  predictions/{heldout,dev}/lora_r16_n8000_<track>.jsonl (+ .gen_config.json)   8 LoRA prediction files
  predictions/export/<split>/<system>_<track>/prediction.jsonl   {"id","answer"} exports (8 LoRA + 4 A1 B)
  kaggle_runs/lora_r16_n8000/               unzipped Kaggle Version 1 output (zip itself git-ignored):
    summary_*.csv, language_*.csv           cell 7 tables
    logs/<track>.log, <track>_fp32.log, pipeline_gpu{0,1}.{sh,log}
    predictions/{heldout,dev}/...           as produced on Kaggle (copied to assignment2/predictions/)
    runs_meta/lora_r16_n8000_<track>/       run_config.json, train_log.csv, skipped_items.csv, train_ids.txt, adapted_modules.txt
data/qa/mena/devtest_{en,msa,arz,ajp}.parquet  (not committed) devtest id/image/question
```

Not in the repo: adapters (Kaggle output), images, `third_party/mmcultureqa` (scorer clone), `third_party/scorer-venv`.

## 2. Commands (from repo root, Windows)

```
# A1 venv
set PY="..\..\ASSIGNMENT 1\mmcqa_eda\.venv\Scripts\python.exe"

# local tests (CPU, ~13 min; test_per_item skips without the scorer env, test_pipeline needs Git Bash)
%PY% -m pytest assignment2/tests -q -p no:cacheprovider

# rebuild notebook, pack the Kaggle Dataset zip (upload as new version of mmcqa-a2-inputs)
%PY% assignment2/notebooks/build_notebook.py
%PY% assignment2/scripts/pack_kaggle_inputs.py          -> kaggle_upload/mmcqa-a2-inputs.zip (9.07 MB)

# scorer env (once): pinned clone + Python 3.11-3.13 venv
git clone https://github.com/mmcultureqa-semeval27/mmcultureqa third_party/mmcultureqa
git -C third_party/mmcultureqa checkout 7ec66a47acb82195a288525560c4acb26cb8b7ba
py -3.12 -m venv third_party/scorer-venv
third_party\scorer-venv\Scripts\python.exe -m pip install -r third_party/mmcultureqa/requirements.txt

# validate prediction files
%PY% assignment2/scripts/validate_predictions.py assignment2/predictions

# score LoRA files (results.csv + scores/*.json + exports); add --per-item for per-item CSVs
%PY% assignment2/scripts/score_official.py --note PRELIMINARY --per-item "assignment2/predictions/*/lora_r16_n8000_*.jsonl"
# score A1 files (all of outputs/part3/preds, as dev) -- Role 2
%PY% assignment2/scripts/score_official.py --note PRELIMINARY --per-item --a1 --all-a1
```

Kaggle notebook cell 2 (the only cell to edit):

| setting | smoke | full (Version 1 as run) | default in file |
|---|---|---|---|
| SMOKE | True | False | False |
| N | (128 forced) | 8000 | None (full pool) |
| EPOCHS | 1 | 1 | 1 |
| TIME_BUDGET_MIN | 170 | 200 | 170 |
| SPLITS / DO_DEVTEST | heldout, 16 items | ["heldout","dev"] / False | same |
| TRACKS_GPU0 / GPU1 | en,msa / arz,ajp | en,msa / arz,ajp | same |
| QLORA / SYSTEM | False / None | False / None -> lora_r16_n8000 | same |

Smoke also sets max_steps 8 and forces 1 item per file through the fp32 fix. Run all cells; download `/kaggle/working/a2_outputs.zip`.

## 3. Kaggle facts

- Dataset: `mmcqa-a2-inputs` (private; CC-BY-NC-4.0 data). Images downloaded in-notebook from HF `QCRI/MMCQA-SemEval27` `archives/images_mena_{train,dev,devtest}.zip` (1.749 / 0.183 / 0.187 GB) to `/tmp/mmcqa`.
- Notebook: `mmcqa-a2-lora`, Version 1 = the full run. Adapters: Version 1 output `runs/lora_r16_n8000_<track>/adapter_final/` (also `ckpt-<last step>/`, keep_last_ckpts 1).
- Hardware: 2x Tesla T4, fp16; one track per GPU at a time (en,msa on GPU 0; arz,ajp on GPU 1); fp32 fix uses both GPUs (`device_map="auto"`).
- Env: Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130 (Kaggle's own), transformers 5.16.1, peft 0.21.2, accelerate 1.15.0, bitsandbytes 0.50.2, CUDA 13.0, cuDNN 9.27. `pip uninstall -y torchao` in cell 1 (Kaggle ships torchao 0.10.0).
- Speed (full run): 28.1-29.3 s / optimizer step (eff. batch 16, ~7.6-8.1k tokens/step); generation 1.45 s/item (en), 1.72-1.80 s/item (Arabic tracks), batch 8; fp32 fix 5.8-7.5 s/item. Peak GPU memory: train 9.27-9.43 GB, generation 9.12-9.16 GB.
- Wall: 8.17 h for both pipelines + 6 min fp32 fix. Quota used: Version 1 ≈ 8.3 h + setup; smoke runs: TODO (read from Kaggle).
- Code hash in every run_config/gen_config: `24e5f0324358…` = current local scripts.

## 4. What failed and how it was fixed

| problem | cause | fix |
|---|---|---|
| peft ImportError on Kaggle | Kaggle image ships torchao 0.10.0; peft 0.21.2 rejects it | cell 1: `pip uninstall -y torchao`, asserted gone |
| pipeline logged "done" and exit 0 after train crash | `( a && b; echo done )`: a failing `&&` list does not trigger `set -e` | each step `cmd >> log 2>&1 \|\| { echo FAILED <step> <track> exit $rc; exit $rc; }`; cell 5 raises; cells 6/7 raise on missing files |
| full run did not finish the epoch | smoke measured ~20 s/step; full run 28-29 s/step (cause not investigated) | `--time_budget_min` (200): saves adapter_final, status `truncated_time_budget`, exit 0; runs stopped at 410-425/500 steps; decision: no resume |
| fp16 NaN loss | 27 train images overflow in fp16 (same ids in every track) | loss checked before backward; item skipped and logged (`skipped_items.csv`); abort if >20% of 800 micro-batches |
| fp32 3B does not fit one T4 | ~15 GB of fp32 weights (3.78 B params) vs 15 GB per T4 | separate `generate.py --fp32_fix` pass, `device_map="auto"` over both GPUs, batch 1 |
| scorer env cannot read parquet | organisers' requirements pin numpy<2, pyarrow unpinned; current pyarrow needs numpy 2 | score_official.py passes gold/ids as temporary JSONL |
| 1 degenerate answer after fp32 fix | greedy repetition loop (heldout arz `29b18e5e…`, `راااا…`), not an overflow | kept as is, documented (decision) |
| cell 4 printed one track's image count | count printed once, after the loop | prints per track |

## 5. CONTRACT rules a teammate must not break

- Held-out ids (500, same in all tracks) are never trained on: LoRA, gate, reranker, prompt examples.
- Held-out retrieval excludes the query's own id in every track.
- Dev/devtest never choose a hyperparameter, threshold, checkpoint or gate weight. Dev scored once per final system.
- Inputs = question + image only. Metadata and answers only for slicing.
- The 24 MSA `untranslated_answer` ids: never trained in msa, never held out. Duplicate questions are kept.
- Splits are fixed (seed 13); never redraw.
- Prediction files: `predictions/{split}/{system}_{track}.jsonl`, one row per split id, fields id, track, pred, source (lora|zeroshot|retrieval), system, seed, fp32_fallback, split; no gold. Gate rows: system=gate, source=chosen component.
- Reported numbers: official scorer at commit `7ec66a47…`, HUB_REVISION `c5955035…`, mmBERT L17, never `--no-pin`; rows in results.csv with scorer_commit + hub_revision. `mmcqa_eval.py` (A1) only as a labelled secondary column.
- Never commit data (parquets, images); don't run the full `fetch_data.py` (overwrites metadata parquets).
- Don't edit A1 files or `outputs/part3/` without asking.

## 6. Not done

- A1 rescoring with the official scorer (Role 2): only Baseline B image condition (dev) is scored.
- Retrieval comparison (LoRA vs retrieval vs zero-shot on the same splits).
- Paired bootstrap (10,000 resamples, seed 13) and extra seeds. Per-item CSVs for it now exist (12 files).
- Gate.
- Dialect-marker count (dialect vs MSA share in arz/ajp outputs).
- Devtest generation. Not supported by the notebook as is: a new version starts with an empty `/kaggle/working`, so cell 5 would retrain. Minimal change:
  1. cell 2: `ADAPTERS_FROM = "/kaggle/input/mmcqa-a2-lora/runs"` (Version 1 output added as input), `SYSTEM = "lora_r16_n8000"`, `SPLITS = []`, `DO_DEVTEST = True`;
  2. cell 5, before the pipelines: for each track copy `ADAPTERS_FROM/<SYS>_<t>/{adapter_final, run_config.json, train_ids.txt}` into `run_dir(t)`.

  `train_lora.py --resume` then exits 0 with "adapter_final exists, nothing to do" (checked before any data or model loading), and generate/fp32 fix/summary run unchanged. Optional: skip the train image download in cell 4 (1.75 GB) when no training happens.

## 7. Tables

Run (Kaggle Version 1):

| | en | msa | arz | ajp |
|---|---|---|---|---|
| optimizer steps done / planned | 425 / 500 | 415 / 500 | 410 / 500 | 415 / 500 |
| stopped by | time budget 200 min | time budget | time budget | time budget |
| sec / optimizer step (eff. batch 16) | 28.1 | 28.7 | 29.3 | 28.9 |
| tokens / step | 7,614 | 8,033 | 8,036 | 8,053 |
| train minutes | 200.3 | 200.2 | 200.1 | 200.2 |
| loss, mean of steps 1–10 | 1.169 | 1.834 | 2.506 | 2.321 |
| loss, mean of last 10 steps | 0.896 | 1.270 | 1.464 | 1.353 |
| final loss (last step) | 0.803 | 1.241 | 1.534 | 1.341 |
| LR at stop (peak 1e-4, cosine over 500) | 5.8e-6 | 7.4e-6 | 8.3e-6 | 7.4e-6 |
| train peak GPU memory (GB) | 9.27 | 9.41 | 9.43 | 9.38 |
| items trained on (steps × 16 − NaN-skipped) | 6,773 | 6,614 | 6,535 | 6,614 |
| NaN-skipped items | 27 | 26 | 25 | 26 |
| GradScaler-skipped steps | 1 | 1 | 1 | 1 |
| generation s/item, heldout / dev | 1.45 / 1.45 | 1.80 / 1.75 | 1.75 / 1.74 | 1.73 / 1.72 |
| generation peak GPU memory (GB) | 9.12 | 9.15 | 9.16 | 9.15 |
| generation minutes, heldout + dev | 36.8 | 44.7 | 44.2 | 43.6 |
| fp32 fixes, heldout + dev | 6 + 4 | 6 + 4 | 7 + 4 | 6 + 4 |
| fp32 s/item, heldout / dev | 5.8 / 6.0 | 7.4 / 6.7 | 7.5 / 6.4 | 7.4 / 7.2 |

Scores, dev (1,000 per track), official scorer, PRELIMINARY:

| track | system | BERTScore-F1 | P | R | BLEU | ROUGE-L | coverage |
|---|---|---|---|---|---|---|---|
| en | A1 Baseline B (image) | 0.8217 | 0.8104 | 0.8354 | 20.99 | 0.401 | 1.0 |
| en | LoRA r16 n8000 | 0.8455 | 0.8480 | 0.8447 | 29.04 | 0.472 | 1.0 |
| msa | A1 Baseline B (image) | 0.7288 | 0.7319 | 0.7273 | 10.77 | 0.187 | 1.0 |
| msa | LoRA r16 n8000 | 0.7575 | 0.7673 | 0.7496 | 14.93 | 0.251 | 1.0 |
| arz | A1 Baseline B (image) | 0.6880 | 0.7012 | 0.6773 | 6.82 | 0.143 | 1.0 |
| arz | LoRA r16 n8000 | 0.7456 | 0.7573 | 0.7362 | 14.07 | 0.249 | 1.0 |
| ajp | A1 Baseline B (image) | 0.6960 | 0.7070 | 0.6871 | 7.64 | 0.129 | 1.0 |
| ajp | LoRA r16 n8000 | 0.7520 | 0.7629 | 0.7430 | 14.80 | 0.241 | 1.0 |

ΔF1 (LoRA − Baseline B): en +0.024, msa +0.029, arz +0.058, ajp +0.056.

Held-out (500 per track, LoRA): F1 en 0.8535, msa 0.7636, arz 0.7467, ajp 0.7529; BLEU 30.75 / 16.69 / 14.86 / 15.52; ROUGE-L 0.500 / 0.275 / 0.264 / 0.251.

Per-item check (`score_official.py --per-item`, 2026-11-13): all 12 files (8 LoRA heldout+dev, 4 Baseline B dev) have mean(per-item) == score.py aggregate for BERTScore F1/P/R and ROUGE-L within 1e-6; the largest |diff| is 4.5e-7 (score.py rounds to 6 decimals). Row counts 500 (heldout) / 1,000 (dev); the re-run reproduced every results.csv value unchanged.
