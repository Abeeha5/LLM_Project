# Assignment 2 contract

Rules every script, notebook and teammate follows. If code and this file disagree, the code is wrong.
Settings live in `config.yaml`; this file says what the files look like and what is never allowed.

## 1. Splits

| Split | Where it comes from | Has answers | Used for |
|---|---|---|---|
| `heldout` | 500 train ids, `splits/heldout_ids_{track}.txt` | yes | all tuning: hyperparameters, checkpoint choice, retrieval settings, gate training |
| `lora_train` | the other train ids, `splits/lora_train_ids_{track}.txt` | yes | LoRA training and the retrieval index |
| `dev` | `data/qa/mena/dev_{track}.parquet`, 1,000 per track | yes | final reported numbers only |
| `devtest` | `data/qa/mena/devtest_{track}.parquet`, 1,000 per track | no | leaderboard submissions only |

- **Same ids everywhere.** Train ids are shared by the four tracks, so the held-out ids are identical in every
  track. `lora_train` is identical for en, arz and ajp; msa lacks the 24 untranslated answers.
- **The 24 MSA ids.** These are the `untranslated_answer` rows of `outputs/flags/quality_flags.csv`. They are
  never trained on in MSA and never held out in any track.
- **Fixed draw.** Splits are made once by `scripts/make_splits.py` (seed 13) and committed. Nobody redraws them
  after results exist. A run that trains on a subset records the `--n` it used.

## 2. Leakage rules

1. **Held-out ids are never trained on.** This covers LoRA, the gate, any reranker, and any prompt
   examples, in every track: a held-out id in msa is the same item as in en.
2. **Held-out retrieval excludes itself.** When the retriever answers a held-out query, the index is the
   training pool minus that id, in every track. A query never retrieves its own answer, or the same item in
   another variety.
3. **Dev and devtest are never used for tuning or gate training.** No hyperparameter, threshold, checkpoint
   choice or gate weight may depend on dev or devtest. Dev is scored once per final system. Devtest has no
   answers, so it is only ever submitted.
4. **Allowed inputs.** Inputs are the image and the question only. The answer, metadata (country, category,
   subcategory; withheld at test time and no longer in the HF files) and answer-side EDA columns may be used
   to slice results, never as model or gate inputs.
5. **Retrieval for dev and devtest.** At dev and devtest time the index is the full cleaned train set: 10,000
   ids, or 9,976 for msa.

## 3. Prediction file (internal)

- **Location.** `predictions/{split}/{system}_{track}.jsonl`, UTF-8, one JSON object per line.
- **Coverage.** Exactly one line for each id of the split, with no duplicates and no extras.

| Field | Type | Meaning |
|---|---|---|
| `id` | str | item id (sha256) |
| `track` | str | `en`, `msa`, `arz`, `ajp` |
| `pred` | str | the final answer, possibly empty (an empty answer scores 0) |
| `source` | str | the component that produced `pred`: `lora` (fine-tuned VLM), `zeroshot` (frozen VLM), `retrieval` (a train answer) |
| `system` | str | run name, the same as in the file name, e.g. `lora_r16_gate` |
| `seed` | int | seed of the run |
| `fp32_fallback` | bool | true if the float16 answer was degenerate and this one was regenerated in float32 |
| `split` | str | `heldout`, `dev` or `devtest` |

- **Gate rows.** The gate's rows use `system=gate`, and `source` is set to the component the gate chose
  (`lora`, `zeroshot` or `retrieval`) for that item. `gate` is never a `source` value.

Example:

```json
{"id": "8e12d0…", "track": "arz", "pred": "…", "source": "lora", "system": "lora_r16_gate", "seed": 13, "fp32_fallback": false, "split": "heldout"}
```

- **Extra fields.** Components may add more, such as `retrieval_id`, `retrieval_sim`, `gate_p` or
  `sec_per_item`. Readers ignore fields they do not know.
- **Gold answers.** Not stored in prediction files; they are joined from the parquets when scoring.

## 4. Official submission export

- **Location.** `predictions/export/{split}/{system}_{track}/prediction.jsonl` (zip it for upload).
- **Content.** Built from an internal file by keeping two keys only:

```json
{"id": "<id>", "answer": "<pred>"}
```

- **One track per file.** On the platform the track is chosen in the `Language` field of the upload form.
- **Ids.** The ids must match the split's public file exactly, or the platform rejects the file.
- **Check before uploading.** Run the organisers' format checker on every export:
  `python third_party/mmcultureqa/format_checker/check_format.py --pred prediction.jsonl --lang arz --ids data/qa/mena/devtest_arz.parquet`
- **Upload.** Task 2 is at https://eval.qcri.org/web/challenges/challenge-page/2/overview, phase Dev-test.

## 5. Scoring

- **Primary metric.** BERTScore F1 from the official scorer at
  https://github.com/mmcultureqa-semeval27/mmcultureqa (`scorer/score.py`, which wraps the leaderboard's
  `scorer/backbone.py`, unmodified). Settings: `jhu-clsp/mmBERT-base`, layer 17, idf off, no rescaling, the
  same encoder for every track.
- **What it is not.** The Assignment 1 scorer (`mmcqa_eval.py`: roberta-large for English, mBERT layer 9 for
  Arabic) is not the official metric and gives different numbers. It may be reported as a secondary column,
  labelled as such.
- **Pinned versions.**

  | Item | Value |
  |---|---|
  | scorer commit | `7ec66a47acb82195a288525560c4acb26cb8b7ba` |
  | `HUB_REVISION` | `c5955035435e2bf121cde7f3c8863ef52ff35d82` |
  | scorer packages | torch 2.6.0, transformers 4.57.6, bert_score 0.3.12, sacrebleu 2.5.1, numpy<2, rouge-score, sentencepiece |

  torch 2.6.0 has no Python 3.14 build, so the scorer runs in its own Python 3.11–3.13 environment (or on
  Kaggle), not in the Assignment 1 `.venv`.
- **Setup.**
  ```bash
  git clone https://github.com/mmcultureqa-semeval27/mmcultureqa third_party/mmcultureqa
  git -C third_party/mmcultureqa checkout 7ec66a47acb82195a288525560c4acb26cb8b7ba
  ```
- **Gold file.**
  - dev: the released parquet.
  - heldout: a file named `heldout_{track}.jsonl` with rows `{"id", "answer"}`; the scorer reads the track
    from the end of the file name.
- **Command.**
  ```bash
  python third_party/mmcultureqa/scorer/score.py --gold data/qa/mena/dev_arz.parquet \
      --pred predictions/export/dev/<system>_arz/prediction.jsonl --out <scores>.json
  ```
  The scorer pins the weights to `HUB_REVISION` unless `--no-pin` is given. Never pass `--no-pin` for a
  reported number.
- **Results.** One row per (system, track, split) in `assignment2/results.csv`:

  | Column | Meaning |
  |---|---|
  | `system`, `track`, `split`, `n` | what was scored |
  | `bs_f1`, `bs_p`, `bs_r`, `bleu`, `rouge_l`, `coverage` | the scorer's output; BLEU on its 0–100 scale |
  | `scorer_commit`, `hub_revision`, `backbone` | which scorer produced the row; `backbone` is `mmbert` |
  | `pred_sha256` | hash of the exported `prediction.jsonl` |
  | `scored_at` | ISO date |

  A row without `scorer_commit` and `hub_revision` does not go in the report.
- **Significance.** Paired bootstrap over items (10,000 resamples, seed 13) on the per-item F1, computed from
  the same scorer's per-item scores.

## 6. Kaggle Dataset

- **Name.** `mmcqa-a2-inputs`. It is private: the data is CC-BY-NC-4.0, and we do not redistribute it
  publicly.
- **Build.** `python assignment2/scripts/pack_kaggle_inputs.py` writes `kaggle_upload/mmcqa-a2-inputs.zip`
  (git-ignored), which is uploaded as a new version of the Dataset. Paths inside the zip mirror the repo:

  ```
  data/qa/mena/{train,dev,devtest}_{en,msa,arz,ajp}.parquet   local copies (train/dev keep the metadata columns)
  outputs/flags/quality_flags.csv
  assignment2/config.yaml
  assignment2/CONTRACT.md
  assignment2/splits/*.txt
  assignment2/scripts/{a2_common,train_lora,generate,kaggle_pipeline,kaggle_summary}.py   + their local imports
  fetch_data.py                                              HF repo id and image archive names
  manifest.json                                              sha256 of every file, code hash, build time
  ```

- **Layout on Kaggle.** The notebook copies `assignment2/` and `fetch_data.py` to `/kaggle/working/code`
  (`MMCQA_ROOT`). The data stays in the Dataset mount, or in `/tmp` if the zip has to be unpacked
  (`MMCQA_DATA_ROOT`), so it is never saved as notebook output.

- **Images are not in the Dataset.** The notebook downloads them from Hugging Face itself (Internet on), with
  `hf_hub_download("QCRI/MMCQA-SemEval27", "archives/images_mena_{split}.zip", repo_type="dataset")`, and
  unpacks them to `/tmp/mmcqa`. Every `image` value (`images/<id>.jpg`) resolves under that root: verified for
  all 10,000 train items on 2026-11-12. The train archive is 1.75 GB.
- **Metadata columns.** The local parquets keep `country`, `category` and `subcategory`, which the HF files
  dropped on 2026-10-06. They are for slicing results only (rule 2.4).
- **Records.** Every training run writes `run_config.json` in its run directory, and every prediction file has
  a `<system>_<track>.gen_config.json` next to it. Both hold the config, package versions and the sha256 of the
  scripts (the code hash in `manifest.json`), which identifies the code without git. Notebooks write to
  `/kaggle/working/` only.
