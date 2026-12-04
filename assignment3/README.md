# Assignment 3: Experiments, analysis and the final system

MMCultureQA (SemEval-2027 Task 6), Subtask 2, tracks en / msa / arz / ajp.
A3 builds on the A2 LoRA system (`assignment2/`) and adds two things:

1. **Better decoding.** Beam search (beam 4) and MBR selection over sampled candidates.
2. **Retrieval-augmented LoRA (RA-LoRA), the new approach.** The 2 most similar *training* questions
   and their answers (the A1/A2 character n-gram TF-IDF retriever) go into the prompt as examples,
   both when the adapter is trained and at inference. Everything else is identical to A2: the same
   scripts, the same 8,000 training ids and data order, the same hyperparameters, and the same step
   counts (en 425, msa 415, arz 410, ajp 415 of a 500-step cosine schedule). The examples are the
   only difference from the A2 adapters.

The leakage rules of `assignment2/CONTRACT.md` §2 hold. No held-out item is ever used as an example,
an item never retrieves itself, and dev/devtest use the full train index (rule 2.5).
`scripts/build_exemplars.py` asserts all of this.

## Results (dev, 1,000 items per track, BERTScore F1, official scorer configuration)

| System | en | msa | arz | ajp |
|---|---|---|---|---|
| Random train answer (floor) | 0.6633 | 0.6191 | 0.6197 | 0.6175 |
| A1 best: Baseline B, zero-shot with image | 0.8217 | 0.7288 | 0.6880 | 0.6960 |
| A2: LoRA r16, greedy | 0.8452 | 0.7571 | 0.7451 | 0.7518 |
| A2 LoRA, beam-4 | 0.8528 | 0.7653 | 0.7557 | 0.7599 |
| A3 RA-LoRA, greedy | 0.8471 | 0.7610 | 0.7507 | 0.7559 |
| **A3 RA-LoRA, beam-4 (final system)** | **0.8544** | **0.7715** | **0.7589** | **0.7633** |

Paired bootstrap tests (10,000 resamples, seed 13):

| Comparison | en | msa | arz | ajp |
|---|---|---|---|---|
| RA greedy − A2 greedy (the new approach, isolated) | +0.0020 (p=0.10) | +0.0039 (p=0.005) | +0.0056 (p<0.001) | +0.0041 (p=0.004) |
| RA beam-4 − A2 beam-4 (on top of beam search) | +0.0016 (p=0.15) | +0.0062 (p<0.001) | +0.0032 (p=0.025) | +0.0034 (p=0.014) |
| Final − A2 system | +0.0092 | +0.0145 | +0.0138 | +0.0115 (all p<0.001) |

Held-out (500 items, RA greedy − A2 greedy): en +0.0005, msa +0.0033, arz +0.0075 (p=0.001),
ajp +0.0020. All four are positive, but only arz is significant at this sample size.

**Decoding / MBR** (`results/decoding_mbr/`). Beam-4 alone gives +0.008 to +0.011 over greedy. MBR
over 8 samples + beam + greedy (+ retrieved answers) was chosen on held-out but does not beat plain
beam-4 on dev (−0.002 to +0.003). Retrieved answers are almost never selected (7–10 of 500). The
oracle over the candidate pool is about +0.03 above any selection rule.

**Where RA-LoRA helps** (`results/ralora/gain_by_similarity.csv`). The gain is split by top-1
retrieval similarity:
- msa improves across all similarity bins;
- arz and ajp gain mostly on near-duplicate questions (similarity ≥ 0.9);
- devtest has far fewer near-duplicates than dev (≥ 0.9: 4–8% vs 13–17%).

Reweighting the dev gains to devtest's similarity profile gives a **projected devtest gain of RA
beam-4 over A2 beam-4** of +0.0017 (en), +0.0062 (msa), +0.0017 (arz) and +0.0028 (ajp)
(`results/ralora/projected_devtest_gain.csv`).

**Scorer note.** All A3 numbers come from `scripts/a3_mbr.py` (`Scorer`), a re-implementation of the
official configuration: mmBERT-base at HUB_REVISION c5955035, layer 17 with the final norm applied,
idf off. It reproduces every A2 official number to within 0.0002–0.0006, and reads very slightly
low. Differences between systems are exact. Rescore the final rows with
the organisers' scorer (commit 7ec66a47), the same way Role 2 rescored A2, before putting absolute numbers in the paper.

## Layout

```
assignment3/
  scripts/        a2_common.py, train_lora.py, generate.py   A2 scripts + A3 options (--exemplars, --num_beams,
                                                             --stop_at_step, --seed). Without them, behaviour and
                                                             prompts are byte-identical to A2.
                  build_exemplars.py                         retrieved examples per item, leakage rules asserted
                  a3_mbr.py                                  BERTScore re-implementation, MBR selection, bootstrap
  notebooks/      01_mbr_candidates.ipynb                    8 samples + beam-4 from the A2 adapters (held-out, dev)
                  02_mbr_select_and_score.ipynb              scorer validation, MBR variants, held-out choice, dev
                  03_ralora_train.ipynb                      RA-LoRA training (4 tracks) + generation + scores
                  04_ralora_followup_devtest_analysis.ipynb  devtest generation, exports, similarity analysis
                  05_ralora_extra_seed.ipynb                 the same run with another training seed (SEED = 7 / 42)
                  06_seed7_finish_ajp_beam4.ipynb            seed 7 only: finishes ajp beam-4 dev (cut off by the 05 deadline guard),
                                                             float32 fix, re-scores all four tracks
  results/        decoding_mbr/   variant tables, per-item scores (dev, held-out)
                  ralora/         scores_final.csv, gain_by_similarity.csv, projected_devtest_gain.csv, per-item scores
                  seeds/          scores_seed7_seed42.csv   dev BERTScore F1 of the extra seeds (T1, T2)
  predictions/    {dev,heldout,devtest}/ralora_r16_n8000[_beam4]_{track}.jsonl  (CONTRACT §3 schema)
                  mbr/            MBR selections (dev, held-out)
  submissions/    devtest_{track}/prediction.jsonl   leaderboard format {"id","answer"}, organisers' checker: format OK
```

The adapters (about 120 MB each) are not in git. They are in the output of the Kaggle notebook
`mmcqa-a3-ralora-train` (version 2), under `repo/runs/ralora_r16_n8000_{track}/adapter_final`.

## Reproduce (Kaggle, GPU T4 ×2, Internet on)

All notebooks are self-contained: they write the scripts they need. Inputs are `mmcqa-a2-inputs`
(dataset) and `mmcqa-a2-lora` (A2 outputs); later notebooks also take the outputs of earlier ones.
Always run the smoke cells interactively first, then *Save & Run All (Commit)*.

| Notebook | Extra inputs | Wall time |
|---|---|---|
| 01_mbr_candidates | — | 11.0 h |
| 02_mbr_select_and_score | 01 | 0.5 h |
| 03_ralora_train | 01 (optional, for the A2 beam row) | 11.4 h (deadline-guarded) |
| 04_ralora_followup_devtest_analysis | 03, 01 | 3.0 h |
| 05_ralora_extra_seed | — | about 11 h per seed |
| 06_seed7_finish_ajp_beam4 | output of the seed-7 run of 05 | 1.3 h |

Kaggle-specific fixes are built in:
- torchao is removed, because peft refuses torchao 0.10;
- images are fetched with `hf_hub_download` from `QCRI/MMCQA-SemEval27`;
- a global deadline stops every run before Kaggle's 12-hour limit, so outputs are always saved.

## Open items (A3)

- **Repeated runs.** Seeds 7 and 42 of RA-LoRA are done (`05_ralora_extra_seed.ipynb`; seed 7 needed
  `06_seed7_finish_ajp_beam4.ipynb` for ajp beam-4 dev). Their dev scores are in `results/seeds/scores_seed7_seed42.csv`.
  Still to do: aggregate seeds 13, 7 and 42 (mean ± sd, paired bootstrap vs A2).
- **Error analysis.** A wrong-country check using dev metadata, plus a manual error taxonomy on a
  stratified sample.
- **Official rescoring** of the final rows, and **fixing the A2 related-work citations** before the paper.
- **SemEval.** The test window is 10–31 January 2027. Retrain the final configuration on train + dev,
  then submit. The system paper is due after the evaluation window.
