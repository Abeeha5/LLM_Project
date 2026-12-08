# Extra-seed runs (T1, T2): how they were produced

All three RA-LoRA seeds use the same recipe (A2 LoRA r16, alpha 32, lr 1e-4, 500-step cosine schedule, stops at
en 425 / msa 415 / arz 410 / ajp 415, 8,000 train ids, 2 retrieved exemplars in the prompt). Only the training
seed differs (LoRA init, data order, dropout). Kaggle account `abehahussain`, GPU T4 x2, Internet on.

| Seed | Kaggle notebook | Source notebook | Changes to cell 2 | Result |
|---|---|---|---|---|
| 13 | `mmcqa-a3-ralora-train` (humna2003) | `03_ralora_train.ipynb` | none | scores in `../ralora/scores_final.csv` |
| 7 | `notebook518492d5a0` | `05_ralora_extra_seed.ipynb` | `SEED = 7`, `SMOKE = False` | finished, but the 11.3 h guard cut off ajp beam-4 dev (72 of 1,000 rows) |
| 7 (follow-up) | `notebookabf8a9356e` | `06_seed7_finish_ajp_beam4.ipynb` | none (`SEED = 7`) | resumed ajp beam-4 dev to 1,000 rows, float32 fix (4 ids), re-scored all four tracks; 80 min |
| 42 | `notebookc70b51bf20` | `05_ralora_extra_seed.ipynb` | `SEED = 42`, `SMOKE = False` | finished, all files complete |

Seed 7 follow-up inputs: the output of `notebook518492d5a0` (repo, adapters, exemplars, partial predictions),
`humna2003/mmcqa-a2-inputs` and `humna2003/mmcqa-a2-lora`.

Output files (not in git: zips and adapters are ignored by `.gitignore`; kept on Kaggle and shared by WhatsApp):
- `a3_ralora_seed_outputs.zip` of seed 7 (adapters, train logs, incomplete ajp beam-4 file: do not use that file)
- `a3_ralora_seed_outputs.zip` of seed 42 (complete)
- `a3_seed7_followup_outputs.zip` (completed seed-7 dev predictions, corrected scores, logs)

Prediction files of seeds 7 and 42 go in `assignment3/predictions/dev/` as
`ralora_r16_n8000_s{7,42}[_beam4]_{track}.jsonl`, with their `.gen_config.json` files, as for seed 13.
For seed 7 use the files from the follow-up zip.
