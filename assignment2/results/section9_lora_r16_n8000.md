# Section 9: LoRA r16, n=8000 (PRELIMINARY)

**Every number here is PRELIMINARY.** It comes from one seed and one truncated run (about 85% of one epoch),
and no significance test has been run yet. The model was not tuned on held-out data, and dev was scored only
for this comparison.

- **System.** `lora_r16_n8000`: one LoRA adapter per track on Qwen2.5-VL-3B-Instruct, with the vision tower
  frozen.
- **Training data.** The same 8,000 train ids in every track (`train_ids_sha256 a629f8b1…`). There is no
  held-out overlap, and the 24 MSA ids are excluded.
- **Records.** Run records are in `assignment2/kaggle_runs/lora_r16_n8000/`, and predictions are in
  `assignment2/predictions/{heldout,dev}/`.
- **Scores.** Scores are in `assignment2/results.csv` (note `PRELIMINARY`) and `assignment2/scores/`.

## 9.1 Run

Kaggle, 2× Tesla T4 (fp16), en+msa on GPU 0 and arz+ajp on GPU 1. Wall time 8.17 h for the two pipelines,
plus 6 min for the fp32 fix on both GPUs.

| | en | msa | arz | ajp |
|---|---|---|---|---|
| optimizer steps done / planned | 425 / 500 | 415 / 500 | 410 / 500 | 415 / 500 |
| stopped by | time budget 200 min | time budget | time budget | time budget |
| sec / optimizer step (eff. batch 16) | 28.1 | 28.7 | 29.3 | 28.9 |
| tokens / step | 7,614 | 8,033 | 8,036 | 8,053 |
| train minutes | 200.3 | 200.2 | 200.1 | 200.2 |
| loss, mean of steps 1–10 | 1.169 | 1.834 | 2.506 | 2.321 |
| loss, mean of last 10 steps | 0.896 | 1.270 | 1.464 | 1.353 |
| final loss (last step, `run_config.final_loss`) | 0.803 | 1.241 | 1.534 | 1.341 |
| LR at stop (peak 1e-4, cosine over 500 steps) | 5.8e-6 | 7.4e-6 | 8.3e-6 | 7.4e-6 |
| train peak GPU memory (GB) | 9.27 | 9.41 | 9.43 | 9.38 |
| items trained on (steps × 16 − NaN-skipped) | 6,773 | 6,614 | 6,535 | 6,614 |
| NaN-skipped items | 27 | 26 | 25 | 26 |
| GradScaler-skipped steps | 1 | 1 | 1 | 1 |
| generation s/item, heldout / dev (fp16, batch 8) | 1.45 / 1.45 | 1.80 / 1.75 | 1.75 / 1.74 | 1.73 / 1.72 |
| generation peak GPU memory (GB) | 9.12 | 9.15 | 9.16 | 9.15 |
| generation minutes, heldout + dev | 36.8 | 44.7 | 44.2 | 43.6 |
| fp32 fixes, heldout + dev | 6 + 4 | 6 + 4 | 7 + 4 | 6 + 4 |
| fp32 s/item, heldout / dev (2 GPUs, `device_map=auto`) | 5.8 / 6.0 | 7.4 / 6.7 | 7.5 / 6.4 | 7.4 / 7.2 |

- **Hyperparameters.**
  - LoRA: r 16, alpha 32, dropout 0.05, on q/k/v/o/gate/up/down of the 36 language-model layers. That is 252
    modules and 29.9 M trainable parameters (0.79% of 3.78 B); the vision tower has 0 trainable parameters.
  - Optimisation: lr 1e-4, cosine schedule with 15 warm-up steps, micro-batch 1 × grad-accum 16, clip 1.0,
    seed 13.
  - Pixels: train 100,352–301,056; inference 200,704–602,112.
  - Decoding: greedy; max new tokens 64 for en and 96 for the Arabic tracks.
  - Prompt: the same prompt as A1 Baseline B.
- **Versions.** Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130, transformers 5.16.1,
  peft 0.21.2, accelerate 1.15.0, bitsandbytes 0.50.2, CUDA 13.0, cuDNN 9.27.
- **Code.** The code hash is `24e5f032…` in every `run_config.json` and `gen_config.json`. It is identical
  to the current local scripts.

## 9.2 Scores (official scorer, mmBERT-base L17)

Scorer settings: `mmcultureqa` commit `7ec66a47`, `HUB_REVISION c5955035`, idf off, no rescaling. CPU
scoring; versions: torch 2.6.0, transformers 4.57.6, bert_score 0.3.12. The comparison is like-for-like: the
same base model, prompt, inference pixels, max new tokens and greedy decoding as A1 Baseline B with the image
condition (`outputs/part3/preds/b_qwen3b_image_*`, its 4 fp32 re-runs per track included).

**Dev (1,000 items per track)**

| track | system | BERTScore-F1 | P | R | BLEU | ROUGE-L | coverage |
|---|---|---|---|---|---|---|---|
| en | A1 Baseline B (image) | 0.8217 | 0.8104 | 0.8354 | 20.99 | 0.401 | 1.0 |
| en | **LoRA r16 n8000** | **0.8455** | 0.8480 | 0.8447 | **29.04** | **0.472** | 1.0 |
| msa | A1 Baseline B (image) | 0.7288 | 0.7319 | 0.7273 | 10.77 | 0.187 | 1.0 |
| msa | **LoRA r16 n8000** | **0.7575** | 0.7673 | 0.7496 | **14.93** | **0.251** | 1.0 |
| arz | A1 Baseline B (image) | 0.6880 | 0.7012 | 0.6773 | 6.82 | 0.143 | 1.0 |
| arz | **LoRA r16 n8000** | **0.7456** | 0.7573 | 0.7362 | **14.07** | **0.249** | 1.0 |
| ajp | A1 Baseline B (image) | 0.6960 | 0.7070 | 0.6871 | 7.64 | 0.129 | 1.0 |
| ajp | **LoRA r16 n8000** | **0.7520** | 0.7629 | 0.7430 | **14.80** | **0.241** | 1.0 |

ΔF1 for LoRA over Baseline B: en +0.024, msa +0.029, arz +0.058, ajp +0.056. The gain is largest in the two
dialects, where Baseline B often answered in MSA rather than the dialect (see 9.3).

**Held-out (500 items per track, LoRA only)**

| track | BERTScore-F1 | BLEU | ROUGE-L |
|---|---|---|---|
| en | 0.8535 | 30.75 | 0.500 |
| msa | 0.7636 | 16.69 | 0.275 |
| arz | 0.7467 | 14.86 | 0.264 |
| ajp | 0.7529 | 15.52 | 0.251 |

Held-out and dev agree within 0.01 F1 in every track.

## 9.3 Example answers (dev; same two ids in every track)

The two ids were drawn with seed 13 from the 996 dev ids that had no fp32 re-run in any track.

**`bc34fff9…` (gathering)**

| track | gold | LoRA r16 n8000 | A1 Baseline B |
|---|---|---|---|
| en | The gathering is likely a celebration or festival, as indicated by the large crowd, festive attire, and colorful balloons. | The gathering appears to be a religious or cultural event, possibly a prayer session or celebration, as people are wearing traditional attire and the area is decorated with colorful balloons. | The gathering is likely a religious event, possibly a prayer session or a celebration, given the large number of people dressed in traditional attire and the presence of colorful balloons. |
| msa | من المحتمل أن يكون التجمع احتفالًا أو مهرجانًا ، كما يتضح من الحشد الكبير ، والملابس الاحتفالية ، والبالونات الملونة. | من المحتمل أن يكون التجمع مسجداً أو مكاناً دينياً، حيث يرتدي الناس الملابس التقليدية والملابس البيضاء، وغالباً ما ترتبط هذه الأزياء بالعبادة أو الاحتفالات الدينية. | الغرض المحتمل للتجمع في الصورة هو إقامة صلاة جماعة في المسجد، حيث يظهر العديد من الناس ملثمين وهم يصليون. |
| arz | التجمع ده غالباً احتفال أو مهرجان، زي ما باين من الزحمة الكبيرة، اللبس اللي فيه بهجة، والبلونات الملونة. | اللمة شكلها مناسبة دينية أو احتفالية، زي ما باين من الناس اللي لابسين لبس تقليدي وكمان الألوان والطقوس اللي باينة. | الهدف الرئيسي لالتقاط صورة مثل هذه هو رؤية حضور كثيف من الناس في مكان معين، ربما يكون هذا الحدث ديني أو ثقافي مهم. |
| ajp | التجمع على الأغلب احتفال أو مهرجان، متل ما بيوضح الحشد الكبير، اللبس الاحتفالي، والبالونات الملونة. | التجمع على الأغلب هو احتفال ديني أو ثقافي، متل ما بيوضح الحشود الماسكين بأوشال وكمان وجود الأضواء والطوابير. | الهدف المحتمل من التجمع في الصورة هو إقامة صلاة جماعة في المسجد، حيث يظهر العديد من الناس ملثمين وهم يصليون. |

**`697171fa…` (pearl sculpture)**

| track | gold | LoRA r16 n8000 | A1 Baseline B |
|---|---|---|---|
| en | The sculpture symbolizes Qatar's historical connection to pearl diving, which was a major industry in the region before the discovery of oil and gas. | The sculpture symbolizes the cultural significance of pearls, which are historically important in the region for trade and craftsmanship. The pearl is a symbol of luxury and wealth, often associated with Bahrain's heritage. | The illuminated sculpture of a pearl inside an oyster shell symbolizes the natural beauty and wealth of the region, particularly in the context of Qatar's significant oil and gas industry, which is often referred to as the "Pearl of the Gulf." |
| msa | يرمز التمثال إلى ارتباط قطر التاريخي بالغوص بحثا عن اللؤلؤ الذي كان صناعة رئيسية في المنطقة قبل اكتشاف النفط والغاز. | يرمز النحت إلى أهمية البحرين كمركز للتجارة والحرف اليدوية، وتحديداً صناعة اللؤلؤ، التي كانت بمثابة رمز للغنى والتراث في المنطقة. | النحت المضيء للؤلؤة داخل صدقة المحار يرمز إلى ثراء ووفرة المنطقة، حيث أن الؤلؤ هو منتج مهم في المنطقة العربية والإسلامية. |
| arz | التمثال بيرمز لعلاقة قطر التاريخية بالغوص على اللؤلؤ، اللي كان صناعة كبيرة في المنطقة قبل ما يلاقوا البترول والغاز. | التمثال بيرمز للتراث البحري والتراث الثقافي، وبيوضح أهمية اللؤلؤ في المنطقة اللي حواليها مراكب ومباني حديثة. | التمثال اللي فيه لؤلؤة منورة جوا صدفة بيرمز لإيه في الصورة دي هو التمثال الشهير لـ "أبوظبي" في الإمارات العربية المتحدة. |
| ajp | التمثال بيرمز لعلاقة قطر التاريخية بالغوص على اللؤلؤ، يلي كان صناعة رئيسية بالمنطقة قبل اكتشاف النفط والغاز. | التمثال المضيء لؤلؤة بيرمز للتراث البحري والحرف التقليدية، خصوصاً معروض على الساحل وخلفية المدينة الحديثة. | التمثال المضيء لؤلؤة جوّا هو تمثال يمثل لؤلؤة كبيرة، وهو معلم سياحي مهم في دولة قطر. |

What the examples show:

- **Register.** LoRA picks up the target dialect (arz `اللمة … زي ما باين`, ajp `متل ما بيوضح`) and the
  gold's sentence shape. On the first item, Baseline B gives the same MSA sentence for msa and ajp, and on the
  second its arz answer echoes the question.
- **Facts.** The facts do not improve. On the pearl item, LoRA names Bahrain (en, msa) or no country at all,
  where the gold says Qatar; Baseline B names Qatar in en and ajp.
- **Length.** Mean answer length in words, as gold / LoRA / Baseline B:

  | track | gold | LoRA | Baseline B |
  |---|---|---|---|
  | en | 25.2 | 24.5 | 30.3 |
  | msa | 21.7 | 19.6 | 22.4 |
  | arz | 21.2 | 18.6 | 19.9 |
  | ajp | 19.9 | 17.8 | 20.2 |

## 9.4 NaN-skipped items

- **Policy.** The loss is checked before backward, and a non-finite item is skipped
  (`runs_meta/*/skipped_items.csv`).
- **The same items in every track.** The skipped items form one set of 27 train ids. 25 were skipped in all
  four tracks. The other 2 (`a6543d07…`, `e80c4768…`) come late in the seed-13 order. Only en reached
  `a6543d07…`; en, msa and ajp reached `e80c4768…`, and arz had stopped before it. Every NaN id that all four
  tracks reached was skipped in all four. So the overflow comes from the image: the answer text, and hence the
  language, makes no difference.

  <details><summary>The 25 ids skipped in all four tracks</summary>

  ```
  0f66a2f2533a440f589ec7caadb22005448b9014a03cc68efe97855ca771b539
  109faf55f1a605aa0d2fd3b1d99e53ecc6108364d028cfc38c5489bacfaa2edc
  13a9b53f5046724f1bf178ba33f1c4dc076300fbd7f5aea4a18057d8ef65cc6a
  28e18489a264543bd85b0672fd2e052265eee1a746aa874affed680c2be4dfce
  2b2a965a4fa4a29e4800780937db8ab502aa60288e01033e757e751433d4eb12
  2fd57cb20c823047882a5d91194bbaa2b676025ea99ae17632cac000242abd46
  31259f465b1c81e910958328afe5f9c21853ed8fd95bed62ae948c18a1cc92e0
  34e8582743da2bee55d46a90b3bf8544bd2907b8bc1d2ad6361703912b696564
  3e5958a977b0f271d56c789f33b57a02e39ea9066c202e4c13ed6e1686405350
  42a5855cf1285eb9d91b07f8e51f0a17390be31924778baebf17cde2cfd2dbaa
  467209db1349f8084672a7678f9b08c0a0e2261909c3812da595736e490e2df6
  55dcacc99b796a5fa4a77da157d8ee7ef49f82f6cad7634c3d1b7584c9fabebc
  5840c7c909427fc6c7fdb9b90f7d2828cca12638b6c8d931f183c4ad4357666c
  6c28a40341754fac54ebdf333609c1cd576fc45d5309ee9b1bbf6827829c61dd
  774557465474358374d3a8a29cca806662cc466cf19870f242c6e62cd576ac2e
  798b5e09246c850eb17d4914e1fa1ce83f182f7fb1de20dd080cf568172746a3
  8357eb676736451b3a5fc6978a31e3b55fcf5f0d9d220b756b3f7826e4173a0d
  8788d8857865ccc6b93b7c6dd18dd2328342bf808ee345c6d4f3894de80fbd80
  b0868d210a21dc19b8a59808572801c07f15c7cdb8433ea6d10adca4269b3b79
  cd42653db8dffcbc1aadf4f4dcdbf2a1bd86145379c91ededdc3f89f4b9ca6b4
  cef5a960743a7931f944651e13c6cbe38338dc06b09bfddd09b26fe654eed384
  dc944a11337c73f196f13a0ee9ef728501ea6a65c3953c1692ef200df71e93db
  e1ab59c0a8e6b59b58058de3ee8edb1ed6e513806b8577fac660397eda661861
  e58fd97a19d6c337742a257294c2ac15a62ea8e2f3975c61731ff335b791a1a7
  ebd88887f5b78641a1465f98656cad02fee76a4198c59491c4f4b9dfd4d502a3
  ```
  </details>
- **What the 25 ids are.** By category: People/Society 8, Culture/Arts 7, Food 4, Vehicles 2, Religion 2,
  Sports 2. By country: Libya 5, Oman 4, Kuwait 3, and 13 others.

## 9.5 Issues to resolve

1. **Truncated training (decided: no resume).** No track finished its epoch (82–85% done), and the tracks
   stopped at different steps (410–425), so they saw different numbers of items (6,535–6,773). This is
   reported as is. A full epoch takes about 240 min per track, not the 198 min projected from the smoke
   run's 20 s/step.
2. **The 27 NaN images.** Find out why they overflow in fp16 (size or aspect ratio of the image, very long
   vision sequences?). They could be dropped explicitly and recorded, or trained with a smaller
   `train_max_pixels`.
3. **One degenerate answer left (decided: kept).** arz heldout `29b18e5e…` is still a repetition loop after
   the fp32 fix (`اليفطة بتقول إن الطريق راااا…`). fp32 does not fix greedy repetition. The answer stays in
   the file unchanged (`fp32_fallback=true`) and is scored as it is; it is 1 of 500 arz held-out items.
4. **No significance yet.** Per-item scores now exist (`assignment2/results/per_item/`, from the scorer's
   own internals; their means equal score.py's aggregates to 1e-6). The paired bootstrap has not been run.
5. **Scorer environment.** The organisers' `requirements.txt` pins `numpy<2` but leaves pyarrow unpinned, and
   current pyarrow needs numpy 2, so their tools cannot read parquet in a fresh env.
   `score_official.py` works around this by passing JSONL gold and id files. Alternatively, pin
   `pyarrow<20` (untested) in the scorer env.
6. **Facts versus register.** The gain looks like it comes mostly from matching register and length, not from
   better facts (see 9.3). An error analysis on held-out is needed before claiming more.
7. **A1 rows in `results.csv`.** Only Baseline B with the image condition is scored here. Role 2 rescores the
   rest of A1 with `python assignment2/scripts/score_official.py --a1 --all-a1 --note PRELIMINARY`.
