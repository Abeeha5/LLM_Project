"""
per_item_scores.py
Per-item BERTScore P/R/F1 and ROUGE-L with the organisers' scorer internals. Runs in the SCORER
environment (torch 2.6.0, transformers 4.57.6, bert_score 0.3.12), not the A1 venv; score_official.py
--per-item calls it.

    python per_item_scores.py --scorer-dir third_party/mmcultureqa --gold <gold.jsonl> --pred <prediction.jsonl>
                              --lang <track> --out <per_item.csv>

It follows backbone.evaluate step by step and changes nothing:
  gold     score.build_gold (as score.py builds it), then backbone.load_gold
  preds    backbone.read_submission + backbone.parse_predictions (same id checks, same _clean)
  weights  score.pin_weights(backbone.HUB_REVISION) -> MMCQA_MODEL_DIR, as score.py does
  scorer   backbone.get_scorer() (mmBERT-base, layer 17, idf off, no rescaling, batch 64)
  order    ids sorted, empty answers score 0 and are not sent to the encoder (as evaluate does)
  ROUGE-L  backbone.get_rouge(), rougeL F per item
Writes id,bertscore_f1,bertscore_p,bertscore_r,rougeL and prints the means as JSON (last line).
"""
import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer-dir", required=True, type=Path)
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    sys.path.insert(0, str(args.scorer_dir / "scorer"))
    import backbone  # noqa: E402  the leaderboard's script, unmodified
    import score     # noqa: E402  only build_gold and pin_weights are used

    gold_rows, track = score.build_gold([args.gold], args.lang)
    os.environ.pop("MMCQA_MODEL_DIR", None)
    score.pin_weights(backbone.HUB_REVISION)

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as fh:
        for row in gold_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        gold_path = fh.name
    try:
        gold, released = backbone.load_gold(gold_path)
    finally:
        os.unlink(gold_path)
    rows, fname = backbone.read_submission(str(args.pred))
    ids_lang = {i for i, r in gold.items() if track in r["answer"]}
    lang, preds = backbone.parse_predictions(rows, ids_lang, track, fname)
    gold = {i: gold[i] for i in ids_lang}

    ids = sorted(gold)
    cands = [preds[i] for i in ids]
    refs = [backbone._clean(gold[i]["answer"][lang]) for i in ids]
    P = [0.0] * len(ids); R = [0.0] * len(ids); F = [0.0] * len(ids)
    nz = [k for k, c in enumerate(cands) if c]
    if nz:
        p, r, f = backbone.get_scorer().score([cands[k] for k in nz], [refs[k] for k in nz], verbose=False,
                                              batch_size=backbone.BATCH_SIZE)
        for j, k in enumerate(nz):
            P[k], R[k], F[k] = float(p[j]), float(r[j]), float(f[j])
    rouge = backbone.get_rouge()
    RL = [rouge.score(refs[k], cands[k])["rougeL"].fmeasure if cands[k] else 0.0 for k in range(len(ids))]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "bertscore_f1", "bertscore_p", "bertscore_r", "rougeL"])
        for k, i in enumerate(ids):
            w.writerow([i, repr(F[k]), repr(P[k]), repr(R[k]), repr(RL[k])])
    n = len(ids)
    print(json.dumps({"n": n, "n_empty": n - len(nz), "bertscore_f1": sum(F) / n, "bertscore_p": sum(P) / n,
                      "bertscore_r": sum(R) / n, "rougeL": sum(RL) / n}))


if __name__ == "__main__":
    main()
