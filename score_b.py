"""
score_b.py
Scores the Baseline B predictions produced on Kaggle with the SAME scorer as
every other system (mmcqa_eval.evaluate), then runs the key comparisons.

Put the downloaded Kaggle folder at outputs/part3/preds_b/ and run:

    python score_b.py --data data --out outputs/part3

FLOAT16 FAILURES. 4 images (in all four tracks) overflowed in float16 on the T4
and produced answers made only of "!". If outputs/part3/preds_b_fix/ exists (the
float32 rerun notebook), those answers are replaced and flagged fp32_rerun=True.

Systems written to results.csv
    b_qwen3b_image      Qwen2.5-VL-3B zero-shot, image + question
    b_qwen3b_textonly   same prompt without the image (ablation)
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import mmcqa_eval as E
import textutils as T

CONDS = ["image", "textonly"]


def check_file(P, dev, name):
    """Every dev id exactly once, nothing extra. Stops if the Kaggle run was partial."""
    dup = P["id"].duplicated().sum()
    missing = set(dev["id"]) - set(P["id"])
    extra = set(P["id"]) - set(dev["id"])
    if dup or missing or extra:
        raise SystemExit(f"{name}: {dup} duplicate ids, {len(missing)} missing, {len(extra)} unknown. "
                         f"The Kaggle run is incomplete or mixed; do not score it.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs/part3")
    ap.add_argument("--preds", default=None, help="folder with the Kaggle jsonl files (default <out>/preds_b)")
    ap.add_argument("--fix", default=None, help="folder with float32 reruns (default <out>/preds_b_fix if it exists)")
    ap.add_argument("--langs", nargs="+", default=E.VARS)
    args = ap.parse_args()
    out = Path(args.out)
    src = Path(args.preds) if args.preds else out / "preds_b"
    fix_dir = Path(args.fix) if args.fix else out / "preds_b_fix"

    cfg = src / "run_config.json"
    if cfg.exists():
        print("Kaggle run config:", json.dumps(json.load(open(cfg, encoding="utf-8")), ensure_ascii=False)[:400], "...\n")

    diag = []
    for lang in args.langs:
        dev = E.load_track(args.data, "dev", lang)
        for cond in CONDS:
            f = src / f"b_qwen3b_{cond}_{lang}.jsonl"
            if not f.exists():
                print(f"missing {f}, skipped")
                continue
            P = pd.read_json(f, lines=True, dtype={"id": str})
            name = f"b_qwen3b_{cond}"
            check_file(P, dev, f"{name}_{lang}")
            P = dev[["id"]].merge(P, on="id", how="left")   # dev order
            P["fp32_rerun"] = False
            ff = fix_dir / f"b_qwen3b_{cond}_{lang}.jsonl"
            if ff.exists():
                Fx = pd.read_json(ff, lines=True, dtype={"id": str}).set_index("id")
                hit = P["id"].isin(Fx.index)
                P.loc[hit, "pred"] = P.loc[hit, "id"].map(Fx["pred"])
                P.loc[hit, "fp32_rerun"] = True
                print(f"[{lang}] {cond}: replaced {int(hit.sum())} float16 failures with the float32 rerun")
            broken = P["pred"].fillna("").str.fullmatch(r"\s*!+\s*").sum()
            if broken:
                print(f"[{lang}] {cond}: WARNING {broken} answers are still only '!' (float16 overflow)")
            preds = P["pred"].fillna("").astype(str).tolist()

            summary, item = E.evaluate(preds, dev["answer"].tolist(), lang)
            extra = pd.DataFrame({
                "sec_per_item": P["sec_per_item"].values,
                "fp32_rerun": P["fp32_rerun"].values,
                "pred_latin_share": [T.latin_share(p) for p in preds],
                # no final . ! ? or Arabic full stop: likely cut off by max_new_tokens
                "no_final_punct": [not p.rstrip().endswith((".", "!", "?", "\u061f", "\u06d4")) for p in preds],
            })
            E.save_run(out, name, lang, dev, preds, summary, item, extra)
            d = {"system": name, "lang": lang, "empty": float((P["pred"].fillna("").str.strip() == "").mean()),
                 "no_final_punct": float(extra["no_final_punct"].mean()),
                 "sec_per_item": float(extra["sec_per_item"].mean())}
            if lang != "en":
                d["wrong_language"] = float((extra["pred_latin_share"] > 0.5).mean())
            diag.append(d)
            print(f"[{lang}] {name:18s} bs_F1 {summary['bs_F1']:.4f}  rougeL {summary['rougeL']:.4f}  "
                  f"tokF1 {summary['tokF1']:.4f}  median tokens {summary['pred_tok_median']:.0f}")

    D = pd.DataFrame(diag)
    D.to_csv(out / "b_diagnostics.csv", index=False)
    print("\nOutput diagnostics (share of items)")
    print(D.round(4).to_string(index=False))

    res = pd.read_csv(out / "results.csv")
    print()
    E.show(res[res.lang.isin(args.langs)])

    comps = [("b_qwen3b_image", "b_qwen3b_textonly"),   # does the image help?
             ("b_qwen3b_image", "floor_nn_answer"),     # B vs Baseline A (A1)
             ("b_qwen3b_textonly", "floor_nn_answer")]  # generation without image vs retrieval
    boot = pd.concat([E.compare(out, a, b, langs=args.langs) for a, b in comps], ignore_index=True)
    boot.to_csv(out / "b_bootstrap.csv", index=False)
    print("\nPaired bootstrap on BERTScore F1")
    print(boot.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
