"""
error_analysis.py
White-box error analysis over the saved per-item predictions. No model is run;
everything reads outputs/part3/preds/*.jsonl and the EDA dev feature CSVs.

    python error_analysis.py --out outputs/part3

Answer-side EDA columns (new_ent, a_tok, ...) are used here ONLY to slice the
results, never as model inputs, so there is no label leakage.

Outputs (in --out)
    ea_slices.csv      bs_F1 per system for every slice (category, intent, ...)
    ea_dialect.csv     dialect vs MSA marker rates for gold and predictions
    ea_length.csv      bs_F1, P and R by prediction length bucket
    ea_examples.md     qualitative examples for the report
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import mmcqa_eval as E
import textutils as T

SYSTEMS = {"A1": "floor_nn_answer", "B_image": "b_qwen3b_image", "B_text": "b_qwen3b_textonly"}

# Closed-class words that mark a variety. Kept short and unambiguous on purpose
# (no prefixes, no words that are also common MSA). Normalised like the data.
MARKERS = {
    "egyptian": ["مش", "عشان", "علشان", "ده", "دي", "دول", "كده", "ازاي", "ايه", "فين", "امتي", "بتاع", "بتاعه", "بتاعة",
                 "اوي", "لسه", "اللي"],
    "levantine": ["هيك", "شو", "هاد", "هادا", "هاي", "هدول", "كتير", "منيح", "ليش", "وين", "هلق", "هلا", "مش",
                  "اللي", "شي"],
    "msa": ["ليس", "الذي", "التي", "الذين", "هذا", "هذه", "ذلك", "تلك", "سوف", "لقد"],
}
DIALECT_OF = {"arz": "egyptian", "ajp": "levantine", "msa": None}


def load_all(out, lang):
    """One frame per track: id, question, gold, and each system's pred and scores."""
    base = None
    for tag, sysname in SYSTEMS.items():
        P = E.load_preds(out, sysname, lang)
        keep = ["id", "pred", "bs_F1", "bs_P", "bs_R", "rougeL", "tokF1", "pred_tok"]
        keep = [c for c in keep if c in P]
        P = P[keep].rename(columns={c: f"{c}_{tag}" for c in keep if c != "id"})
        if base is None:
            base = E.load_preds(out, sysname, lang)[["id", "question", "gold"]].merge(P, on="id")
        else:
            base = base.merge(P, on="id")
    return base


def add_slices(D, lang, features_dir, flags_csv):
    F = pd.read_csv(Path(features_dir) / f"dev_{lang}.csv")
    cols = [c for c in ["id", "category", "intent", "compound_q", "new_ent", "deixis_q", "a_tok", "nn_sim"] if c in F]
    D = D.merge(F[cols], on="id", how="left")
    if "a_tok" in D:
        D["gold_len"] = pd.cut(D["a_tok"], [0, 15, 25, 35, 1000], labels=["<=15", "16-25", "26-35", ">35"])
    if "nn_sim" in D:
        # similarity of the dev question to its nearest TRAIN question (eda.nn_retrieval)
        D["nn_sim_bin"] = pd.cut(D["nn_sim"], [-0.01, 0.5, 0.7, 0.9, 1.01],
                                 labels=["<0.5", "0.5-0.7", "0.7-0.9", ">=0.9 (near duplicate)"])
    D["question_is_statement"] = False
    if flags_csv and Path(flags_csv).exists():
        fl = pd.read_csv(flags_csv)
        bad = set(fl[(fl.flag == "question_without_qmark") & (fl.split == "dev") & (fl.lang == lang)]["id"])
        D["question_is_statement"] = D["id"].isin(bad)
    return D


def slice_table(D, lang, metric):
    rows = []
    slices = ["category", "intent", "compound_q", "new_ent", "deixis_q", "gold_len", "nn_sim_bin",
              "question_is_statement"]
    for s in [c for c in slices if c in D]:
        for val, g in D.groupby(s, observed=True):
            r = {"lang": lang, "slice": s, "value": str(val), "n": len(g)}
            for tag in SYSTEMS:
                r[tag] = g[f"{metric}_{tag}"].mean()
            r["image_gain"] = r["B_image"] - r["B_text"]
            r["B_minus_A1"] = r["B_image"] - r["A1"]
            rows.append(r)
    return pd.DataFrame(rows)


def marker_rate(texts, words):
    ws = set(words)
    return float(np.mean([bool(ws & set(T.tokenize(t, "arz"))) for t in texts]))


def dialect_table(D, lang):
    rows = []
    texts = {"gold": D["gold"], "A1": D["pred_A1"], "B_image": D["pred_B_image"], "B_text": D["pred_B_text"]}
    for who, t in texts.items():
        r = {"lang": lang, "source": who, "msa_marker_rate": marker_rate(t, MARKERS["msa"])}
        for d in ["egyptian", "levantine"]:
            r[f"{d}_marker_rate"] = marker_rate(t, MARKERS[d])
        rows.append(r)
    return pd.DataFrame(rows)


def length_table(D, lang):
    rows = []
    for tag in ["B_image", "B_text", "A1"]:
        if f"bs_P_{tag}" not in D:
            continue
        b = pd.cut(D[f"pred_tok_{tag}"], [0, 15, 25, 35, 50, 1000], labels=["<=15", "16-25", "26-35", "36-50", ">50"])
        for val, g in D.groupby(b, observed=True):
            rows.append({"lang": lang, "system": tag, "pred_len": str(val), "n": len(g),
                         "bs_F1": g[f"bs_F1_{tag}"].mean(), "bs_P": g[f"bs_P_{tag}"].mean(),
                         "bs_R": g[f"bs_R_{tag}"].mean()})
    return pd.DataFrame(rows)


def examples(D, lang, metric, k=4):
    def block(title, sub):
        lines = [f"\n#### {lang}: {title}\n"]
        for _, r in sub.iterrows():
            lines.append(f"- **id** {r['id'][:12]}  |  {metric}: A1 {r[f'{metric}_A1']:.3f}, "
                         f"B_image {r[f'{metric}_B_image']:.3f}, B_text {r[f'{metric}_B_text']:.3f}")
            lines.append(f"  - Q: {r['question']}")
            lines.append(f"  - Gold: {r['gold']}")
            lines.append(f"  - A1: {r['pred_A1']}")
            lines.append(f"  - B_image: {r['pred_B_image']}")
            lines.append(f"  - B_text: {r['pred_B_text']}")
        return "\n".join(lines)

    D = D.assign(gain=D[f"{metric}_B_image"] - D[f"{metric}_B_text"],
                 a1_win=D[f"{metric}_A1"] - D[f"{metric}_B_image"])
    out = [block("image helps most (B_image minus B_text)", D.nlargest(k, "gain")),
           block("image hurts most", D.nsmallest(k, "gain")),
           block("retrieval (A1) beats B_image most", D.nlargest(k, "a1_win"))]
    if D["question_is_statement"].any():
        out.append(block("question is an answer-like statement (data artifact)",
                         D[D["question_is_statement"]].head(k)))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/part3")
    ap.add_argument("--features", default="outputs/features")
    ap.add_argument("--flags", default="outputs/flags/quality_flags.csv")
    ap.add_argument("--langs", nargs="+", default=E.VARS)
    ap.add_argument("--metric", default="bs_F1")
    args = ap.parse_args()
    out = Path(args.out)

    S, Dl, L, md = [], [], [], ["# Qualitative examples (auto-extracted)\n"]
    for lang in args.langs:
        D = add_slices(load_all(out, lang), lang, args.features, args.flags)
        metric = args.metric if f"{args.metric}_A1" in D else "tokF1"
        S.append(slice_table(D, lang, metric))
        L.append(length_table(D, lang))
        if lang != "en":
            Dl.append(dialect_table(D, lang))
        md.append(examples(D, lang, metric))

    S = pd.concat(S, ignore_index=True)
    S.to_csv(out / "ea_slices.csv", index=False)
    L = pd.concat(L, ignore_index=True) if L and not all(x.empty for x in L) else pd.DataFrame()
    L.to_csv(out / "ea_length.csv", index=False)
    if Dl:
        pd.concat(Dl, ignore_index=True).to_csv(out / "ea_dialect.csv", index=False)
    (out / "ea_examples.md").write_text("\n".join(md), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("=== Dialect and MSA marker rates (share of texts with at least one marker) ===")
    if Dl:
        print(pd.concat(Dl).round(3).to_string(index=False))
    for s in ["category", "intent", "new_ent", "compound_q", "gold_len", "nn_sim_bin", "question_is_statement"]:
        t = S[S.slice == s]
        if not t.empty:
            print(f"\n=== by {s} ===")
            print(t.drop(columns="slice").round(4).to_string(index=False))
    if not L.empty:
        print("\n=== by prediction length ===")
        print(L.round(4).to_string(index=False))
    print(f"\nExamples written to {out / 'ea_examples.md'}")


if __name__ == "__main__":
    main()
