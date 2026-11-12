"""
dialect_probe.py

Question: how far does BERTScore (bert-base-multilingual-cased, layer 9, the
scorer used in mmcqa_eval.py) separate a dialect answer from an MSA answer that says
the SAME thing?  If it barely does, the official metric hardly penalises
answering a dialect question in MSA, which is what Qwen does (see error_analysis.py).

Design. Dev ids are identical across the msa, arz and ajp tracks (1,000 parallel
items), so for each item we have the same content in three varieties.  For a
dialect D in {arz, ajp} we score candidates against the gold answer of D:

  same meaning, MSA wording   candidate = MSA gold of the same item
  other meaning, same dialect candidate = D gold of a different item
  other meaning, MSA          candidate = MSA gold of a different item
  system reference            candidate = Baseline B (image) answer, for scale

The "different item" is a fixed cyclic shift of 7 positions.  Every score uses
the scorer of mmcqa_eval.py (same BERTScorer, same settings), so numbers are
comparable with outputs/part3/results.csv.  Token F1 (our tokeniser) is added as
a lexical contrast.

Run from the project root, after mmcqa_eval.py, baseline_a.py and score_b.py:

    python dialect_probe.py --out outputs/part3 --tex latex_tables

Outputs
    outputs/part3/dialect_probe.csv            one row per (dialect, condition)
    outputs/part3/dialect_probe_items.csv      per item scores
    latex_tables/p4_dialect_probe.tex           LaTeX table
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import textutils as T
import mmcqa_eval as E
from error_analysis import MARKERS

SHIFT = 7          # "different item" = item i+7 (cyclic), fixed, no randomness
N_BOOT = 10000
SEED = E.SEED


def load_gold(out, lang):
    p = pd.read_json(Path(out) / "preds" / f"floor_nn_answer_{lang}.jsonl", lines=True)
    return p.set_index("id")["gold"]


def has_marker(text, words):
    return bool(set(words) & set(T.tokenize(text, "arz")))


def ci(x, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def score_pair(cands, refs, lang="arz"):
    """BERTScore (Arabic scorer of mmcqa_eval.py) and token F1 of each candidate."""
    sc = E.get_scorer(lang)
    P, R, F = sc.score(list(cands), list(refs))
    tf = [T.token_f1(c, r, lang) for c, r in zip(cands, refs)]
    return pd.DataFrame({"bs_P": P.numpy(), "bs_R": R.numpy(), "bs_F1": F.numpy(), "tokF1": tf})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/part3")
    ap.add_argument("--tex", default="latex_tables")
    a = ap.parse_args()

    msa = load_gold(a.out, "msa")
    rows, items = [], []
    for d in ["arz", "ajp"]:
        gold = load_gold(a.out, d).reindex(msa.index)
        ids = list(msa.index)
        shift = lambda s: s.iloc[SHIFT:].tolist() + s.iloc[:SHIFT].tolist()
        b = E.load_preds(a.out, "b_qwen3b_image", d).set_index("id").reindex(ids)
        conds = {
            "same meaning, MSA wording": msa.tolist(),
            "other meaning, same dialect": shift(gold),
            "other meaning, MSA wording": shift(msa),
            "Baseline B with image (for scale)": b["pred"].tolist(),
        }
        refs = gold.tolist()
        marked = np.array([has_marker(g, MARKERS["egyptian" if d == "arz" else "levantine"]) for g in refs])
        for name, cands in conds.items():
            s = score_pair(cands, refs, "arz")
            s["id"], s["dialect"], s["condition"] = ids, d, name
            s["ref_has_dialect_marker"] = marked
            items.append(s)
            lo, hi = ci(s.bs_F1)
            rows.append({"dialect": d, "condition": name, "n": len(s), "bs_F1": s.bs_F1.mean(),
                         "bs_ci_low": lo, "bs_ci_high": hi, "tokF1": s.tokF1.mean()})
            if name.startswith("same meaning"):   # items whose reference is clearly dialectal
                m = s[marked]
                lo, hi = ci(m.bs_F1)
                rows.append({"dialect": d, "condition": name + ", dialect-marked refs only", "n": len(m),
                             "bs_F1": m.bs_F1.mean(), "bs_ci_low": lo, "bs_ci_high": hi, "tokF1": m.tokF1.mean()})

    res = pd.DataFrame(rows)
    res.to_csv(Path(a.out) / "dialect_probe.csv", index=False)
    pd.concat(items).to_csv(Path(a.out) / "dialect_probe_items.csv", index=False)
    print(res.round(3).to_string(index=False))

    # share of the chance-to-perfect distance covered by the same-meaning MSA candidate
    for d in ["arz", "ajp"]:
        g = res[res.dialect == d].set_index("condition")
        top, base = g.loc["same meaning, MSA wording", "bs_F1"], g.loc["other meaning, same dialect", "bs_F1"]
        bimg = g.loc["Baseline B with image (for scale)", "bs_F1"]
        print(f"{d}: MSA paraphrase covers {(top - base) / (1 - base):.2f} of the chance-to-perfect range;"
              f" Baseline B covers {(bimg - base) / (1 - base):.2f}")

    # LaTeX table
    order = ["same meaning, MSA wording", "other meaning, same dialect", "other meaning, MSA wording",
             "Baseline B with image (for scale)"]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Candidate against the dialect reference & \multicolumn{2}{c}{Egyptian} & \multicolumn{2}{c}{Levantine} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r" & BERTScore $F_1$ & Token $F_1$ & BERTScore $F_1$ & Token $F_1$ \\", r"\midrule"]
    for c in order:
        cells = []
        for d in ["arz", "ajp"]:
            r = res[(res.dialect == d) & (res.condition == c)].iloc[0]
            cells += [f"{r.bs_F1:.3f}", f"{r.tokF1:.3f}"]
        lines.append(f"{c} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(a.tex).mkdir(parents=True, exist_ok=True)
    (Path(a.tex) / "p4_dialect_probe.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", Path(a.tex) / "p4_dialect_probe.tex")


if __name__ == "__main__":
    main()
