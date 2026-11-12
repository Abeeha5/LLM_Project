"""
make_part3_tables.py
Writes the baseline LaTeX tables (booktabs fragments) from the CSVs in
outputs/part3, so no number in the report is typed by hand.

    python make_part3_tables.py --res outputs/part3 --out latex_tables

Tables written
    p3_results.tex    BERTScore F1 and chance-rescaled F1, every system, every track
    p3_aux.tex        ROUGE-L and BLEU (auxiliary metrics)
    p3_bootstrap.tex  paired bootstrap differences with 95% CIs
    p3_coefs.tex      standardised A2 coefficients
    p3_dialect.tex    dialect and MSA marker rates (error analysis)
    p3_nnsim.tex      B minus A1 by similarity to the nearest train question (error analysis)
    p3_intent.tex     image gain by question intent (error analysis)
"""
import argparse
from pathlib import Path

import pandas as pd

L = ["en", "msa", "arz", "ajp"]
LN = {"en": "English", "msa": "MSA", "arz": "Egyptian", "ajp": "Levantine"}
ROWS = [("floor_random_answer", "Random train answer (chance)"),
        ("floor_copy_question", "Copy the question"),
        ("floor_nn_answer", "A1: nearest train answer"),
        ("a2_rerank", "A2: reranker"),
        ("a2_rerank_nopivot", "A2: reranker, no pivot"),
        ("b_qwen3b_textonly", "B: Qwen2.5-VL-3B, text only"),
        ("b_qwen3b_image", "B: Qwen2.5-VL-3B, with image"),
        ("oracle_top20", "\\textit{Oracle, best of top 20}")]
SYSTEMS_COMPARABLE = [r for r, _ in ROWS if r != "oracle_top20"]


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def signed(x, d=3):
    return f"{x:+.{d}f}".replace("+0.", "+.").replace("-0.", "$-$.")


def write(path, body):
    Path(path).write_text(body + "\n", encoding="utf-8")
    print("wrote", path)


def results_table(R, out):
    best = {l: R[(R.lang == l) & R.system.isin(SYSTEMS_COMPARABLE)].bs_F1.max() for l in L}
    lines = ["\\begin{tabular}{l" + "rr" * 4 + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{LN[l]}}}" for l in L) + " \\\\",
             "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(4)),
             "System & " + " & ".join(["F1 & resc."] * 4) + " \\\\", "\\midrule"]
    for sysname, label in ROWS:
        if sysname == "oracle_top20":
            lines.append("\\midrule")
        cells = []
        for l in L:
            r = R[(R.system == sysname) & (R.lang == l)]
            if r.empty:
                cells += ["--", "--"]
                continue
            f, rs = r.bs_F1.iloc[0], r.bs_F1_resc.iloc[0]
            fs = f"{f:.4f}"
            if sysname != "oracle_top20" and abs(f - best[l]) < 1e-9:
                fs = f"\\textbf{{{fs}}}"
            cells += [fs, f3(rs)]
        lines.append(label + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "p3_results.tex", "\n".join(lines))


def aux_table(R, out):
    lines = ["\\begin{tabular}{l" + "rrr" * 4 + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{LN[l]}}}" for l in L) + " \\\\",
             "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(4)),
             "System & " + " & ".join(["R-L & BLEU & len"] * 4) + " \\\\", "\\midrule"]
    for sysname, label in ROWS:
        if sysname == "oracle_top20":
            lines.append("\\midrule")
        cells = []
        for l in L:
            r = R[(R.system == sysname) & (R.lang == l)]
            if r.empty:
                cells += ["--"] * 3
            else:
                cells += [f3(r.rougeL.iloc[0]), f3(r.bleu.iloc[0]), f"{r.pred_tok_median.iloc[0]:.0f}"]
        lines.append(label + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "p3_aux.tex", "\n".join(lines))


def bootstrap_table(B, out):
    comps = [("a2_rerank", "floor_nn_answer", "A2 $-$ A1"),
             ("a2_rerank_nopivot", "floor_nn_answer", "A2 no pivot $-$ A1"),
             ("b_qwen3b_image", "b_qwen3b_textonly", "B image $-$ B text only"),
             ("b_qwen3b_image", "floor_nn_answer", "B image $-$ A1"),
             ("b_qwen3b_textonly", "floor_nn_answer", "B text only $-$ A1")]
    lines = ["\\begin{tabular}{l" + "c" * 4 + "}", "\\toprule",
             "Comparison & " + " & ".join(LN[l] for l in L) + " \\\\", "\\midrule"]
    for a, b, label in comps:
        cells = []
        for l in L:
            r = B[(B.a == a) & (B.b == b) & (B.lang == l)]
            if r.empty:
                cells.append("--")
                continue
            r = r.iloc[0]
            sig = (r.ci_low > 0) or (r.ci_high < 0)
            d = signed(r["diff"], 4)
            d = f"\\textbf{{{d}}}" if sig else d
            cells.append(f"{d} {{\\scriptsize[{signed(r.ci_low, 4)}, {signed(r.ci_high, 4)}]}}")
        lines.append(label + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "p3_bootstrap.tex", "\n".join(lines))


FEAT = {"q_cover_cand": "Question words covered by candidate", "log_rank": "Retrieval rank (log)",
        "sim": "Question similarity", "sim_gap": "Gap to top-1 similarity", "generic": "Genericness of candidate",
        "len_over_q": "Candidate length / question length (log)", "len_dev": "Deviation from typical length",
        "same_intent": "Same intent$^\\dagger$", "same_compound": "Same two-part flag$^\\dagger$",
        "same_deixis": "Same deixis flag$^\\dagger$", "cand_country": "Candidate names a country$^\\dagger$",
        "country_match": "Country match$^\\dagger$"}


def coef_table(res, out):
    C = {}
    for l in L:
        p = res / f"a2_coefs_{l}_a2_rerank.csv"
        if p.exists():
            C[l] = pd.read_csv(p).set_index("feature")["coef_std"]
    if not C:
        return
    order = C["en"].abs().sort_values(ascending=False).index if "en" in C else list(FEAT)
    lines = ["\\begin{tabular}{l" + "r" * len(C) + "}", "\\toprule",
             "Feature & " + " & ".join(LN[l] for l in C) + " \\\\", "\\midrule"]
    for f in order:
        lines.append(FEAT.get(f, f) + " & " + " & ".join(signed(C[l].get(f, float("nan")), 2) for l in C) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "p3_coefs.tex", "\n".join(lines))


def dialect_table(res, out):
    p = res / "ea_dialect.csv"
    if not p.exists():
        return
    D = pd.read_csv(p)
    src = {"gold": "Gold answers", "A1": "A1 (retrieved)", "B_image": "B with image", "B_text": "B text only"}
    lines = ["\\begin{tabular}{llrrr}", "\\toprule",
             "Track & Source & MSA & Egyptian & Levantine \\\\", "\\midrule"]
    for l in ["msa", "arz", "ajp"]:
        g = D[D.lang == l]
        for i, (_, r) in enumerate(g.iterrows()):
            t = LN[l] if i == 0 else ""
            lines.append(f"{t} & {src.get(r.source, r.source)} & {100 * r.msa_marker_rate:.1f} & "
                         f"{100 * r.egyptian_marker_rate:.1f} & {100 * r.levantine_marker_rate:.1f} \\\\")
        if l != "ajp":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "p3_dialect.tex", "\n".join(lines))


def slice_tables(res, out):
    p = res / "ea_slices.csv"
    if not p.exists():
        return
    S = pd.read_csv(p)
    nn = S[S.slice == "nn_sim_bin"]
    if not nn.empty:
        bins = ["<0.5", "0.5-0.7", "0.7-0.9", ">=0.9 (near duplicate)"]
        lab = {"<0.5": "$<0.5$", "0.5-0.7": "$0.5$--$0.7$", "0.7-0.9": "$0.7$--$0.9$",
               ">=0.9 (near duplicate)": "$\\geq 0.9$ (near duplicate)"}
        lines = ["\\begin{tabular}{l" + "rr" * 4 + "}", "\\toprule",
                 " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{LN[l]}}}" for l in L) + " \\\\",
                 "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(4)),
                 "Nearest train question similarity & " + " & ".join(["$n$ & B$-$A1"] * 4) + " \\\\", "\\midrule"]
        for b in bins:
            cells = []
            for l in L:
                r = nn[(nn.lang == l) & (nn.value == b)]
                cells += (["--", "--"] if r.empty else [str(int(r.n.iloc[0])), signed(r.B_minus_A1.iloc[0])])
            lines.append(lab[b] + " & " + " & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        write(out / "p3_nnsim.tex", "\n".join(lines))
    it = S[S.slice == "intent"]
    if not it.empty:
        order = ["identify entity", "describe features", "type or kind", "event or activity",
                 "significance or meaning", "purpose or inference", "other"]
        lines = ["\\begin{tabular}{lr" + "r" * 4 + "}", "\\toprule",
                 "Intent & $n$ & " + " & ".join(LN[l] for l in L) + " \\\\", "\\midrule"]
        for v in order:
            g = it[it.value == v]
            if g.empty:
                continue
            n = int(g.n.iloc[0])
            cells = [signed(g[g.lang == l].image_gain.iloc[0]) if not g[g.lang == l].empty else "--" for l in L]
            lines.append(f"{v} & {n} & " + " & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        write(out / "p3_intent.tex", "\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="outputs/part3")
    ap.add_argument("--out", default="latex_tables")
    args = ap.parse_args()
    res, out = Path(args.res), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    R = pd.read_csv(res / "results.csv")
    results_table(R, out)
    aux_table(R, out)
    B = pd.concat([pd.read_csv(res / f) for f in ["a2_bootstrap.csv", "b_bootstrap.csv"] if (res / f).exists()])
    bootstrap_table(B, out)
    coef_table(res, out)
    dialect_table(res, out)
    slice_tables(res, out)


if __name__ == "__main__":
    main()
