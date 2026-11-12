"""
make_tex_tables.py
Turns outputs/stats.json into LaTeX tables (booktabs) so that every number in
the report comes straight from the analysis and never from manual copying.

    python make_tex_tables.py --stats outputs/stats.json --out latex_tables
"""
import argparse
import json
from pathlib import Path

V = ["en", "msa", "arz", "ajp"]
VN = {"en": "English", "msa": "MSA", "arz": "Egyptian", "ajp": "Levantine"}


def pct(x, d=1):
    return "n/a" if x is None else f"{100 * x:.{d}f}\\%"


def num(x, d=0):
    if x is None:
        return "n/a"
    return f"{x:,.{d}f}"


def tabular(cols, header, rows, note=None):
    s = ["\\begin{tabular}{" + cols + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    s += [" & ".join(r) + " \\\\" for r in rows]
    s += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(s) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="outputs/stats.json")
    ap.add_argument("--out", default="latex_tables")
    a = ap.parse_args()
    S = json.load(open(a.stats))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C = S["checks"]
    hdr = ["Check"] + [VN[v] for v in V]

    # integrity and quality
    rows = [["Train items"] + [num(C["sizes"][v]["train"]) for v in V],
            ["Dev items"] + [num(C["sizes"][v]["dev"]) for v in V],
            ["Missing or empty fields (any column)"] +
            [num(sum(sum(C["missing_or_empty"][f"{s}_{v}"].values()) for s in ["train", "dev"])) for v in V],
            ["Duplicate ids"] + [num(C["dup_ids"][f"train_{v}"] + C["dup_ids"][f"dev_{v}"]) for v in V],
            ["Train/dev id overlap"] + [num(C["train_dev_id_overlap"][v]) for v in V],
            ["Train rows sharing a question string"] + [num(C["duplicates"][f"train_{v}"]["dup_question_rows"]) for v in V],
            ["Train rows sharing a full QA pair"] + [num(C["duplicates"][f"train_{v}"]["dup_qa_rows"]) for v in V],
            ["Dev questions also in train (exact)"] + [num(C["duplicates"][f"dev_{v}"]["dev_questions_seen_in_train"]) for v in V]]
    F = S["flags"]
    for key, lab in [("answer_le_2_tokens", "Train answers with 1 or 2 tokens"),
                     ("answer_extreme_long", "Train answers above Q3 + 3 IQR"),
                     ("question_without_qmark", "Train questions without a question mark"),
                     ("untranslated_answer", "Train answers left in English")]:
        rows.append([lab] + [num(F[f"train_{v}"][key]) for v in V])
    (out / "integrity.tex").write_text(tabular("lrrrr", hdr, rows))

    # length statistics
    L = S["length"]
    rows = []
    for v in V:
        q, an = L[f"train_{v}"]["q_tok"], L[f"train_{v}"]["a_tok"]
        ac, sent = L[f"train_{v}"]["a_chr"], S["answer_shape"][v]
        rows.append([VN[v], num(q["median"]), num(q["mean"], 1), num(q["p95"]), num(an["median"]), num(an["mean"], 1),
                     num(an["p95"]), num(an["max"]), num(ac["median"]), pct(sent["share_single_sentence"], 0)])
    (out / "lengths.tex").write_text(tabular(
        "lrrrrrrrrr", ["Variety", "Q med", "Q mean", "Q p95", "A med", "A mean", "A p95", "A max", "A chars med",
                       "A one sentence"], rows))

    # metadata
    M = C["metadata"]
    rows = [[c.title(), num(len_) if (len_ := {"country": C["n_countries"], "category": C["n_categories"],
                                                "subcategory": C["n_subcategories"]}[c]) else "n/a",
             M[c]["largest"].replace("&", "\\&"), pct(M[c]["largest_share"]), M[c]["smallest"].replace("&", "\\&"),
             pct(M[c]["smallest_share"]), f"{M[c]['max_over_min_train']:.2f}", f"{M[c]['js_train_dev']:.4f}"]
            for c in ["country", "category", "subcategory"]]
    (out / "metadata.tex").write_text(tabular(
        "lrlrlrrr", ["Field", "Levels", "Largest", "Share", "Smallest", "Share", "Max/min", "JS train vs dev"], rows))

    # intents
    I = S["question_intent"]
    order = sorted(I, key=lambda k: -I[k]["share"])
    rows = [[k, pct(I[k]["share"]), num(I[k]["a_tok_median"]), pct(I[k]["new_ent"], 0), pct(I[k]["hedge"], 0),
             pct(I[k]["compound"], 0)] for k in order]
    (out / "intents.tex").write_text(tabular(
        "lrrrrr", ["Intent of first clause", "Share", "A med tokens", "New name", "Hedged", "Two-part"], rows))

    # overlap and trivial baselines on dev
    E, R = S["echo"], S["retrieval"]
    rows = [[VN[v], pct(E[f"train_{v}"]["a_echo_mean"], 0), pct(E[f"train_{v}"]["q_cover_mean"], 0),
             f"{E[f'dev_{v}']['copy_rougeL']:.3f}", f"{E[f'dev_{v}']['copy_tokF1']:.3f}",
             f"{R[v]['nn_answer_rougeL']:.3f}", f"{R[v]['nn_answer_tokF1']:.3f}",
             pct(R[v]["dev_nn_sim_ge_0.9"], 1), f"{R[v]['nn_tokF1_sim_ge_0.9']:.3f}",
             f"{R[v]['nn_tokF1_sim_lt_0.9']:.3f}"] for v in V]
    (out / "overlap.tex").write_text(tabular(
        "lrrrrrrrrr", ["Variety", "Echo", "Q reuse", "Copy RL", "Copy F1", "NN RL", "NN F1", "Sim $\\geq$ 0.9",
                       "NN F1 near", "NN F1 rest"], rows))

    # vocabulary and script
    Vb, Sc = S["vocab"], S["script"]
    rows = [[VN[v], num(Vb[v]["answer"]["train_tokens"]), num(Vb[v]["answer"]["train_types"]),
             pct(Vb[v]["answer"]["hapax_share_of_types"], 0), pct(Vb[v]["answer"]["dev_oov_token_rate"]),
             pct(Vb[v]["question"]["dev_oov_token_rate"]),
             "n/a" if v == "en" else f"{Sc[v]['len_ratio_vs_en_median']:.2f}",
             "n/a" if v == "en" else pct(Sc[v]["a_has_latin"]),
             "n/a" if v == "en" else pct(Sc[v]["a_space_punct"])] for v in V]
    (out / "vocab_script.tex").write_text(tabular(
        "lrrrrrrrr", ["Variety", "A tokens", "A types", "Hapax", "A OOV dev", "Q OOV dev", "Len vs EN",
                      "Latin", "Space+punct"], rows))

    # category cues
    CC = S["category_cues"]
    order = sorted(CC, key=lambda k: -CC[k]["new_ent"])
    rows = [[k.replace("&", "\\&"), num(CC[k]["n"]), num(CC[k]["n_sub"]), num(CC[k]["a_tok_median"]),
             pct(CC[k]["deixis_q"], 0), pct(CC[k]["hedge_a"], 0), pct(CC[k]["new_ent"], 0),
             pct(CC[k]["country_q"], 0)] for k in order]
    (out / "categories.tex").write_text(tabular(
        "lrrrrrrr", ["Category", "Train", "Subcats", "A med", "Points at image", "Hedged", "New name",
                     "Names country"], rows))

    # metadata reliability
    MR = S["metadata_reliability"]
    order = sorted(MR, key=lambda k: -MR[k]["keyword_rate_in_sub"])
    rows = [[k.replace("&", "\\&"), num(MR[k]["n"]), pct(MR[k]["keyword_rate_in_sub"], 0),
             pct(MR[k]["keyword_rate_elsewhere"], 1)] for k in order]
    (out / "meta_reliability.tex").write_text(tabular(
        "lrrr", ["Subcategory", "Train items", "Topic words present", "Background rate"], rows))
    print("tables written to", out)


if __name__ == "__main__":
    main()
