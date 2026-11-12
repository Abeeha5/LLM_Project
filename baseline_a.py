"""
baseline_a.py
Baseline A, classical. The task is generation, so the classical baseline
answers by RETRIEVAL: it returns an existing training answer.

    A1  floor_nn_answer (in mmcqa_eval.py). Character TF-IDF over training
        questions, cosine similarity, return the answer of the top hit.
    A2  a2_rerank. Take the top K=20 retrieved candidates and rerank them with
        a Logistic Regression over interpretable (question, candidate) features.
        Arabic tracks also get a2_rerank_nopivot, which drops every feature that
        needs the English version of the item (see PIVOT below).
    --  oracle_top20. The candidate with the best token F1 against the gold
        answer. Uses the gold answer, so it is an UPPER BOUND for reranking,
        never a system.

Run from the project root after mmcqa_eval.py has produced the floors:

    python baseline_a.py --data data --out outputs/part3

Outputs (in --out)
    results.csv, preds/{system}_{lang}.jsonl   via mmcqa_eval.save_run
    a2_coefs_{lang}_{variant}.csv              standardised LR coefficients
    a2_cv_{lang}_{variant}.json                C grid and CV selection scores
    a2_bootstrap.csv                           A2 vs A1 paired bootstrap

TRAINING LABEL. For a query q with gold answer g and candidate answer c,
label = 1 if token_f1(c, g) is above the median token F1 of q's K candidates.
The label is relative to the query, so the model learns which candidate is
better for THIS question rather than which questions are easy.

NO LEAKAGE. (1) Training queries never see themselves as a candidate.
(2) No feature reads the query's gold answer, its metadata or any answer-side
EDA column (that would leak the label). Features read the query QUESTION and the candidate's
TRAIN question and answer, all of which exist at test time. (3) The length
medians and the answer centroid are computed on train only.

PIVOT. Intent, two-part flag, deixis and country features are computed on the
English version of an item (same id in every track), as in the EDA. At test time
the organisers may not ship the English version alongside an Arabic track, so
for Arabic we also report a variant without those features.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import mmcqa_eval as E
import textutils as T

K = 20
SEED = 13
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
BASE_FEATURES = ["sim", "log_rank", "sim_gap", "q_cover_cand", "len_over_q", "generic", "len_dev"]
PIVOT_FEATURES = ["same_intent", "same_compound", "same_deixis", "cand_country", "country_match"]

_WORD2COUNTRY = {w: c for c, ws in T.COUNTRIES.items() for w in ws}


def countries_in(text):
    return {_WORD2COUNTRY[m.lower()] for m in T._COUNTRY_RE.findall(str(text or ""))}


# ============================================================== item level info
def pivot_info(data_dir, split, flags):
    """English-pivot attributes per id (question side, plus the answer country
    for train items, which is legitimate because candidates are train answers)."""
    en = E.load_track(data_dir, split, "en", flags)
    return pd.DataFrame({
        "intent": en["question"].map(T.question_intent_en).values,
        "compound": en["question"].map(T.is_compound_question).values,
        "deixis": en["question"].map(lambda q: bool(T.DEIXIS.search(q))).values,
        "q_countries": en["question"].map(countries_in).values,
        "a_countries": en["answer"].map(countries_in).values,
    }, index=en["id"].values)


def item_info(df, lang, piv):
    info = pd.DataFrame(index=df.index)
    info["q_content"] = df["question"].map(lambda q: set(T.content_tokens(q, lang)))
    info["a_content"] = df["answer"].map(lambda a: set(T.content_tokens(a, lang)))
    info["q_tok"] = df["question"].map(lambda q: len(T.tokenize(q, lang)))
    info["a_tok"] = df["answer"].map(lambda a: len(T.tokenize(a, lang)))
    info["a_counter"] = df["answer"].map(lambda a: Counter(T.tokenize(a, lang)))
    p = piv.reindex(df["id"].values)
    for c in p.columns:
        info[c] = p[c].values
    info["intent"] = info["intent"].fillna("other")
    for c in ["compound", "deixis"]:
        info[c] = info[c].fillna(False).astype(bool)
    for c in ["q_countries", "a_countries"]:
        info[c] = info[c].map(lambda s: s if isinstance(s, set) else set())
    return info


def f1_counters(a, b):
    if not a or not b:
        return 0.0
    same = sum((a & b).values())
    if same == 0:
        return 0.0
    p, r = same / sum(a.values()), same / sum(b.values())
    return 2 * p * r / (p + r)


# ============================================================== retrieval
def question_vectorizer(lang):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True,
                           preprocessor=lambda x: T.normalize(x, lang))


def top_k(Xq, Xtr, k, exclude_self=False):
    """Top k train rows per query, ordered by (similarity desc, train index asc)
    so rank 0 equals the argmax used by A1."""
    idx_all, sim_all = [], []
    for s in range(0, Xq.shape[0], 1000):
        blk = (Xq[s:s + 1000] @ Xtr.T).toarray()
        if exclude_self:
            r = np.arange(blk.shape[0])
            blk[r, s + r] = -1.0
        part = np.argpartition(-blk, k, axis=1)[:, :k]
        ps = np.take_along_axis(blk, part, 1)
        order = np.lexsort((part, -ps), axis=1)
        idx_all.append(np.take_along_axis(part, order, 1))
        sim_all.append(np.take_along_axis(ps, order, 1))
    return np.vstack(idx_all), np.vstack(sim_all)


# ============================================================== features
def build_pairs(Qi, cand_idx, cand_sim, Ci, generic, len_median, use_pivot, q_gold_counter=None):
    """One row per (query, candidate). If q_gold_counter is given, adds the
    label score (token F1 of the candidate answer against the query's gold)."""
    nq, k = cand_idx.shape
    rows = []
    for qi in range(nq):
        q = Qi.iloc[qi]
        med = len_median.get((q["intent"], q["compound"]), len_median["_all"]) if use_pivot else len_median["_all"]
        top1 = cand_sim[qi, 0]
        for r in range(k):
            ci = cand_idx[qi, r]
            c = Ci.iloc[ci]
            row = {
                "q": qi, "cand": ci, "rank": r,
                "sim": cand_sim[qi, r],
                "log_rank": np.log1p(r),
                "sim_gap": top1 - cand_sim[qi, r],
                "q_cover_cand": len(q["q_content"] & c["a_content"]) / len(q["q_content"]) if q["q_content"] else 0.0,
                "len_over_q": np.log((c["a_tok"] + 1) / (q["q_tok"] + 1)),
                "generic": generic[ci],
                "len_dev": abs(np.log((c["a_tok"] + 1) / (med + 1))),
            }
            if use_pivot:
                row.update({
                    "same_intent": float(q["intent"] == c["intent"]),
                    "same_compound": float(q["compound"] == c["compound"]),
                    "same_deixis": float(q["deixis"] == c["deixis"]),
                    "cand_country": float(bool(c["a_countries"])),
                    "country_match": float(bool(q["q_countries"] & c["a_countries"])),
                })
            if q_gold_counter is not None:
                row["score"] = f1_counters(c["a_counter"], q_gold_counter[qi])
            rows.append(row)
    P = pd.DataFrame(rows)
    if "score" in P:
        med_q = P.groupby("q")["score"].transform("median")
        P["label"] = (P["score"] > med_q).astype(int)
    return P


def pick(P, proba):
    """Highest probability candidate per query (ties go to the better rank)."""
    P = P.assign(p=proba)
    P = P.sort_values(["q", "p", "rank"], ascending=[True, False, True])
    return P.groupby("q", sort=True).head(1)


# ============================================================== training
def fit_with_cv(P, feats):
    groups = P["q"].values
    gkf = GroupKFold(n_splits=5)
    cv = {}
    rank0 = P[P["rank"] == 0]["score"].mean()
    for C in C_GRID:
        picked = []
        for tr, te in gkf.split(P, groups=groups):
            sc = StandardScaler().fit(P.iloc[tr][feats])
            m = LogisticRegression(C=C, max_iter=2000, random_state=SEED)
            m.fit(sc.transform(P.iloc[tr][feats]), P.iloc[tr]["label"])
            Pte = P.iloc[te]
            picked.append(pick(Pte, m.predict_proba(sc.transform(Pte[feats]))[:, 1])["score"])
        cv[C] = float(pd.concat(picked).mean())
    best_C = max(cv, key=cv.get)
    sc = StandardScaler().fit(P[feats])
    model = LogisticRegression(C=best_C, max_iter=2000, random_state=SEED).fit(sc.transform(P[feats]), P["label"])
    info = {"cv_selected_tokF1_by_C": cv, "best_C": best_C, "cv_rank0_tokF1": float(rank0),
            "train_pairs": int(len(P)), "positive_share": float(P["label"].mean())}
    return sc, model, info


# ============================================================== one track
def run_track(args, lang, piv_tr, piv_dv):
    out = Path(args.out)
    train = E.load_track(args.data, "train", lang, args.flags)
    dev = E.load_track(args.data, "dev", lang)
    print(f"\n[{lang}] train {len(train)}  dev {len(dev)}")

    Ci = item_info(train, lang, piv_tr)
    Di = item_info(dev, lang, piv_dv)

    vec = question_vectorizer(lang)
    Xtr = vec.fit_transform(train["question"])
    Xdv = vec.transform(dev["question"])
    tr_idx, tr_sim = top_k(Xtr, Xtr, args.k, exclude_self=True)
    dv_idx, dv_sim = top_k(Xdv, Xtr, args.k)

    avec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True,
                           preprocessor=lambda x: T.normalize(x, lang))
    Xa = avec.fit_transform(train["answer"])
    centroid = np.asarray(Xa.mean(axis=0)).ravel()
    generic = np.asarray(Xa @ (centroid / np.linalg.norm(centroid))).ravel()

    len_median = Ci.groupby(["intent", "compound"])["a_tok"].median().to_dict()
    len_median["_all"] = float(Ci["a_tok"].median())

    tr_gold = list(Ci["a_counter"])
    dv_gold = list(Di["a_counter"])
    variants = {"a2_rerank": True}
    if lang != "en":
        variants["a2_rerank_nopivot"] = False

    boot = []
    for name, use_pivot in variants.items():
        feats = BASE_FEATURES + (PIVOT_FEATURES if use_pivot else [])
        Ptr = build_pairs(Ci, tr_idx, tr_sim, Ci, generic, len_median, use_pivot, tr_gold)
        sc, model, info = fit_with_cv(Ptr, feats)
        print(f"  {name:20s} best C {info['best_C']}  CV picked tokF1 {info['cv_selected_tokF1_by_C'][info['best_C']]:.4f}"
              f"  vs rank0 {info['cv_rank0_tokF1']:.4f}")

        Pdv = build_pairs(Di, dv_idx, dv_sim, Ci, generic, len_median, use_pivot, dv_gold)
        sel = pick(Pdv, model.predict_proba(sc.transform(Pdv[feats]))[:, 1])
        preds = train["answer"].iloc[sel["cand"].values].tolist()
        extra = pd.DataFrame({"chosen_rank": sel["rank"].values, "chosen_sim": sel["sim"].values,
                              "chosen_train_id": train["id"].iloc[sel["cand"].values].values})
        summary, item = E.evaluate(preds, dev["answer"].tolist(), lang, bertscore=not args.no_bertscore)
        E.save_run(out, name, lang, dev, preds, summary, item, extra)
        print(f"  {name:20s} " + "  ".join(f"{k} {v:.4f}" for k, v in summary.items() if isinstance(v, float))
              + f"  | picked rank 0 for {(sel['rank'] == 0).mean():.1%} of questions")

        coefs = pd.DataFrame({"feature": feats, "coef_std": model.coef_[0]})
        coefs = coefs.reindex(coefs["coef_std"].abs().sort_values(ascending=False).index)
        coefs.to_csv(out / f"a2_coefs_{lang}_{name}.csv", index=False)
        info["dev_share_rank0"] = float((sel["rank"] == 0).mean())
        info["dev_chosen_rank_mean"] = float(sel["rank"].mean())
        json.dump(info, open(out / f"a2_cv_{lang}_{name}.json", "w"), indent=1)
        boot.append(name)

    # oracle (analysis only): best candidate by token F1 against the dev gold
    Pdv = build_pairs(Di, dv_idx, dv_sim, Ci, generic, len_median, False, dv_gold)
    orc = Pdv.sort_values(["q", "score", "rank"], ascending=[True, False, True]).groupby("q", sort=True).head(1)
    preds = train["answer"].iloc[orc["cand"].values].tolist()
    summary, item = E.evaluate(preds, dev["answer"].tolist(), lang, bertscore=not args.no_bertscore)
    E.save_run(out, "oracle_top20", lang, dev, preds, summary, item,
               pd.DataFrame({"chosen_rank": orc["rank"].values}))
    print(f"  {'oracle_top20':20s} " + "  ".join(f"{k} {v:.4f}" for k, v in summary.items() if isinstance(v, float)))
    return boot


# ============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--flags", default="outputs/flags/quality_flags.csv")
    ap.add_argument("--out", default="outputs/part3")
    ap.add_argument("--langs", nargs="+", default=E.VARS)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--no-bertscore", action="store_true")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    piv_tr = pivot_info(args.data, "train", args.flags)
    piv_dv = pivot_info(args.data, "dev", args.flags)

    systems = set()
    for lang in args.langs:
        systems.update(run_track(args, lang, piv_tr, piv_dv))

    res = pd.read_csv(Path(args.out) / "results.csv")
    print()
    E.show(res[res.lang.isin(args.langs)])

    metric = "tokF1" if args.no_bertscore else "bs_F1"
    boot = pd.concat([E.compare(args.out, s, "floor_nn_answer", langs=args.langs, metric=metric)
                      for s in sorted(systems)], ignore_index=True)
    boot.to_csv(Path(args.out) / "a2_bootstrap.csv", index=False)
    print("\nPaired bootstrap, A2 vs A1 (floor_nn_answer)")
    print(boot.round(4).to_string(index=False))

    print("\nTop coefficients (standardised)")
    for lang in args.langs:
        for s in sorted(systems):
            p = Path(args.out) / f"a2_coefs_{lang}_{s}.csv"
            if p.exists():
                c = pd.read_csv(p).head(6)
                print(f"  {lang} {s}: " + ", ".join(f"{f} {v:+.2f}" for f, v in zip(c.feature, c.coef_std)))


if __name__ == "__main__":
    main()
