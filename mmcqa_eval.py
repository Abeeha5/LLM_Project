"""
mmcqa_eval.py  (v2)
One evaluation function for every baseline, the image-free
floors, chance-rescaled BERTScore and a paired bootstrap for comparisons.

Run from the project root (next to textutils.py), after fetch_data.py:

    python mmcqa_eval.py --data data --out outputs/part3
    python mmcqa_eval.py --out outputs/part3 --compare floor_nn_answer floor_copy_question

Outputs
    outputs/part3/results.csv                 one row per (system, lang)
    outputs/part3/preds/{system}_{lang}.jsonl per item prediction, gold and scores

SCORER NOTE. As of October 2026 the organisers have not published the official
scoring script (it is not in the HF dataset repo). Until they do, BERTScore here
uses the bert-score library defaults per language: roberta-large for English and
bert-base-multilingual-cased for Arabic, no IDF, no baseline rescaling. The
scorer hash is written to results.csv. Predictions are saved per item, so every
number can be rescored with the official script later without rerunning models.

RESCALING NOTE. Raw BERTScore is compressed (any two English sentences score
about 0.83 or more), and bert-score ships no rescaling baseline for Arabic. We
therefore rescale with a CHANCE baseline measured on our own data, the
floor_random_answer system (a random train answer for every dev question):
    bs_F1_resc = (bs_F1 - b) / (1 - b),   b = mean bs_F1 of floor_random_answer
0 means "no better than a random answer from this track", 1 is a perfect match.
It is a linear map per track, so it never changes a ranking. bs_F1 (raw) stays
the official column.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import textutils as T

VARS = ["en", "msa", "arz", "ajp"]
COLS = ["id", "image", "country", "category", "subcategory", "question", "answer"]
BS_LANG = {"en": "en", "msa": "ar", "arz": "ar", "ajp": "ar"}
SEED = 13


# ============================================================== data
def find_file(data_dir, split, lang):
    for ext in ("parquet", "jsonl"):
        hits = sorted(Path(data_dir).rglob(f"*{split}_{lang}.{ext}"))
        hits = [h for h in hits if "/sqa/" not in h.as_posix()]  # Task 1 files are not ours
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{split}_{lang} not found under {data_dir}")


def load_track(data_dir, split, lang, flags_csv=None):
    """One track as a DataFrame. For train, drops the untranslated MSA answers
    listed in quality_flags.csv (EDA quality flag). Dev is never filtered."""
    p = find_file(data_dir, split, lang)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_json(p, lines=True)
    for c in COLS:
        if c not in df:
            df[c] = None
    df = df[COLS].copy()
    df["question"] = df["question"].fillna("").astype(str)
    df["answer"] = df["answer"].fillna("").astype(str)
    if split == "train" and flags_csv and Path(flags_csv).exists():
        fl = pd.read_csv(flags_csv)
        bad = set(fl[(fl.flag == "untranslated_answer") & (fl.split == "train") & (fl.lang == lang)]["id"])
        df = df[~df["id"].isin(bad)]
    return df.reset_index(drop=True)


# ============================================================== metrics
_SCORERS = {}


def get_scorer(lang):
    from bert_score import BERTScorer

    key = BS_LANG[lang]
    if key not in _SCORERS:
        _SCORERS[key] = BERTScorer(lang=key, idf=False, rescale_with_baseline=False, batch_size=32)
    return _SCORERS[key]


def bleu_corpus(preds, golds, lang):
    """Corpus BLEU on OUR tokens (tokenize='none'), so Arabic is tokenised the
    same way as in ROUGE-L and the EDA. Returned on a 0 to 1 scale."""
    import sacrebleu

    hyp = [" ".join(T.tokenize(p, lang)) for p in preds]
    ref = [" ".join(T.tokenize(g, lang)) for g in golds]
    return sacrebleu.corpus_bleu(hyp, [ref], tokenize="none").score / 100


def evaluate(preds, golds, lang, bertscore=True):
    """Returns (summary dict, per item DataFrame). Every baseline uses this."""
    preds = ["" if p is None else str(p) for p in preds]
    golds = ["" if g is None else str(g) for g in golds]
    assert len(preds) == len(golds), "preds and golds differ in length"
    item = pd.DataFrame({
        "rougeL": [T.rouge_l(p, g, lang) for p, g in zip(preds, golds)],
        "tokF1": [T.token_f1(p, g, lang) for p, g in zip(preds, golds)],
        "pred_tok": [len(T.tokenize(p, lang)) for p in preds],
    })
    summary = {"n": len(preds), "rougeL": item.rougeL.mean(), "tokF1": item.tokF1.mean(),
               "bleu": bleu_corpus(preds, golds, lang), "pred_tok_median": item.pred_tok.median()}
    if bertscore:
        sc = get_scorer(lang)
        P, R, F = sc.score(preds, golds)
        item["bs_P"], item["bs_R"], item["bs_F1"] = P.numpy(), R.numpy(), F.numpy()
        summary.update(bs_P=item.bs_P.mean(), bs_R=item.bs_R.mean(), bs_F1=item.bs_F1.mean(), bs_hash=sc.hash)
    return summary, item


# ============================================================== floors
def copy_question(train, dev, lang):
    return dev["question"].tolist()


def random_answer(train, dev, lang):
    """Chance level. A random train answer per dev question, fixed seed. Used as
    the rescaling baseline for BERTScore (see RESCALING NOTE)."""
    rng = np.random.default_rng(SEED)
    return train["answer"].iloc[rng.integers(0, len(train), len(dev))].tolist()


def nn_answer(train, dev, lang, ngram=(2, 4)):
    """A1 / floor. Answer of the most similar TRAIN question. Same settings as
    eda.nn_retrieval so the lexical numbers match stats.json."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, min_df=2, sublinear_tf=True,
                          preprocessor=lambda x: T.normalize(x, lang))
    Xtr = vec.fit_transform(train["question"])
    Xdv = vec.transform(dev["question"])
    sims = (Xdv @ Xtr.T).toarray()
    nn = sims.argmax(1)
    return train["answer"].iloc[nn].tolist()


SYSTEMS = {"floor_random_answer": random_answer, "floor_copy_question": copy_question,
           "floor_nn_answer": nn_answer}


# ============================================================== results table
def add_rescaled(res):
    """bs_*_resc columns from the floor_random_answer row of the same track."""
    if "bs_F1" not in res:
        return res
    for m in ["bs_P", "bs_R", "bs_F1"]:
        res[m + "_resc"] = np.nan
        for lang, g in res.groupby("lang"):
            base = g.loc[g.system == "floor_random_answer", m]
            if base.empty or pd.isna(base.iloc[0]):
                continue
            b = float(base.iloc[0])
            res.loc[g.index, m + "_resc"] = (g[m] - b) / (1 - b)
    return res


def save_run(out, system, lang, dev, preds, summary, item, extra=None):
    out = Path(out)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    rec = dev[["id", "question", "answer"]].rename(columns={"answer": "gold"}).copy().reset_index(drop=True)
    rec["pred"] = list(preds)
    if extra is not None:
        rec = pd.concat([rec, extra.reset_index(drop=True)], axis=1)
    rec = pd.concat([rec, item.reset_index(drop=True)], axis=1)
    rec.to_json(out / "preds" / f"{system}_{lang}.jsonl", orient="records", lines=True, force_ascii=False)

    res_path = out / "results.csv"
    row = {"system": system, "lang": lang, **summary}
    res = pd.read_csv(res_path) if res_path.exists() else pd.DataFrame()
    if not res.empty:
        res = res[~((res.system == system) & (res.lang == lang))]
        res = res.drop(columns=[c for c in res.columns if c.endswith("_resc")])
    res = pd.concat([res, pd.DataFrame([row])], ignore_index=True)
    add_rescaled(res).to_csv(res_path, index=False)


# ============================================================== comparisons
def load_preds(out, system, lang):
    return pd.read_json(Path(out) / "preds" / f"{system}_{lang}.jsonl", lines=True)


def paired_bootstrap(a, b, n_boot=10000, seed=SEED):
    """Paired bootstrap over items for mean(a) - mean(b). Returns the observed
    difference, a 95% CI and the share of resamples where a does NOT beat b
    (a one sided p value)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    boots = d[idx].mean(1)
    return {"diff": float(d.mean()), "ci_low": float(np.quantile(boots, .025)),
            "ci_high": float(np.quantile(boots, .975)), "p_not_better": float((boots <= 0).mean())}


def compare(out, sys_a, sys_b, langs=VARS, metric="bs_F1"):
    rows = []
    for lang in langs:
        try:
            A, B = load_preds(out, sys_a, lang), load_preds(out, sys_b, lang)
        except (FileNotFoundError, ValueError):
            continue
        if metric not in A or metric not in B:
            metric_used = "tokF1"
        else:
            metric_used = metric
        M = A[["id", metric_used]].merge(B[["id", metric_used]], on="id", suffixes=("_a", "_b"))
        r = paired_bootstrap(M[metric_used + "_a"], M[metric_used + "_b"])
        rows.append({"a": sys_a, "b": sys_b, "lang": lang, "metric": metric_used, "n": len(M), **r})
    return pd.DataFrame(rows)


# ============================================================== sanity check
def sanity_check(results, stats_path):
    """Lexical floors must match stats.json. If they do not, the data or the
    tokeniser differs from the EDA and no number in the report can be trusted."""
    S = json.load(open(stats_path, encoding="utf-8"))
    exp = {}
    for l in VARS:
        exp[("floor_copy_question", l)] = (S["echo"][f"dev_{l}"]["copy_rougeL"], S["echo"][f"dev_{l}"]["copy_tokF1"])
    exp[("floor_nn_answer", "en")] = (S["retrieval"]["en"]["nn_answer_rougeL"], S["retrieval"]["en"]["nn_answer_tokF1"])
    ok = True
    for (sysname, l), (rl, f1) in exp.items():
        r = results[(results.system == sysname) & (results.lang == l)]
        if r.empty:
            continue
        d = max(abs(r.rougeL.iloc[0] - rl), abs(r.tokF1.iloc[0] - f1))
        flag = "OK " if d < 2e-3 else "MISMATCH"
        ok &= d < 2e-3
        print(f"  {flag} {sysname:22s} {l:4s} rougeL {r.rougeL.iloc[0]:.4f} vs {rl:.4f}  tokF1 {r.tokF1.iloc[0]:.4f} vs {f1:.4f}")
    print("Sanity check passed." if ok else "Sanity check FAILED. Stop and investigate before going on.")


def show(res):
    cols = [c for c in ["system", "lang", "bs_F1", "bs_F1_resc", "bs_P", "bs_R", "rougeL", "tokF1", "bleu",
                        "pred_tok_median"] if c in res]
    print(res[cols].round(4).sort_values(["lang", "system"]).to_string(index=False))


# ============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--flags", default="outputs/flags/quality_flags.csv")
    ap.add_argument("--stats", default="outputs/stats.json")
    ap.add_argument("--out", default="outputs/part3")
    ap.add_argument("--langs", nargs="+", default=VARS)
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--compare", nargs=2, metavar=("SYS_A", "SYS_B"),
                    help="only run a paired bootstrap of SYS_A against SYS_B on saved predictions")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.compare:
        print(compare(out, *args.compare, langs=args.langs).round(4).to_string(index=False))
        return

    for lang in args.langs:
        train = load_track(args.data, "train", lang, args.flags)
        dev = load_track(args.data, "dev", lang)
        print(f"[{lang}] train {len(train)}  dev {len(dev)}")
        for name, fn in SYSTEMS.items():
            preds = fn(train, dev, lang)
            summary, item = evaluate(preds, dev["answer"].tolist(), lang, bertscore=not args.no_bertscore)
            save_run(out, name, lang, dev, preds, summary, item)
            print(f"  {name:22s} " + "  ".join(f"{k} {v:.4f}" for k, v in summary.items() if isinstance(v, float)))

    res = pd.read_csv(out / "results.csv")
    if Path(args.stats).exists():
        print("\nSanity check against EDA stats.json")
        sanity_check(res, args.stats)
    print()
    show(res)
    print("\nPaired bootstrap, nearest answer vs copy the question")
    print(compare(out, "floor_nn_answer", "floor_copy_question", langs=args.langs).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
