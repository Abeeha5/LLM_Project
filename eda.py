"""
eda.py
Data understanding and selective EDA for SemEval 2027 MMCultureQA,
Task 2 (Textual Visual QA), MENA region, four language varieties.

    python eda.py --data data --out outputs
    python eda.py --data data --out outputs --bertscore    # optional, needs bert-score and model download

Inputs
    <data>/**/{train,dev}_{en,msa,arz,ajp}.parquet   (or .jsonl)   from fetch_data.py
    <data>/**/image_meta.csv                                     optional

Outputs (in <out>)
    EDA_figures.pdf            every selected figure, one per page, no captions
    figures/*.png              the same figures for Overleaf
    stats.json                 every number quoted in the report
    tables/*.csv               dataset level tables (sizes, checks, metadata, categories ...)
    features/{split}_{lang}.csv   per item engineered features, reused by Baseline A
    flags/*.csv                items flagged by the quality checks (kept, not deleted)

Design rule (from the assignment). We do not compute every possible feature.
Each feature group below answers one question about the task, the data or
likely model behaviour. The question is written above each block.
"""
import argparse
import json
import math
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.feature_extraction.text import TfidfVectorizer

import textutils as T

warnings.filterwarnings("ignore", category=RuntimeWarning)

VARS = ["en", "msa", "arz", "ajp"]
SPLITS = ["train", "dev"]
VNAME = {"en": "English", "msa": "MSA", "arz": "Egyptian", "ajp": "Levantine"}
# Validated categorical slots (fixed order, never cycled)
VCOL = {"en": "#2a78d6", "msa": "#eb6834", "arz": "#1baf7a", "ajp": "#eda100"}
SCOL = {"train": "#2a78d6", "dev": "#eb6834"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEED = 13

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200,
})


# ============================================================== loading
def _find(data_dir, split, lang):
    for ext in ("parquet", "jsonl"):
        hits = sorted(Path(data_dir).rglob(f"*{split}_{lang}.{ext}"))
        hits = [h for h in hits if "/sqa/" not in str(h)]  # Task 1 files are not ours
        if hits:
            return hits[0]
    return None


def load(data_dir):
    frames, missing = [], []
    for split in SPLITS:
        for lang in VARS:
            p = _find(data_dir, split, lang)
            if p is None:
                missing.append(f"{split}_{lang}")
                continue
            df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_json(p, lines=True)
            df["split"], df["lang"] = split, lang
            df["_row"] = np.arange(len(df))
            frames.append(df)
    if missing:
        print("WARNING missing files:", missing)
    D = pd.concat(frames, ignore_index=True)
    for c in ["id", "image", "country", "category", "subcategory", "question", "answer"]:
        if c not in D:
            D[c] = None
    return D


def load_images(data_dir):
    hits = sorted(Path(data_dir).rglob("image_meta.csv"))
    if not hits:
        return None
    im = pd.read_csv(hits[0])
    im["id"] = im["id"].astype(str)
    return im


# ============================================================== helpers
def js_divergence(p, q):
    keys = sorted(set(p) | set(q))
    P = np.array([p.get(k, 0) for k in keys], float)
    Q = np.array([q.get(k, 0) for k in keys], float)
    P, Q = P / P.sum(), Q / Q.sum()
    M = (P + Q) / 2

    def kl(a, b):
        m = a > 0
        return float(np.sum(a[m] * np.log2(a[m] / b[m])))

    return 0.5 * kl(P, M) + 0.5 * kl(Q, M)


def describe(s):
    s = pd.Series(s).dropna().astype(float)
    if s.empty:
        return {}
    return {"mean": s.mean(), "std": s.std(), "min": s.min(), "p5": s.quantile(.05), "p25": s.quantile(.25),
            "median": s.median(), "p75": s.quantile(.75), "p95": s.quantile(.95), "p99": s.quantile(.99),
            "max": s.max()}


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if (o is None or math.isnan(o)) else round(float(o), 5)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ============================================================== 2.1 dataset level checks
def basic_checks(D, out):
    S = {}
    is_blank = lambda s: s.isna() | (s.astype(str).str.strip() == "")

    # sizes
    sizes = D.groupby(["split", "lang"]).size().unstack("lang").reindex(columns=VARS)
    S["sizes"] = sizes.to_dict()
    sizes.to_csv(out / "tables/split_sizes.csv")

    # ids: unique per file, aligned across varieties, disjoint across splits
    ids = {}
    for (split, lang), g in D.groupby(["split", "lang"]):
        ids[(split, lang)] = set(g["id"].astype(str))
        S.setdefault("dup_ids", {})[f"{split}_{lang}"] = int(g["id"].duplicated().sum())
    S["ids_aligned_across_varieties"] = {
        split: all(ids.get((split, l)) == ids.get((split, "en")) for l in VARS) for split in SPLITS}
    S["ids_only_in_some_varieties"] = {
        split: len(set.union(*[ids.get((split, l), set()) for l in VARS]) -
                   set.intersection(*[ids.get((split, l), set()) for l in VARS])) for split in SPLITS}
    S["train_dev_id_overlap"] = {l: len(ids.get(("train", l), set()) & ids.get(("dev", l), set())) for l in VARS}
    S["image_path_matches_id"] = float(np.mean([str(i) in str(p) for i, p in zip(D["id"], D["image"])]))

    # missing / empty
    miss = {}
    for (split, lang), g in D.groupby(["split", "lang"]):
        miss[f"{split}_{lang}"] = {c: int(is_blank(g[c]).sum()) for c in
                                  ["id", "image", "country", "category", "subcategory", "question", "answer"]}
    S["missing_or_empty"] = miss
    pd.DataFrame(miss).T.to_csv(out / "tables/missing_empty.csv")

    # metadata consistent across varieties for the same id
    meta = D.groupby(["split", "id"])[["country", "category", "subcategory"]].nunique()
    S["ids_with_inconsistent_metadata"] = int((meta > 1).any(axis=1).sum())

    # each subcategory belongs to exactly one category
    en = D[D.lang == "en"]
    sub2cat = en.groupby("subcategory")["category"].nunique()
    S["subcategories_with_multiple_categories"] = sub2cat[sub2cat > 1].index.tolist()
    S["n_countries"] = int(en["country"].nunique())
    S["n_categories"] = int(en["category"].nunique())
    S["n_subcategories"] = int(en["subcategory"].nunique())

    # duplicates within a file, and dev questions that already exist in train
    dup, flags = {}, []
    for (split, lang), g in D.groupby(["split", "lang"]):
        qn = g["question"].map(lambda x: T.normalize(x, lang).strip())
        an = g["answer"].map(lambda x: T.normalize(x, lang).strip())
        qa = qn + " ||| " + an
        dq, da, dqa = qn.duplicated(keep=False), an.duplicated(keep=False) & (an != ""), qa.duplicated(keep=False)
        dup[f"{split}_{lang}"] = {"dup_question_rows": int(dq.sum()), "dup_answer_rows": int(da.sum()),
                                 "dup_qa_rows": int(dqa.sum()), "unique_questions": int(qn.nunique()),
                                 "unique_answers": int(an.nunique())}
        for idx in g.index[dqa]:
            flags.append(("duplicate_qa_pair", split, lang, D.at[idx, "id"]))
    for lang in VARS:
        tr = set(D[(D.split == "train") & (D.lang == lang)]["question"].map(lambda x: T.normalize(x, lang).strip()))
        dv = D[(D.split == "dev") & (D.lang == lang)]
        inter = dv["question"].map(lambda x: T.normalize(x, lang).strip()).isin(tr)
        dup[f"dev_{lang}"]["dev_questions_seen_in_train"] = int(inter.sum())
    S["duplicates"] = dup
    pd.DataFrame(dup).T.to_csv(out / "tables/duplicates.csv")

    # metadata distributions and train vs dev shift
    md = {}
    for col in ["country", "category", "subcategory"]:
        tr = en[en.split == "train"][col].value_counts()
        dv = en[en.split == "dev"][col].value_counts()
        tab = pd.DataFrame({"train": tr, "dev": dv}).fillna(0).astype(int)
        tab["train_share"] = tab["train"] / tab["train"].sum()
        tab["dev_share"] = tab["dev"] / max(1, tab["dev"].sum())
        tab = tab.sort_values("train", ascending=False)
        tab.to_csv(out / f"tables/{col}_distribution.csv")
        md[col] = {"js_train_dev": js_divergence(tr.to_dict(), dv.to_dict()),
                   "max_over_min_train": float(tr.max() / tr.min()) if len(tr) else None,
                   "largest": tr.index[0] if len(tr) else None, "smallest": tr.index[-1] if len(tr) else None,
                   "largest_share": float(tr.iloc[0] / tr.sum()) if len(tr) else None,
                   "smallest_share": float(tr.iloc[-1] / tr.sum()) if len(tr) else None,
                   "levels_missing_in_dev": [k for k in tr.index if k not in dv.index]}
    S["metadata"] = md
    pd.DataFrame(flags, columns=["flag", "split", "lang", "id"]).to_csv(out / "flags/duplicates.csv", index=False)
    return S


# ============================================================== per item features
def build_features(D):
    """One row per (split, lang, id). Cue features that need English (question
    type, deixis, hedges, entities) are computed on the English version of the
    same id and shared by all varieties. The English text is a faithful pivot
    because every Arabic item is a translation of it."""
    en = D[D.lang == "en"].set_index(["split", "id"])
    piv = pd.DataFrame(index=en.index)
    piv["qtype"] = en["question"].map(T.question_type_en)
    piv["intent"] = en["question"].map(T.question_intent_en)
    piv["compound_q"] = en["question"].map(T.is_compound_question)
    piv["deixis_q"] = en["question"].map(lambda q: bool(T.DEIXIS.search(str(q))))
    piv["hedge_a"] = en["answer"].map(lambda a: bool(T.HEDGE.search(str(a))))
    piv["country_q"] = en["question"].map(T.mentions_country)
    piv["country_a"] = en["answer"].map(T.mentions_country)
    newents = [T.new_entities(q, a) for q, a in zip(en["question"], en["answer"])]
    piv["n_new_ent"] = [len(s) for s in newents]
    piv["new_ent"] = piv["n_new_ent"] > 0
    piv["a_tok_en"] = en["answer"].map(lambda a: len(T.tokenize(a, "en")))
    piv["q_tok_en"] = en["question"].map(lambda q: len(T.tokenize(q, "en")))
    piv["answer_en_norm"] = en["answer"].map(lambda a: T.normalize(a, "en").strip())
    first3 = en["answer"].map(lambda a: " ".join(T.tokenize(a, "en")[:3]))
    piv["a_open3"] = first3
    piv = piv.reset_index()

    rows = []
    for r in D.itertuples(index=False):
        lang, q, a = r.lang, r.question, r.answer
        qt, at = T.tokenize(q, lang), T.tokenize(a, lang)
        qc, ac = set(T.content_tokens(q, lang)), T.content_tokens(a, lang)
        echo = (sum(t in qc for t in ac) / len(ac)) if ac else np.nan
        qcover = (len(qc & set(ac)) / len(qc)) if qc else np.nan
        rows.append({
            "split": r.split, "lang": lang, "id": r.id, "country": r.country, "category": r.category,
            "subcategory": r.subcategory,
            "q_tok": len(qt), "a_tok": len(at), "q_chr": len(str(q or "")), "a_chr": len(str(a or "")),
            "a_sent": T.n_sentences(a), "a_over_q": len(at) / len(qt) if qt else np.nan,
            "q_has_qmark": ("?" in str(q)) or ("؟" in str(q)),
            "a_echo": echo, "q_cover": qcover,
            "copy_rougeL": T.rouge_l(q, a, lang), "copy_tokF1": T.token_f1(q, a, lang),
            "a_latin_share": T.latin_share(a), "q_latin_share": T.latin_share(q),
            "a_has_latin": T.script_profile(a)[1] > 0, "a_has_digit": any(ch.isdigit() for ch in str(a or "")),
            "ar_wh": T.has_arabic_wh(q, lang) if lang != "en" else np.nan,
            "a_space_punct": bool(T.SPACE_PUNCT.search(str(a or ""))),
            "q_space_punct": bool(T.SPACE_PUNCT.search(str(q or ""))),
            "a_norm": T.normalize(a, lang).strip(),
        })
    F = pd.DataFrame(rows).merge(piv, on=["split", "id"], how="left")
    F["len_ratio_vs_en"] = F["a_tok"] / F["a_tok_en"].replace(0, np.nan)
    F["same_answer_as_en"] = (F["lang"] != "en") & (F["a_norm"] == F["answer_en_norm"])
    F["a_short"] = F["a_tok"] <= 3
    F["a_yesno"] = F["answer_en_norm"].str.match(r"^(yes|no)\b")
    return F


def outlier_flags(F, out):
    S, flags = {}, []
    for (split, lang), g in F.groupby(["split", "lang"]):
        q1, q3 = g["a_tok"].quantile([.25, .75])
        hi = q3 + 3 * (q3 - q1)
        qq1, qq3 = g["q_tok"].quantile([.25, .75])
        qhi = qq3 + 3 * (qq3 - qq1)
        cond = {
            "answer_empty": g["a_tok"] == 0,
            "answer_le_2_tokens": (g["a_tok"] > 0) & (g["a_tok"] <= 2),
            "answer_extreme_long": g["a_tok"] > hi,
            "question_extreme_long": g["q_tok"] > qhi,
            "question_le_3_tokens": g["q_tok"] <= 3,
            "question_without_qmark": ~g["q_has_qmark"],
            "answer_equals_question": g["copy_rougeL"] >= 0.999,
            "untranslated_answer": g["same_answer_as_en"] & (g["a_tok"] > 2),
        }
        S[f"{split}_{lang}"] = {k: int(v.sum()) for k, v in cond.items()}
        S[f"{split}_{lang}"]["long_threshold_tokens"] = float(hi)
        for k, v in cond.items():
            for i in g.index[v]:
                flags.append((k, split, lang, F.at[i, "id"], F.at[i, "a_tok"], F.at[i, "q_tok"]))
    pd.DataFrame(flags, columns=["flag", "split", "lang", "id", "a_tok", "q_tok"]).to_csv(
        out / "flags/quality_flags.csv", index=False)
    pd.DataFrame(S).T.to_csv(out / "tables/quality_flags_counts.csv")
    return S


# ============================================================== retrieval answerability
def nn_retrieval(D, F, out):
    """How well could a model answer a dev question by copying the answer of the
    most similar TRAIN question, with no image at all? This measures how much
    the task leaks through text priors and templates."""
    S, recs = {}, []
    for lang in VARS:
        tr = D[(D.split == "train") & (D.lang == lang)].reset_index(drop=True)
        dv = D[(D.split == "dev") & (D.lang == lang)].reset_index(drop=True)
        if tr.empty or dv.empty:
            continue
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True,
                              preprocessor=lambda x, l=lang: T.normalize(x, l))
        Xtr = vec.fit_transform(tr["question"].fillna(""))
        Xdv = vec.transform(dv["question"].fillna(""))
        sims = (Xdv @ Xtr.T).toarray()
        nn = sims.argmax(1)
        best = sims[np.arange(len(dv)), nn]
        pred = tr["answer"].iloc[nn].values
        f1 = [T.token_f1(p, g, lang) for p, g in zip(pred, dv["answer"])]
        rl = [T.rouge_l(p, g, lang) for p, g in zip(pred, dv["answer"])]
        # near duplicate templates inside train (top 1 neighbour excluding self)
        top = []
        for s in range(0, Xtr.shape[0], 1000):
            blk = (Xtr[s:s + 1000] @ Xtr.T).toarray()
            blk[np.arange(blk.shape[0]), np.arange(s, s + blk.shape[0])] = 0
            top.append(blk.max(1))
        top = np.concatenate(top)
        f1a, best_a = np.array(f1), np.asarray(best)
        near = best_a >= .9
        S_bins = {"nn_tokF1_sim_ge_0.9": float(f1a[near].mean()) if near.any() else None,
                  "nn_tokF1_sim_lt_0.9": float(f1a[~near].mean()) if (~near).any() else None,
                  "nn_tokF1_exact_question_match": float(f1a[best_a >= .999].mean()) if (best_a >= .999).any() else None,
                  "n_exact_question_match": int((best_a >= .999).sum())}
        S[lang] = {**S_bins, "dev_nn_sim": describe(best), "dev_nn_sim_ge_0.9": float((best >= .9).mean()),
                   "train_nn_sim_ge_0.9": float((top >= .9).mean()),
                   "nn_answer_tokF1": float(np.mean(f1)), "nn_answer_rougeL": float(np.mean(rl))}
        recs.append(pd.DataFrame({"split": "dev", "lang": lang, "id": dv["id"], "nn_sim": best,
                                  "nn_tokF1": f1, "nn_rougeL": rl}))
    R = pd.concat(recs, ignore_index=True) if recs else pd.DataFrame()
    return S, R


# ============================================================== metadata reliability
TOPIC_KEYWORDS = {
    "eSports & Gaming": r"\b(game|games|gaming|gamer|esports?|e-sports?|video|console|playstation|xbox|controller|"
                        r"tournament|player|players|arcade|fifa|pubg|stream\w*)\b",
    "Traditional & Regional Cuisines": r"\b(dish|dishes|food|cuisine|meal|cook\w*|bread|rice|meat|ingredients?|"
                                       r"served|eat\w*|sweet|dessert|recipe)\b",
    "Beverages": r"\b(drink|drinks|beverage|coffee|tea|juice|cup|cups|qahwa|karak|dallah|pour\w*|milk|water)\b",
    "Air Travel": r"\b(airline|airlines|airport|aircraft|airplane|plane|planes|flight|flights|aviation|jet|terminal)\b",
    "Water Transport": r"\b(boat|boats|ship|ships|dhow|dhows|ferry|vessel|vessels|harbou?r|port|sail\w*|yacht|marina|sea|river)\b",
    "Places of Worship": r"\b(mosque|mosques|church|churches|temple|synagogue|shrine|minaret|prayer|worship|cathedral|monastery)\b",
    "Music": r"\b(music|musical|musician\w*|song|songs|sing\w*|instrument\w*|oud|drum\w*|concert|band|perform\w*)\b",
    "Traditional Sports": r"\b(sport|sports|race|racing|camel|falcon\w*|horse\w*|wrestl\w*|match|game|competition|athlet\w*|player\w*)\b",
}


def metadata_reliability(D):
    """Do the subcategory labels actually describe the question and answer?
    Labels come from the image SEARCH query, not from annotators, so an image
    retrieved for 'eSports' can be a banknote. Checked with keyword lists on the
    English text for a few subcategories with an unambiguous vocabulary."""
    import re
    en = D[(D.lang == "en") & (D.split == "train")]
    res = {}
    for sub, pat in TOPIC_KEYWORDS.items():
        rx = re.compile(pat, re.I)
        g = en[en.subcategory == sub]
        rest = en[en.subcategory != sub]
        hit = (g["question"] + " " + g["answer"]).map(lambda x: bool(rx.search(x)))
        base = (rest["question"] + " " + rest["answer"]).map(lambda x: bool(rx.search(x)))
        res[sub] = {"n": len(g), "keyword_rate_in_sub": float(hit.mean()) if len(g) else None,
                    "keyword_rate_elsewhere": float(base.mean())}
    return res


# ============================================================== vocabulary
def vocabulary(D, F):
    S = {}
    types = {}
    for lang in VARS:
        tr = D[(D.split == "train") & (D.lang == lang)]
        dv = D[(D.split == "dev") & (D.lang == lang)]
        out = {}
        for field in ["answer", "question"]:
            toks = [t for x in tr[field] for t in T.tokenize(x, lang)]
            c = Counter(toks)
            vocab = set(c)
            dtoks = [t for x in dv[field] for t in T.tokenize(x, lang)]
            dtypes = set(dtoks)
            out[field] = {"train_tokens": len(toks), "train_types": len(vocab),
                          "hapax_share_of_types": sum(v == 1 for v in c.values()) / max(1, len(vocab)),
                          "mtld_train": T.mtld(toks),
                          "dev_oov_token_rate": sum(t not in vocab for t in dtoks) / max(1, len(dtoks)),
                          "dev_oov_type_rate": len(dtypes - vocab) / max(1, len(dtypes))}
            if field == "answer":
                types[lang] = vocab
        S[lang] = out
    jac = pd.DataFrame(index=VARS, columns=VARS, dtype=float)
    for a in VARS:
        for b in VARS:
            if a in types and b in types:
                jac.loc[a, b] = len(types[a] & types[b]) / max(1, len(types[a] | types[b]))
    S["answer_vocab_jaccard"] = jac.round(4).to_dict()
    return S, jac


# ============================================================== plotting
def _save(fig, pdf, out, name):
    fig.savefig(out / f"figures/{name}.png", bbox_inches="tight")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _pct(ax, axis="x"):
    from matplotlib.ticker import PercentFormatter
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(PercentFormatter(1.0, decimals=None))


def plot_all(D, F, R, IM, S, out):
    pdf = PdfPages(out / "EDA_figures.pdf")
    en = F[F.lang == "en"]
    en_tr = en[en.split == "train"]

    # --- 1 country share train vs dev
    tab = pd.read_csv(out / "tables/country_distribution.csv", index_col=0).sort_values("train_share")
    fig, ax = plt.subplots(figsize=(8, 6.2))
    y = np.arange(len(tab))
    ax.barh(y - .2, tab["train_share"], .38, color=SCOL["train"], label=f"Train (n = {tab['train'].sum():,})")
    ax.barh(y + .2, tab["dev_share"], .38, color=SCOL["dev"], label=f"Dev (n = {tab['dev'].sum():,})")
    ax.set_yticks(y, tab.index)
    _pct(ax)
    ax.axvline(1 / len(tab), color=INK2, lw=1, ls="--")
    ax.text(1 / len(tab), len(tab) - .3, " uniform share", color=INK2, fontsize=8, va="bottom")
    ax.set_xlabel("Share of items in split")
    ax.set_title("Items per Country, Train vs Dev (same for all four varieties)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncol=2)
    _save(fig, pdf, out, "01_country_share")

    # --- 2 category share + subcategory counts coloured by category
    ctab = pd.read_csv(out / "tables/category_distribution.csv", index_col=0).sort_values("train_share")
    stab = en_tr.groupby(["category", "subcategory"]).size().reset_index(name="n").sort_values("n")
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    y = np.arange(len(ctab))
    ax.barh(y - .2, ctab["train_share"], .38, color=SCOL["train"], label="Train")
    ax.barh(y + .2, ctab["dev_share"], .38, color=SCOL["dev"], label="Dev")
    ax.set_yticks(y, [c.replace(" & ", " &\n", 1) if len(c) > 28 else c for c in ctab.index], fontsize=8.5)
    _pct(ax)
    ax.set_xlabel("Share of items in split")
    ax.set_title("Items per Category, Train vs Dev")
    ax.legend(loc="lower right")
    ax = axes[1]
    cats = list(ctab.index[::-1])
    cmap = plt.get_cmap("tab10")
    ccol = {c: cmap(i % 10) for i, c in enumerate(cats)}
    ax.barh(np.arange(len(stab)), stab["n"], color=[ccol[c] for c in stab["category"]])
    ax.set_yticks(np.arange(len(stab)), stab["subcategory"], fontsize=7.5)
    ax.set_xlabel("Training items (English track, identical across varieties)")
    ax.set_title("Training Items per Subcategory, Coloured by Category")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ccol[c], label=c) for c in cats], fontsize=7.5, loc="upper left",
              bbox_to_anchor=(1.01, 1), title="Category", title_fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, pdf, out, "02_category_subcategory")

    # --- 3 length distributions by variety
    tr = F[F.split == "train"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, col, lab in [(axes[0], "q_tok", "Question length (word tokens)"),
                         (axes[1], "a_tok", "Answer length (word tokens)")]:
        cap = int(np.ceil(tr[col].quantile(.99)))
        bins = np.arange(0, cap + 2) - .5
        for lang in VARS:
            v = tr[tr.lang == lang][col].clip(upper=cap)
            ax.hist(v, bins=bins, histtype="step", lw=2, color=VCOL[lang], density=True,
                    label=f"{VNAME[lang]} (median {tr[tr.lang == lang][col].median():.0f})")
        ax.set_xlabel(lab + f", values above {cap} pooled in last bin")
        ax.set_ylabel("Share of training items")
        ax.legend()
    axes[0].set_title("Question Length by Language Variety (Train)")
    axes[1].set_title("Answer Length by Language Variety (Train)")
    fig.tight_layout()
    _save(fig, pdf, out, "03_length_by_variety")

    # --- 4 answer shape: sentences, answer over question ratio
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    for i, lang in enumerate(VARS):
        v = tr[tr.lang == lang]["a_sent"].clip(upper=4).value_counts(normalize=True).reindex([1, 2, 3, 4]).fillna(0)
        ax.bar(np.arange(4) + (i - 1.5) * .2, v.values, .19, color=VCOL[lang], label=VNAME[lang])
    ax.set_xticks(range(4), ["1", "2", "3", "4 or more"])
    _pct(ax, "y")
    ax.set_xlabel("Sentences in the gold answer")
    ax.set_ylabel("Share of training items")
    ax.set_title("Gold Answers Are Mostly a Single Sentence")
    ax.legend()
    ax = axes[1]
    data = [tr[tr.lang == l]["a_over_q"].dropna().clip(upper=tr["a_over_q"].quantile(.99)) for l in VARS]
    bp = ax.boxplot(data, tick_labels=[VNAME[l] for l in VARS], showfliers=False, patch_artist=True, widths=.5,
                    medianprops={"color": INK, "lw": 1.5})
    for b, l in zip(bp["boxes"], VARS):
        b.set_facecolor(VCOL[l]); b.set_alpha(.55)
    ax.axhline(1, color=INK2, ls="--", lw=1)
    ax.set_ylabel("Answer tokens divided by question tokens")
    ax.set_title("Answer Length Relative to Question Length (Train)")
    fig.tight_layout()
    _save(fig, pdf, out, "04_answer_shape")

    # --- 5 question intent and compound structure
    order = en_tr["intent"].value_counts().index.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.1, 1.3, .6]})
    ax = axes[0]
    sh = en_tr["intent"].value_counts(normalize=True).reindex(order)
    ax.barh(range(len(sh))[::-1], sh.values, color=VCOL["en"])
    for i, v in zip(range(len(sh))[::-1], sh.values):
        ax.text(v, i, f" {v:.0%}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(sh))[::-1], order)
    _pct(ax, "x")
    ax.set_xlabel("Share of training questions")
    ax.set_title("Question Intent (first clause, English, Train)")
    ax = axes[1]
    data = [en_tr[en_tr.intent == t]["a_tok"] for t in order]
    bp = ax.boxplot(data, tick_labels=order, showfliers=False, patch_artist=True, widths=.55,
                    medianprops={"color": INK, "lw": 1.5})
    for b in bp["boxes"]:
        b.set_facecolor(VCOL["en"]); b.set_alpha(.5)
    ax.set_xticks(range(1, len(order) + 1), [o.replace(" or ", " or\n").replace("identify ", "identify\n")
                                             .replace("describe ", "describe\n") for o in order], fontsize=8)
    ax.set_ylabel("English answer length (word tokens)")
    ax.set_title("Answer Length by Question Intent")
    ax = axes[2]
    data = [en_tr[~en_tr.compound_q]["a_tok"], en_tr[en_tr.compound_q]["a_tok"]]
    bp = ax.boxplot(data, tick_labels=[f"Single\n({(~en_tr.compound_q).mean():.0%})",
                                       f"Two-part\n({en_tr.compound_q.mean():.0%})"],
                    showfliers=False, patch_artist=True, widths=.55, medianprops={"color": INK, "lw": 1.5})
    for b, c in zip(bp["boxes"], [VCOL["en"], VCOL["msa"]]):
        b.set_facecolor(c); b.set_alpha(.55)
    ax.set_ylabel("English answer length (word tokens)")
    ax.set_title("Single vs Two-Part Questions")
    fig.tight_layout()
    _save(fig, pdf, out, "05_question_intent")

    # --- 6 echo ratio
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, 1, 11)
    for lang in VARS:
        v = tr[tr.lang == lang]["a_echo"].dropna()
        ax.hist(v, bins=bins, histtype="step", lw=2, color=VCOL[lang], weights=np.ones(len(v)) / max(1, len(v)),
                label=f"{VNAME[lang]} (mean {v.mean():.0%})")
    _pct(ax, "x"); _pct(ax, "y")
    ax.set_xlabel("Share of answer content words that already appear in the question")
    ax.set_ylabel("Share of training items")
    ax.set_title("How Much of the Gold Answer Is Copied from the Question")
    ax.legend(loc="upper right")
    _save(fig, pdf, out, "06_answer_echo")

    # --- 7 text only answerability: copy question vs nearest neighbour answer, and nn similarity
    dv = F[F.split == "dev"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    w = .2
    metrics = []
    for l in VARS:
        d = dv[dv.lang == l]
        r = R[R.lang == l] if not R.empty else pd.DataFrame()
        metrics.append([d["copy_rougeL"].mean(), r["nn_rougeL"].mean() if len(r) else np.nan,
                        d["copy_tokF1"].mean(), r["nn_tokF1"].mean() if len(r) else np.nan])
    metrics = np.array(metrics)
    labels = ["Copy question\nROUGE-L", "Nearest train answer\nROUGE-L", "Copy question\ntoken F1",
              "Nearest train answer\ntoken F1"]
    for i, l in enumerate(VARS):
        ax.bar(np.arange(4) + (i - 1.5) * w, metrics[i], w * .95, color=VCOL[l], label=VNAME[l])
    ax.set_xticks(range(4), labels, fontsize=8.5)
    ax.set_ylabel("Mean score against gold dev answer (0 to 1)")
    ax.set_title("Lexical Score of Image-Free Trivial Answers (Dev)")
    ax.legend(ncol=2)
    ax = axes[1]
    if not R.empty:
        for l in VARS:
            v = R[R.lang == l]["nn_sim"]
            ax.hist(v, bins=np.linspace(0, 1, 21), histtype="step", lw=2, color=VCOL[l],
                    weights=np.ones(len(v)) / max(1, len(v)), label=VNAME[l])
    _pct(ax, "y")
    ax.set_xlabel("Cosine similarity to the closest training question (character n-gram TF-IDF)")
    ax.set_ylabel("Share of dev questions")
    ax.set_title("How Close Each Dev Question Is to the Training Set")
    ax.legend()
    fig.tight_layout()
    _save(fig, pdf, out, "07_text_only_answerability")

    # --- 8 cues by category heatmap
    cue = en_tr.groupby("category").agg(
        n=("id", "size"), deixis=("deixis_q", "mean"), hedge=("hedge_a", "mean"), newent=("new_ent", "mean"),
        country=("country_q", "mean"), country_a=("country_a", "mean"), alen=("a_tok", "median"))
    cue = cue.sort_values("newent", ascending=False)
    cols = ["deixis", "hedge", "newent", "country", "country_a"]
    names = ["Question points\nat the image", "Answer hedges\n(likely, appears ...)",
             "Answer adds a new\nproper name", "Question names\nthe country", "Answer names\nthe country"]
    M = cue[cols].values.astype(float)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    im = ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "seqblue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]), aspect="auto", vmin=0,
                   vmax=max(.01, np.nanmax(M)))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > .55 * np.nanmax(M) else INK)
    ax.set_xticks(range(len(cols)), names, fontsize=8.5)
    ax.set_yticks(range(len(cue)), [f"{c} (n = {n:,})" for c, n in zip(cue.index, cue["n"])], fontsize=8.5)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=.03)
    cb.set_label("Share of items in the category")
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("Grounding, Hedging and Knowledge Cues by Category (English, Train)")
    _save(fig, pdf, out, "08_cues_by_category")

    # --- 9 vocabulary coverage and cross-variety overlap
    V = S["vocab"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    ax = axes[0]
    for i, l in enumerate(VARS):
        ax.bar(i, V[l]["answer"]["train_types"], color=VCOL[l])
        ax.text(i, V[l]["answer"]["train_types"], f"{V[l]['answer']['train_types']:,}", ha="center", va="bottom",
                fontsize=8, color=INK2)
    ax.set_xticks(range(4), [VNAME[l] for l in VARS])
    ax.set_ylabel("Distinct word types in training answers")
    ax.set_title("Answer Vocabulary Size (Train)")
    ax = axes[1]
    for i, l in enumerate(VARS):
        a = V[l]["answer"]["dev_oov_token_rate"]
        q = V[l]["question"]["dev_oov_token_rate"]
        ax.bar(i - .18, q, .34, color=VCOL[l], alpha=.45, label="Questions" if i == 0 else None)
        ax.bar(i + .18, a, .34, color=VCOL[l], label="Answers" if i == 0 else None)
    ax.set_xticks(range(4), [VNAME[l] for l in VARS])
    _pct(ax, "y")
    ax.set_ylabel("Dev tokens never seen in train")
    ax.set_title("Out-of-Vocabulary Rate on Dev")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=INK2, alpha=.45, label="Questions (light)"),
                       Patch(color=INK2, label="Answers (solid)")])
    ax = axes[2]
    J = S["_jac"].values.astype(float)
    im = ax.imshow(J, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "seqblue", ["#f4f8fd", "#86b6ef", "#1c5cab"]), vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{J[i, j]:.2f}", ha="center", va="center", color="white" if J[i, j] > .6 else INK)
    ax.set_xticks(range(4), [VNAME[l] for l in VARS]); ax.set_yticks(range(4), [VNAME[l] for l in VARS])
    ax.grid(False)
    ax.set_title("Answer Vocabulary Overlap (Jaccard, Train)")
    fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout()
    _save(fig, pdf, out, "09_vocabulary")

    # --- 10 script and translation consistency
    ar = tr[tr.lang != "en"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    k = ["a_has_latin", "a_space_punct", "same_answer_as_en"]
    kl = ["Answer contains\nLatin letters", "Space before\npunctuation", "Answer identical\nto English"]
    for i, l in enumerate(["msa", "arz", "ajp"]):
        g = ar[ar.lang == l]
        ax.bar(np.arange(3) + (i - 1) * .26, [g[c].mean() for c in k], .25, color=VCOL[l], label=VNAME[l])
    ax.set_xticks(range(3), kl)
    _pct(ax, "y")
    ax.set_ylabel("Share of training answers")
    ax.set_title("Script Mixing and Translation Artifacts (Train)")
    ax.legend()
    ax = axes[1]
    for l in ["msa", "arz", "ajp"]:
        v = np.log2(ar[ar.lang == l]["len_ratio_vs_en"].replace([np.inf, 0], np.nan).dropna())
        ax.hist(v.clip(-2, 1), bins=np.linspace(-2, 1, 25), histtype="step", lw=2, color=VCOL[l],
                weights=np.ones(len(v)) / max(1, len(v)), label=f"{VNAME[l]} (median ratio {2 ** v.median():.2f})")
    ax.set_xticks([-2, -1.5, -1, -.5, 0, .5, 1], ["1/4", "0.35", "1/2", "0.71", "1", "1.41", "2"])
    _pct(ax, "y")
    ax.set_xlabel("Arabic answer tokens divided by English answer tokens, same item (log scale)")
    ax.set_ylabel("Share of training items")
    ax.set_title("Answer Length Consistency Across Translations")
    ax.legend()
    fig.tight_layout()
    _save(fig, pdf, out, "10_script_translation")

    # --- 11 images
    if IM is not None and len(IM):
        ok = IM[IM["format"] != "ERROR"].copy()
        ok["mp"] = ok["width"] * ok["height"] / 1e6
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        ax = axes[0]
        for s in SPLITS:
            g = ok[ok.split == s]
            ax.scatter(g["width"], g["height"], s=5, alpha=.35, color=SCOL[s], label=f"{s.title()} (n = {len(g):,})",
                       edgecolors="none")
        lim = max(ok["width"].max(), ok["height"].max()) * 1.03
        ax.plot([0, lim], [0, lim], color=INK2, lw=1, ls="--")
        ax.text(lim * .97, lim * .9, "square", color=INK2, fontsize=8, ha="right")
        ax.set_xlabel("Image width (pixels)")
        ax.set_ylabel("Image height (pixels)")
        ax.set_title("Image Resolution")
        ax.legend(markerscale=3)
        ax = axes[1]
        tiles = np.ceil(ok["width"] / 512) * np.ceil(ok["height"] / 512)
        vc = tiles.clip(upper=12).value_counts(normalize=True).reindex(range(1, 13)).fillna(0)
        ax.bar(vc.index, vc.values, color=VCOL["en"])
        ax.set_xticks(vc.index, [f"{int(x)}" if x < 12 else "12+" for x in vc.index])
        _pct(ax, "y")
        ax.set_xlabel("Number of 512 by 512 tiles needed at native resolution")
        ax.set_ylabel("Share of images")
        ax.set_title("Visual Token Budget Proxy (Tiles per Image)")
        fig.tight_layout()
        _save(fig, pdf, out, "11_images")

    # --- 12 metadata reliability
    MR = S["metadata_reliability"]
    subs = sorted(MR, key=lambda k: MR[k]["keyword_rate_in_sub"] or 0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(subs))
    ax.barh(y + .2, [MR[k]["keyword_rate_in_sub"] for k in subs], .38, color=VCOL["en"],
            label="Items labelled with this subcategory")
    ax.barh(y - .2, [MR[k]["keyword_rate_elsewhere"] for k in subs], .38, color="#b9b8b2",
            label="All other items (background rate)")
    ax.set_yticks(y, [f"{k} (n = {MR[k]['n']})" for k in subs])
    _pct(ax, "x")
    ax.set_xlabel("Share of items whose question or answer uses the topic's own vocabulary")
    ax.set_title("Do Subcategory Labels Match What the Item Is About (English, Train)")
    ax.legend(loc="lower right")
    _save(fig, pdf, out, "12_metadata_reliability")

    pdf.close()


# ============================================================== optional BERTScore
def bertscore_floor(D, F, R, S):
    try:
        from bert_score import score
    except ImportError:
        print("bert-score not installed, skipping")
        return
    res = {}
    for lang in VARS:
        d = D[(D.split == "dev") & (D.lang == lang)]
        bl = "en" if lang == "en" else "ar"
        _, _, f_copy = score(d["question"].tolist(), d["answer"].tolist(), lang=bl, verbose=False)
        res[lang] = {"copy_question_bertscore_f1": float(f_copy.mean())}
    S["bertscore_floor"] = res


# ============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--bertscore", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    for sub in ["", "figures", "tables", "features", "flags"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    D = load(args.data)
    IM = load_images(args.data)
    S = {"input": {"rows": len(D)}}
    S["checks"] = basic_checks(D, out)

    F = build_features(D)
    S["flags"] = outlier_flags(F, out)

    # length statistics (2.1)
    S["length"] = {f"{s}_{l}": {c: describe(g[c]) for c in ["q_tok", "a_tok", "q_chr", "a_chr", "a_sent", "a_over_q"]}
                   for (s, l), g in F.groupby(["split", "lang"])}
    S["answer_shape"] = {l: {"share_single_sentence": float((g["a_sent"] == 1).mean()),
                             "share_short_le3": float(g["a_short"].mean()),
                             "share_yesno_start": float(g["a_yesno"].mean())}
                         for l, g in F[F.split == "train"].groupby("lang")}
    en_tr = F[(F.lang == "en") & (F.split == "train")]
    op = en_tr["a_open3"].value_counts()
    S["answer_openings_en"] = {"top15": (op.head(15) / len(en_tr)).round(4).to_dict(),
                               "share_covered_by_top20": float(op.head(20).sum() / len(en_tr)),
                               "share_starting_with_the": float(en_tr["a_open3"].str.startswith("the ").mean())}
    qo = D[(D.lang == "en") & (D.split == "train")]["question"].map(lambda q: " ".join(T.tokenize(q, "en")[:4]))
    S["question_openings_en"] = {"top10": (qo.value_counts().head(10) / len(qo)).round(4).to_dict(),
                                 "n_distinct_first4": int(qo.nunique())}

    # question type
    qt = en_tr.groupby("qtype").agg(share=("id", "size"), a_tok_median=("a_tok", "median"),
                                    a_tok_mean=("a_tok", "mean"), new_ent=("new_ent", "mean"),
                                    hedge=("hedge_a", "mean"), copy_rougeL=("copy_rougeL", "mean"))
    qt["share"] = qt["share"] / len(en_tr)
    qt.sort_values("share", ascending=False).to_csv(out / "tables/question_types.csv")
    S["question_type"] = qt.round(4).to_dict(orient="index")
    it = en_tr.groupby("intent").agg(share=("id", "size"), a_tok_median=("a_tok", "median"),
                                     a_tok_mean=("a_tok", "mean"), new_ent=("new_ent", "mean"),
                                     hedge=("hedge_a", "mean"), compound=("compound_q", "mean"),
                                     copy_rougeL=("copy_rougeL", "mean"), a_echo=("a_echo", "mean"))
    it["share"] = it["share"] / len(en_tr)
    it.sort_values("share", ascending=False).to_csv(out / "tables/question_intents.csv")
    S["question_intent"] = it.round(4).to_dict(orient="index")
    S["compound"] = {"share": float(en_tr["compound_q"].mean()),
                     "a_tok_median_compound": float(en_tr[en_tr.compound_q]["a_tok"].median()),
                     "a_tok_median_simple": float(en_tr[~en_tr.compound_q]["a_tok"].median()),
                     "a_sent_mean_compound": float(en_tr[en_tr.compound_q]["a_sent"].mean()),
                     "a_sent_mean_simple": float(en_tr[~en_tr.compound_q]["a_sent"].mean())}
    S["metadata_reliability"] = metadata_reliability(D)
    S["countries_missing_vs_paper"] = sorted(set(T.COUNTRIES) - set(D["country"].unique()))
    S["arabic_wh_detectable"] = {l: float(F[(F.lang == l) & (F.split == "train")]["ar_wh"].mean())
                                 for l in ["msa", "arz", "ajp"]}

    # overlap / echo
    S["echo"] = {f"{s}_{l}": {"a_echo_mean": float(g["a_echo"].mean()), "q_cover_mean": float(g["q_cover"].mean()),
                              "share_echo_ge_50": float((g["a_echo"] >= .5).mean()),
                              "copy_rougeL": float(g["copy_rougeL"].mean()),
                              "copy_tokF1": float(g["copy_tokF1"].mean())}
                 for (s, l), g in F.groupby(["split", "lang"])}

    # cues
    S["cues_en_train"] = {k: float(en_tr[k].mean()) for k in
                          ["deixis_q", "hedge_a", "country_q", "country_a", "new_ent"]}
    S["cues_en_train"]["n_new_ent_mean"] = float(en_tr["n_new_ent"].mean())
    S["cues_en_train"]["a_tok_median_new_ent"] = float(en_tr[en_tr.new_ent]["a_tok"].median())
    S["cues_en_train"]["a_tok_median_no_new_ent"] = float(en_tr[~en_tr.new_ent]["a_tok"].median())
    S["cues_en_train"]["a_tok_median_hedge"] = float(en_tr[en_tr.hedge_a]["a_tok"].median())
    S["cues_en_train"]["a_tok_median_no_hedge"] = float(en_tr[~en_tr.hedge_a]["a_tok"].median())
    cat = en_tr.groupby("category").agg(n=("id", "size"), n_sub=("subcategory", "nunique"), a_tok_median=("a_tok", "median"),
                                        deixis_q=("deixis_q", "mean"), hedge_a=("hedge_a", "mean"),
                                        new_ent=("new_ent", "mean"), country_q=("country_q", "mean"),
                                        copy_rougeL=("copy_rougeL", "mean"), a_echo=("a_echo", "mean"))
    cat.to_csv(out / "tables/category_cues.csv")
    S["category_cues"] = cat.round(4).to_dict(orient="index")

    # vocabulary
    S["vocab"], jac = vocabulary(D, F)
    S["_jac"] = jac

    # script / translation
    S["script"] = {l: {"a_has_latin": float(g["a_has_latin"].mean()), "a_latin_share_mean": float(g["a_latin_share"].mean()),
                       "a_has_digit": float(g["a_has_digit"].mean()), "same_answer_as_en": float(g["same_answer_as_en"].mean()),
                       "len_ratio_vs_en_median": float(g["len_ratio_vs_en"].median()),
                       "len_ratio_lt_0.5": float((g["len_ratio_vs_en"] < .5).mean()),
                       "len_ratio_gt_2": float((g["len_ratio_vs_en"] > 2).mean()),
                       "a_space_punct": float(g["a_space_punct"].mean()), "q_space_punct": float(g["q_space_punct"].mean()),
                       "q_without_qmark": float((~g["q_has_qmark"]).mean())}
                   for l, g in F[F.split == "train"].groupby("lang")}

    # retrieval answerability
    S["retrieval"], R = nn_retrieval(D, F, out)

    # images
    if IM is not None:
        ok = IM[IM["format"] != "ERROR"].copy()
        ok["mp"] = ok["width"] * ok["height"] / 1e6
        ok["aspect"] = ok["width"] / ok["height"]
        ok["tiles"] = np.ceil(ok["width"] / 512) * np.ceil(ok["height"] / 512)
        all_ids = set(D["id"].astype(str))
        S["images"] = {"n_rows": len(IM), "unreadable": int((IM["format"] == "ERROR").sum()),
                       "ids_without_image": len(all_ids - set(IM["id"])),
                       "images_without_item": len(set(IM["id"]) - all_ids),
                       "width": describe(ok["width"]), "height": describe(ok["height"]),
                       "megapixels": describe(ok["mp"]), "aspect": describe(ok["aspect"]),
                       "kbytes": describe(ok["bytes"] / 1024), "tiles": describe(ok["tiles"]),
                       "share_portrait": float((ok["aspect"] < .95).mean()),
                       "share_landscape": float((ok["aspect"] > 1.05).mean()),
                       "share_short_side_lt_400": float((ok[["width", "height"]].min(axis=1) < 400).mean()),
                       "formats": ok["format"].value_counts().to_dict(), "modes": ok["mode"].value_counts().to_dict()}
    else:
        S["images"] = None

    if args.bertscore:
        bertscore_floor(D, F, R, S)

    # per item feature tables for Baseline A
    keep = ["id", "country", "category", "subcategory", "qtype", "intent", "compound_q", "a_space_punct", "q_tok", "a_tok", "q_chr", "a_chr", "a_sent",
            "a_over_q", "a_echo", "q_cover", "copy_rougeL", "copy_tokF1", "deixis_q", "hedge_a", "country_q",
            "country_a", "n_new_ent", "new_ent", "a_latin_share", "q_latin_share", "a_has_latin", "a_has_digit",
            "ar_wh", "len_ratio_vs_en", "same_answer_as_en"]
    Fx = F.merge(R[["split", "lang", "id", "nn_sim", "nn_tokF1", "nn_rougeL"]], on=["split", "lang", "id"], how="left") \
        if not R.empty else F
    for (s, l), g in Fx.groupby(["split", "lang"]):
        g[[c for c in keep + ["nn_sim", "nn_tokF1", "nn_rougeL"] if c in g]].to_csv(
            out / f"features/{s}_{l}.csv", index=False)

    plot_all(D, F, R, IM, S, out)
    S.pop("_jac")
    with open(out / "stats.json", "w") as fh:
        json.dump(to_jsonable(S), fh, indent=1, ensure_ascii=False)
    print("done ->", out)


if __name__ == "__main__":
    main()
