"""
gate.py  (Role 2, task 3)
Per-item gate that chooses between the LoRA answer and the retrieved answer.

Training data: HELD-OUT ONLY (CONTRACT rules 2.1, 2.3). One logistic regression per track.
    target   y = 1 if per-item official BERTScore F1 of retrieval > that of LoRA, else 0
    features (all computed from the question and the two candidate answers; no gold, no metadata):
             retrieval_sim     top-1 TF-IDF cosine of the question to the index (the main feature)
             sim_margin        top-1 minus top-2 cosine
             agree             char TF-IDF cosine between the LoRA answer and the retrieved answer
             len_q, len_lora, len_ret   whitespace token counts (log1p)
    model    StandardScaler + LogisticRegression(C=1.0), fixed settings, nothing tuned on dev.
    decision choose retrieval if P(retrieval better) > 0.5, otherwise LoRA.

Outputs
    predictions/heldout/gate_{track}.jsonl   5-fold cross-validated choices on held-out (out-of-fold,
                                             so the held-out gate score is not in-sample)
    predictions/dev/gate_{track}.jsonl       model fitted on all 500 held-out items, applied ONCE to dev
    results/gate/coefs_{track}.csv           coefficients of the final (all held-out) model
    results/gate/summary.csv                 per track: CV accuracy, share routed to retrieval,
                                             per-item mean F1 of LoRA / retrieval / gate / oracle

Needs: predictions/{heldout,dev}/{lora_r16_n8000,retrieval}_{track}.jsonl and
       results/per_item/heldout/{lora_r16_n8000,retrieval}_{track}.csv  (score_official.py --per-item)
       results/per_item/dev/... only for the dev columns of summary.csv (optional).

    python assignment2/scripts/gate.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2_common as C          # noqa: E402

A2 = C.ROOT / "assignment2"
FEATURES = ["retrieval_sim", "sim_margin", "agree", "len_q", "len_lora", "len_ret"]
SYSTEM = "gate"


def read_preds(split, system, track):
    p = A2 / "predictions" / split / f"{system}_{track}.jsonl"
    return pd.read_json(p, lines=True, dtype={"id": str}).set_index("id")


def per_item(split, system, track):
    p = A2 / "results" / "per_item" / split / f"{system}_{track}.csv"
    if not p.exists():
        return None
    return pd.read_csv(p, dtype={"id": str}).set_index("id")["bertscore_f1"]


def features(cfg, split, track, lora_sys):
    q = C.load_split(cfg, split, track).set_index("id")["question"]
    lo, re = read_preds(split, lora_sys, track), read_preds(split, "retrieval", track)
    ids = list(q.index)
    lo, re = lo.loc[ids], re.loc[ids]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    vec.fit(pd.concat([lo["pred"], re["pred"]]).fillna(""))
    A, B = vec.transform(lo["pred"].fillna("")), vec.transform(re["pred"].fillna(""))
    agree = np.asarray(A.multiply(B).sum(1)).ravel()
    ntok = lambda s: np.log1p(s.fillna("").str.split().str.len().to_numpy(float))  # noqa: E731
    X = pd.DataFrame({"retrieval_sim": re["retrieval_sim"].to_numpy(),
                      "sim_margin": (re["retrieval_sim"] - re["retrieval_sim2"]).to_numpy(),
                      "agree": agree, "len_q": ntok(q.loc[ids]), "len_lora": ntok(lo["pred"]),
                      "len_ret": ntok(re["pred"])}, index=ids)
    return X, lo, re


def write_gate(split, track, choose_ret, p_ret, lo, re, seed):
    path = A2 / "predictions" / split / f"{SYSTEM}_{track}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for k, qid in enumerate(lo.index):
            src = re if choose_ret[k] else lo
            row = {"id": qid, "track": track, "pred": str(src.at[qid, "pred"]),
                   "source": "retrieval" if choose_ret[k] else str(lo.at[qid, "source"]),
                   "system": SYSTEM, "seed": seed,
                   "fp32_fallback": bool(lo.at[qid, "fp32_fallback"]) if not choose_ret[k] else False,
                   "split": split, "gate_p": round(float(p_ret[k]), 6)}
            C.validate_row(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def model(seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=seed))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", nargs="+", default=list(C.TRACKS))
    ap.add_argument("--lora", default="lora_r16_n8000")
    a = ap.parse_args(argv)
    cfg = C.load_config()
    seed = int(cfg["seed"])
    (A2 / "results" / "gate").mkdir(parents=True, exist_ok=True)
    summary = []
    for track in a.tracks:
        # ---------------- held-out: train (and out-of-fold predictions) ----------------
        X, lo, re = features(cfg, "heldout", track, a.lora)
        f_lo, f_re = per_item("heldout", a.lora, track), per_item("heldout", "retrieval", track)
        if f_lo is None or f_re is None:
            raise SystemExit(f"[{track}] missing held-out per-item CSVs: score lora and retrieval with --per-item first")
        f_lo, f_re = f_lo.loc[X.index], f_re.loc[X.index]
        y = (f_re > f_lo).astype(int).to_numpy()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        p_cv = cross_val_predict(model(seed), X.to_numpy(), y, cv=cv, method="predict_proba")[:, 1]
        ch_cv = p_cv > 0.5
        write_gate("heldout", track, ch_cv, p_cv, lo, re, seed)
        g_ho = np.where(ch_cv, f_re, f_lo)

        final = model(seed).fit(X.to_numpy(), y)
        lr = final[-1]
        pd.DataFrame({"feature": FEATURES + ["intercept"],
                      "coef_standardised": list(lr.coef_[0]) + [lr.intercept_[0]]}).to_csv(
            A2 / "results" / "gate" / f"coefs_{track}.csv", index=False)

        row = {"track": track, "heldout_n": len(y), "heldout_share_retrieval_better": y.mean(),
               "heldout_cv_accuracy": (ch_cv == y).mean(), "heldout_share_routed_retrieval": ch_cv.mean(),
               "heldout_f1_lora": f_lo.mean(), "heldout_f1_retrieval": f_re.mean(),
               "heldout_f1_gate_cv": g_ho.mean(), "heldout_f1_oracle": np.maximum(f_lo, f_re).mean()}

        # ---------------- dev: apply once ----------------
        Xd, lod, red = features(cfg, "dev", track, a.lora)
        p_d = final.predict_proba(Xd.to_numpy())[:, 1]
        ch_d = p_d > 0.5
        path = write_gate("dev", track, ch_d, p_d, lod, red, seed)
        row["dev_share_routed_retrieval"] = ch_d.mean()
        dl, dr = per_item("dev", a.lora, track), per_item("dev", "retrieval", track)
        if dl is not None and dr is not None:
            dl, dr = dl.loc[Xd.index], dr.loc[Xd.index]
            row.update({"dev_f1_lora": dl.mean(), "dev_f1_retrieval": dr.mean(),
                        "dev_f1_gate_from_per_item": np.where(ch_d, dr, dl).mean(),
                        "dev_f1_oracle": np.maximum(dl, dr).mean()})
        summary.append(row)
        print(f"[{track}] held-out: retrieval better on {y.mean():.1%}, CV acc {row['heldout_cv_accuracy']:.3f}, "
              f"F1 lora {f_lo.mean():.4f} / retrieval {f_re.mean():.4f} / gate(cv) {g_ho.mean():.4f} | "
              f"dev routed to retrieval {ch_d.mean():.1%} -> {path.relative_to(C.ROOT)}")
    pd.DataFrame(summary).to_csv(A2 / "results" / "gate" / "summary.csv", index=False)
    print("wrote", (A2 / "results" / "gate" / "summary.csv").relative_to(C.ROOT))


if __name__ == "__main__":
    main()
