"""
retrieve.py  (Role 2, task 2)
A1 retrieval (Baseline A / floor_nn_answer settings) written as CONTRACT prediction files.

    char_wb TF-IDF, ngram (2, 4), min_df=2, sublinear_tf, textutils.normalize as preprocessor,
    cosine similarity (TF-IDF rows are L2-normalised), answer of the most similar indexed question.

Index (CONTRACT section 2):
    heldout  the training pool = train minus the 500 held-out ids minus the dropped ids. A held-out
             query therefore never sees its own id (rule 2.2) nor any other held-out item.
    dev      the full cleaned train set: train minus dropped ids (10,000; 9,976 for msa) (rule 2.5).
The vectoriser is fitted on the index questions only. Inputs: question text only (rule 2.4).

Writes predictions/{split}/retrieval_{track}.jsonl with source=retrieval, plus the extra fields
retrieval_id, retrieval_sim (top-1 cosine) and retrieval_sim2 (top-2 cosine), used by the gate.

    python assignment2/scripts/retrieve.py                       # all tracks, heldout + dev
    python assignment2/scripts/retrieve.py --tracks arz --splits dev
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import a2_common as C          # noqa: E402
import textutils as T          # noqa: E402

SYSTEM = "retrieval"


def index_frame(cfg, split, track):
    full = C._read_parquet(cfg, "train", track, with_answer=True)
    drop = C.dropped_ids(cfg, track)
    if split == "heldout":
        pool = set(C.train_pool_ids(cfg, track))           # excludes held-out and dropped ids
        idx = full[full["id"].isin(pool)]
    else:
        idx = full[~full["id"].isin(drop)]
    return idx.reset_index(drop=True)


def retrieve(index, queries, track, exclude_self=True):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True,
                          preprocessor=lambda x: T.normalize(x, track))
    Xi = vec.fit_transform(index["question"])
    Xq = vec.transform(queries["question"])
    sims = (Xq @ Xi.T).toarray()
    if exclude_self:                                        # belt and braces for rule 2.2
        pos = {i: k for k, i in enumerate(index["id"])}
        for r, qid in enumerate(queries["id"]):
            if qid in pos:
                sims[r, pos[qid]] = -1.0
    top2 = np.argsort(-sims, axis=1, kind="stable")[:, :2]   # stable = ties go to the first index, as A1 argmax
    s1 = sims[np.arange(len(sims)), top2[:, 0]]
    s2 = sims[np.arange(len(sims)), top2[:, 1]]
    return top2[:, 0], s1, s2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", nargs="+", default=list(C.TRACKS))
    ap.add_argument("--splits", nargs="+", default=["heldout", "dev"])
    a = ap.parse_args(argv)
    cfg = C.load_config()
    seed = int(cfg["seed"])
    out_dir = C.ROOT / "assignment2" / "predictions"
    for split in a.splits:
        for track in a.tracks:
            index = index_frame(cfg, split, track)
            q = C.load_split(cfg, split, track)
            assert not (split == "heldout" and set(q["id"]) & set(index["id"])), "held-out id in the index"
            nn, s1, s2 = retrieve(index, q, track)
            path = out_dir / split / f"{SYSTEM}_{track}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as f:
                for k, qid in enumerate(q["id"]):
                    row = {"id": qid, "track": track, "pred": str(index["answer"].iloc[nn[k]]),
                           "source": "retrieval", "system": SYSTEM, "seed": seed, "fp32_fallback": False,
                           "split": split, "retrieval_id": str(index["id"].iloc[nn[k]]),
                           "retrieval_sim": round(float(s1[k]), 6), "retrieval_sim2": round(float(s2[k]), 6)}
                    C.validate_row(row)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{split} {track}] index {len(index):,}  queries {len(q):,}  "
                  f"mean top-1 sim {s1.mean():.3f}  -> {path.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
