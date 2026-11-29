"""
build_exemplars.py  (A3, retrieval-augmented LoRA)
For every item a model will ever see, the top-k most similar TRAINING questions and their answers,
retrieved with the A1/A2 retriever (character n-gram TF-IDF over the question, char_wb 2-4,
min_df 2, sublinear tf, A1 normalisation). Written to <out>/exemplars_{track}.json as
{id: [[question, answer], ...]} plus a small stats file.

Leakage rules (CONTRACT.md section 2):
    train pool items   index = train pool, the item itself excluded    (rule 2.1: no held-out item)
    held-out items     index = train pool (held-out ids never in it)   (rules 2.1, 2.2)
    dev / devtest      index = full cleaned train set (10,000; msa 9,976) (rule 2.5)
Only question and answer text of training items is used; no metadata (rule 2.4).

    python assignment2/scripts/build_exemplars.py --out runs_meta/exemplars --k 4
"""
import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2_common as C  # noqa: E402

# A1 textutils.normalize, copied verbatim in behaviour
_AR_DIAC = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_ALEF = re.compile(r"[آأإٱ]")


def normalize(text, lang):
    text = unicodedata.normalize("NFKC", str(text or ""))
    if lang != "en":
        text = _AR_DIAC.sub("", text).replace("ـ", "")
        text = _ALEF.sub("ا", text).replace("ى", "ي")
    return text.lower()


def topk(vec, X, index_ids, queries, query_ids, k, chunk=512):
    """For each query: indices into the index of the k most similar questions, never the query's
    own id. Ties go to the lower index position (stable sort), as in A1 floor_nn_answer."""
    pos = {i: n for n, i in enumerate(index_ids)}
    Q = vec.transform(queries)
    out, top1 = [], []
    for s in range(0, Q.shape[0], chunk):
        S = (Q[s:s + chunk] @ X.T).toarray()
        for r in range(S.shape[0]):
            qid = query_ids[s + r]
            if qid in pos:
                S[r, pos[qid]] = -1.0                         # never retrieve yourself
            order = np.argsort(-S[r], kind="stable")[:k]
            out.append([int(j) for j in order])
            top1.append(float(S[r, order[0]]))
    return out, top1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--tracks", nargs="+", default=list(C.TRACKS))
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    from sklearn.feature_extraction.text import TfidfVectorizer

    cfg = C.load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for track in args.tracks:
        t0 = time.time()
        train = C._read_parquet(cfg, "train", track, with_answer=True).set_index("id")
        pool_ids = C.train_pool_ids(cfg, track)
        held = C.heldout_ids(cfg, track)
        drop = C.dropped_ids(cfg, track)
        full_ids = [i for i in train.index if i not in drop]            # rule 2.5 index
        assert not set(held) & set(pool_ids), "held-out id in the train pool"

        def fit(ids):
            v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True,
                                preprocessor=lambda s: normalize(s, track))
            return v, v.fit_transform(train.loc[ids, "question"].tolist())

        ex, st = {}, {}
        vec_p, X_p = fit(pool_ids)
        jobs = [("train", pool_ids, train.loc[pool_ids, "question"].tolist(), vec_p, X_p, pool_ids),
                ("heldout", held, train.loc[held, "question"].tolist(), vec_p, X_p, pool_ids)]
        vec_f, X_f = fit(full_ids)
        for split in ("dev", "devtest"):
            try:
                df = C._read_parquet(cfg, split, track, with_answer=False)
            except Exception as e:                                       # devtest may be absent
                print(f"[{track}] {split}: skipped ({type(e).__name__})")
                continue
            jobs.append((split, list(df["id"]), df["question"].tolist(), vec_f, X_f, full_ids))
        for split, qids, qs, vec, X, index_ids in jobs:
            idx, top1 = topk(vec, X, index_ids, qs, qids, args.k)
            for qid, js in zip(qids, idx):
                if qid in ex:
                    raise AssertionError(f"id {qid[:12]} appears in two splits")
                picked = [index_ids[j] for j in js]
                assert qid not in picked, "an item retrieved itself"
                if split in ("train", "heldout"):
                    assert not set(picked) & set(held), "a held-out item was used as an exemplar"
                ex[qid] = [[train.at[p, "question"], train.at[p, "answer"]] for p in picked]
            t1 = np.array(top1)
            st[split] = {"n": len(qids), "top1_sim_mean": round(float(t1.mean()), 4),
                         "top1_sim_ge_0.9": round(float((t1 >= 0.9).mean()), 4)}
        with open(out / f"exemplars_{track}.json", "w", encoding="utf-8") as fh:
            json.dump(ex, fh, ensure_ascii=False)
        st["index_sizes"] = {"pool": len(pool_ids), "full": len(full_ids)}
        stats[track] = st
        print(f"[{track}] {len(ex)} ids, {time.time() - t0:.0f}s  " +
              "  ".join(f"{s}: top1 {v['top1_sim_mean']} (>=0.9: {v['top1_sim_ge_0.9']})"
                        for s, v in st.items() if s != "index_sizes"), flush=True)
    C.write_json(out / "exemplar_stats.json", {"k": args.k, "stats": stats})
    return 0


if __name__ == "__main__":
    sys.exit(main())
