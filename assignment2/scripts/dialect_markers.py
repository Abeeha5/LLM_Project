"""
dialect_markers.py  (Role 2, task 5)
Share of dialect vs MSA function-word markers in the arz and ajp dev outputs:
gold vs A1 Baseline B vs LoRA (plus retrieval and gate when their files exist).

Marker lists are the A1 lists (error_analysis.MARKERS, copied unchanged so this script does not import
the A1 scorer). Tokens come from textutils.tokenize(text, "arz"), as in A1 dialect_probe.py. "مش" and
"اللي" are in both dialect lists; each track is checked against its own dialect list.

Per (track, source):
    share_dialect   share of answers with >= 1 marker of the track's dialect, with 95% bootstrap CI
    share_msa       share of answers with >= 1 MSA marker, with 95% bootstrap CI
    dialect_per100 / msa_per100   marker tokens per 100 tokens
Output: results/dialect_markers.csv

    python assignment2/scripts/dialect_markers.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import a2_common as C          # noqa: E402
import textutils as T          # noqa: E402

MARKERS = {   # = error_analysis.MARKERS (A1)
    "egyptian": ["مش", "عشان", "علشان", "ده", "دي", "دول", "كده", "ازاي", "ايه", "فين", "امتي", "بتاع", "بتاعه", "بتاعة",
                 "اوي", "لسه", "اللي"],
    "levantine": ["هيك", "شو", "هاد", "هادا", "هاي", "هدول", "كتير", "منيح", "ليش", "وين", "هلق", "هلا", "مش",
                  "اللي", "شي"],
    "msa": ["ليس", "الذي", "التي", "الذين", "هذا", "هذه", "ذلك", "تلك", "سوف", "لقد"],
}
DIALECT = {"arz": "egyptian", "ajp": "levantine"}
A2 = C.ROOT / "assignment2"
N_BOOT, SEED = 10_000, 13


def ci(x):
    rng = np.random.default_rng(SEED)
    b = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return np.quantile(b, [0.025, 0.975])


def sources(cfg, track):
    gold = C.load_split(cfg, "dev", track).set_index("id")["answer"]
    out = {"gold": gold}
    b = C.ROOT / "outputs" / "part3" / "preds" / f"b_qwen3b_image_{track}.jsonl"
    if b.exists():
        out["baseline_b"] = pd.read_json(b, lines=True, dtype={"id": str}).set_index("id")["pred"]
    for name, system in [("lora", "lora_r16_n8000"), ("retrieval", "retrieval"), ("gate", "gate")]:
        p = A2 / "predictions" / "dev" / f"{system}_{track}.jsonl"
        if p.exists():
            out[name] = pd.read_json(p, lines=True, dtype={"id": str}).set_index("id")["pred"]
    return {k: v.reindex(gold.index).fillna("") for k, v in out.items()}


def main():
    cfg = C.load_config()
    rows = []
    for track, dia in DIALECT.items():
        dset, mset = set(MARKERS[dia]), set(MARKERS["msa"])
        for name, texts in sources(cfg, track).items():
            toks = [T.tokenize(t, "arz") for t in texts]
            nd = np.array([sum(w in dset for w in t) for t in toks], float)
            nm = np.array([sum(w in mset for w in t) for t in toks], float)
            ntok = max(sum(len(t) for t in toks), 1)
            hd, hm = (nd > 0).astype(float), (nm > 0).astype(float)
            (dl, dh), (ml, mh) = ci(hd), ci(hm)
            rows.append({"track": track, "dialect_list": dia, "source": name, "n": len(toks),
                         "share_dialect": hd.mean(), "share_dialect_ci_low": dl, "share_dialect_ci_high": dh,
                         "share_msa": hm.mean(), "share_msa_ci_low": ml, "share_msa_ci_high": mh,
                         "dialect_per100": 100 * nd.sum() / ntok, "msa_per100": 100 * nm.sum() / ntok})
    out = pd.DataFrame(rows)
    path = A2 / "results" / "dialect_markers.csv"
    out.to_csv(path, index=False)
    print(out[["track", "source", "share_dialect", "share_msa", "dialect_per100", "msa_per100"]].round(3)
          .to_string(index=False))
    print("wrote", path.relative_to(C.ROOT))


if __name__ == "__main__":
    main()
