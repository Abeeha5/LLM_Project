"""
make_splits.py
Held-out and LoRA training id lists for Assignment 2. Train ids are shared by
the four tracks (same item, four varieties), so one draw serves every track.

Run from the repo root:

    python assignment2/scripts/make_splits.py                # all non-held-out ids
    python assignment2/scripts/make_splits.py --n 4000       # a 4,000 item training subset

Outputs (in --out)
    heldout_ids_{track}.txt       500 train ids, never trained on, identical in every track
    lora_train_ids_{track}.txt    LoRA training ids, one per line

RULES (CONTRACT.md)
    The 24 untranslated MSA answers (quality_flags.csv, flag untranslated_answer)
    are never held out in any track, so all four held-out sets stay identical and
    clean, and they are excluded from MSA training only.
    The training subset is the first n eligible ids of one fixed permutation, so
    en, arz and ajp get the same ids and msa differs only where a flagged id
    would have been picked.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TRACKS = ["en", "msa", "arz", "ajp"]
SEED = 13


def train_ids(data_dir, track):
    return pd.read_parquet(Path(data_dir) / f"train_{track}.parquet", columns=["id"])["id"].astype(str)


def flagged(flags_csv, track):
    fl = pd.read_csv(flags_csv)
    return set(fl[(fl.flag == "untranslated_answer") & (fl.split == "train") & (fl.lang == track)]["id"].astype(str))


def write_ids(path, ids):
    path.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/qa/mena")
    ap.add_argument("--flags", default="outputs/flags/quality_flags.csv")
    ap.add_argument("--out", default="assignment2/splits")
    ap.add_argument("--heldout", type=int, default=500)
    ap.add_argument("--n", type=int, default=None, help="LoRA training subset size per track (default: all)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ids = {t: train_ids(args.data, t) for t in TRACKS}
    base = set(ids["en"])
    for t in TRACKS:
        assert set(ids[t]) == base and ids[t].is_unique, f"train ids of {t} differ from en"
    bad = {t: flagged(args.flags, t) for t in TRACKS}
    assert len(bad["msa"]) == 24, f"expected 24 untranslated MSA ids, found {len(bad['msa'])}"
    any_bad = set().union(*bad.values())

    # one permutation of the sorted ids, so the draw does not depend on file order
    rng = np.random.default_rng(args.seed)
    order = list(np.array(sorted(base))[rng.permutation(len(base))])
    heldout = [i for i in order if i not in any_bad][:args.heldout]
    held = set(heldout)
    rest = [i for i in order if i not in held]

    print(f"seed {args.seed}  train ids {len(base)}  held-out {len(heldout)}  flagged (never held out) {len(any_bad)}")
    train_sets = {}
    for t in TRACKS:
        pool = [i for i in rest if i not in bad[t]]
        if args.n is not None and args.n > len(pool):
            raise SystemExit(f"--n {args.n} is larger than the {len(pool)} eligible {t} ids")
        tr = pool if args.n is None else pool[:args.n]
        assert not held & set(tr)
        train_sets[t] = set(tr)
        write_ids(out / f"heldout_ids_{t}.txt", heldout)
        write_ids(out / f"lora_train_ids_{t}.txt", tr)
        print(f"  [{t}] held-out {len(heldout):5d}  lora train {len(tr):5d}  excluded as untranslated {len(bad[t]):3d}"
              f"  same train ids as en: {len(train_sets[t] & train_sets['en'])}")
    print("wrote", out)


if __name__ == "__main__":
    main()
