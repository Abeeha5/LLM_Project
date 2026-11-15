"""
bootstrap.py  (Role 2, task 4)
Paired bootstrap over items on the official per-item BERTScore F1 (CONTRACT section 5):
10,000 resamples, seed 13, the same resampled item indices for both systems of a pair.

Comparisons (within one track only, rule 7), each run where both per-item CSVs exist:
    dev      lora_r16_n8000 vs a1_b_qwen3b_image (Baseline B)
    dev      lora_r16_n8000 vs retrieval
    dev      gate vs lora_r16_n8000, gate vs retrieval
    heldout  lora_r16_n8000 vs retrieval, gate (out-of-fold) vs both

Output: results/bootstrap.csv with mean_a, mean_b, diff = a - b, 95% percentile CI of the diff,
p_two_sided = 2 * min(P(diff* <= 0), P(diff* >= 0)), and the share of items where a > b.

    python assignment2/scripts/bootstrap.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2_common as C          # noqa: E402

A2 = C.ROOT / "assignment2"
N_BOOT, SEED = 10_000, 13
LORA, BASE_B = "lora_r16_n8000", "a1_b_qwen3b_image"
PAIRS = {"dev": [(LORA, BASE_B), (LORA, "retrieval"), ("gate", LORA), ("gate", "retrieval")],
         "heldout": [(LORA, "retrieval"), ("gate", LORA), ("gate", "retrieval")]}


def load(split, system, track):
    p = A2 / "results" / "per_item" / split / f"{system}_{track}.csv"
    return pd.read_csv(p, dtype={"id": str}).set_index("id")["bertscore_f1"] if p.exists() else None


def paired(a, b, n_boot=N_BOOT, seed=SEED):
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    bd = d[idx].mean(1)
    lo, hi = np.quantile(bd, [0.025, 0.975])
    p = 2 * min((bd <= 0).mean(), (bd >= 0).mean())
    return d.mean(), lo, hi, min(p, 1.0)


def main():
    rows = []
    for split, pairs in PAIRS.items():
        for track in C.TRACKS:
            for sa, sb in pairs:
                a, b = load(split, sa, track), load(split, sb, track)
                if a is None or b is None:
                    print(f"skip {split} {track} {sa} vs {sb}: per-item CSV missing")
                    continue
                if set(a.index) != set(b.index):
                    raise SystemExit(f"{split} {track} {sa} vs {sb}: item ids differ")
                b = b.loc[a.index]
                diff, lo, hi, p = paired(a.to_numpy(), b.to_numpy())
                rows.append({"split": split, "track": track, "system_a": sa, "system_b": sb, "n": len(a),
                             "mean_a": a.mean(), "mean_b": b.mean(), "diff": diff, "ci_low": lo, "ci_high": hi,
                             "p_two_sided": p, "share_a_wins": (a.to_numpy() > b.to_numpy()).mean(),
                             "n_boot": N_BOOT, "seed": SEED})
    out = pd.DataFrame(rows)
    path = A2 / "results" / "bootstrap.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out[["split", "track", "system_a", "system_b", "mean_a", "mean_b", "diff", "ci_low", "ci_high",
                   "p_two_sided"]].round(4).to_string(index=False))
    print("wrote", path.relative_to(C.ROOT))


if __name__ == "__main__":
    main()
