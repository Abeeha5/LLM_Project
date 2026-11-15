"""
score_official.py
Scores prediction files with the organisers' scorer (CONTRACT.md section 5) and writes one row per
(system, track, split) to assignment2/results.csv. Runs under the A1 venv; the scorer itself runs in
its own Python (torch 2.6.0, transformers 4.57.6, ...), which this script calls as a subprocess.

    # A2 internal files (CONTRACT section 3): system/track/split come from the path
    python assignment2/scripts/score_official.py assignment2/predictions/dev/lora_r16_n8000_en.jsonl ...

    # A1 files (outputs/part3/preds/<name>_<track>.jsonl, rows with "id" and "pred"): all dev
    python assignment2/scripts/score_official.py --a1 outputs/part3/preds/b_qwen3b_image_*.jsonl
    python assignment2/scripts/score_official.py --a1 --all-a1         # every file in outputs/part3/preds

Options
    --a1                     inputs are A1 files: split dev, system "a1_<name>" (override with --system)
    --split S / --system X   override what the path says (one value for every input)
    --note TEXT              stored in the `note` column, e.g. PRELIMINARY
    --scorer-python PATH     default $MMCQA_SCORER_PYTHON, else third_party/scorer-venv/Scripts/python.exe
    --per-item               also write assignment2/results/per_item/<split>/<system>_<track>.csv
                             (id,bertscore_f1,bertscore_p,bertscore_r,rougeL) with per_item_scores.py, which
                             uses the same scorer internals, and stop unless its means equal score.py's
                             F1/P/R/ROUGE-L to 1e-6
    --dry-run                export + checks only, no scoring

For every input it
  1. reads the rows (key `pred`, or `answer` for an export), checks the ids equal the split's ids
     exactly (no duplicates), and writes the export assignment2/predictions/export/<split>/
     <system>_<track>/prediction.jsonl with {"id", "answer"} only (CONTRACT section 4);
  2. runs format_checker/check_format.py on the export (with --ids for dev/devtest);
  3. runs scorer/score.py on it, pinned weights, mmBERT backbone; the gold is a temporary
     <split>_<track>.jsonl ({"id", "answer"}, from the dev parquet or the held-out train rows) that is
     deleted afterwards;
  4. saves the scorer's JSON to assignment2/scores/<split>/<system>_<track>.json and upserts the row
     into assignment2/results.csv (key: system, track, split).

Before scoring it checks that third_party/mmcultureqa is at the pinned commit, that scorer/ has no
local changes, and that backbone.py names the pinned HUB_REVISION and layer. It refuses --no-pin.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2_common as C  # noqa: E402

A2 = C.ROOT / "assignment2"
SCORER_DIR = C.ROOT / "third_party" / "mmcultureqa"
EXPORT_DIR = A2 / "predictions" / "export"
SCORES_DIR = A2 / "scores"
RESULTS = A2 / "results.csv"
PER_ITEM_DIR = A2 / "results" / "per_item"
PER_ITEM_PY = Path(__file__).resolve().parent / "per_item_scores.py"
PER_ITEM_TOL = 1e-6
A1_PREDS = C.ROOT / "outputs" / "part3" / "preds"
COLUMNS = ["system", "track", "split", "n", "bs_f1", "bs_p", "bs_r", "bleu", "rouge_l", "coverage",
           "scorer_commit", "hub_revision", "backbone", "pred_sha256", "scored_at", "source_file", "note"]
METRICS = {"bs_f1": "BERTScore-F1", "bs_p": "BERTScore-P", "bs_r": "BERTScore-R", "bleu": "BLEU",
           "rouge_l": "ROUGE-L", "coverage": "Coverage"}


def default_scorer_python():
    if os.environ.get("MMCQA_SCORER_PYTHON"):
        return Path(os.environ["MMCQA_SCORER_PYTHON"])
    venv = C.ROOT / "third_party" / "scorer-venv"
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def git(*args):
    return subprocess.run(["git", "-C", str(SCORER_DIR), *args], capture_output=True, text=True, check=True).stdout.strip()


def check_scorer(cfg):
    """The clone is at the pinned commit, scorer/ and format_checker/ are untouched, and backbone.py
    names the pinned weights. Returns (commit, hub_revision)."""
    sc = cfg["scorer"]
    if not (SCORER_DIR / "scorer" / "score.py").exists():
        raise SystemExit(f"no scorer at {SCORER_DIR}; clone it as in CONTRACT.md section 5")
    commit = git("rev-parse", "HEAD")
    if commit != sc["commit"]:
        raise SystemExit(f"scorer at {commit}, CONTRACT pins {sc['commit']}")
    dirty = git("status", "--porcelain", "--", "scorer", "format_checker")
    if dirty:
        raise SystemExit(f"local changes in the scorer:\n{dirty}")
    src = (SCORER_DIR / "scorer" / "backbone.py").read_text(encoding="utf-8")
    rev = re.search(r'^HUB_REVISION = "([0-9a-f]+)"', src, re.M).group(1)
    model = re.search(r'^HUB_MODEL = "([^"]+)"', src, re.M).group(1)
    layers = int(re.search(r"^NUM_LAYERS = (\d+)", src, re.M).group(1))
    if (rev, model, layers) != (sc["hub_revision"], sc["hub_model"], sc["num_layers"]):
        raise SystemExit(f"backbone.py has {model}@{rev} layer {layers}, config pins "
                         f"{sc['hub_model']}@{sc['hub_revision']} layer {sc['num_layers']}")
    return commit, rev


def a1_name(path):
    """outputs/part3/preds/b_qwen3b_image_arz.jsonl -> ('a1_b_qwen3b_image', 'arz')"""
    stem = Path(path).name[: -len(".jsonl")]
    name, _, track = stem.rpartition("_")
    return f"a1_{name}", track


def resolve(path, args):
    p = Path(path)
    if args.a1:
        system, track = a1_name(p)
        split = "dev"
    elif p.name == "prediction.jsonl":                      # an export: .../export/<split>/<system>_<track>/
        system, _, track = p.parent.name.rpartition("_")
        split = p.parent.parent.name
    else:                                                   # internal: .../<split>/<system>_<track>.jsonl
        system, _, track = p.name[: -len(".jsonl")].rpartition("_")
        split = p.parent.name
    system, split = args.system or system, args.split or split
    if track not in C.TRACKS:
        raise SystemExit(f"{p}: cannot tell the track from the file name")
    if split not in C.PRED_SPLITS:
        raise SystemExit(f"{p}: split {split!r} is not one of {C.PRED_SPLITS}; pass --split")
    return system, track, split


def read_answers(path):
    out, dup = {}, 0
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = "pred" if "pred" in r else "answer"
        if not isinstance(r.get(key), str):
            raise SystemExit(f"{path}: row {r.get('id')} has no string 'pred' or 'answer'")
        dup += str(r["id"]) in out
        out[str(r["id"])] = r[key]
    if dup:
        raise SystemExit(f"{path}: {dup} duplicated ids")
    return out


def export(cfg, path, system, track, split):
    ans = read_answers(path)
    split_df = C.load_split(cfg, split, track)
    want = list(split_df["id"])
    if set(ans) != set(want):
        raise SystemExit(f"{path}: ids differ from {split}/{track} (missing {len(set(want) - set(ans))}, "
                         f"extra {len(set(ans) - set(want))})")
    out = EXPORT_DIR / split / f"{system}_{track}" / "prediction.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps({"id": i, "answer": ans[i]}, ensure_ascii=False) + "\n" for i in want)
    out.write_text(text, encoding="utf-8", newline="\n")
    return out, split_df, hashlib.sha256(out.read_bytes()).hexdigest()


def run(cmd, env=None):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if p.returncode != 0:
        raise SystemExit(f"failed ({p.returncode}): {' '.join(map(str, cmd))}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return p.stdout


def upsert(rows):
    old = []
    if RESULTS.exists():
        with RESULTS.open(encoding="utf-8", newline="") as f:
            old = list(csv.DictReader(f))
    keys = {(r["system"], r["track"], r["split"]) for r in rows}
    keep = [r for r in old if (r["system"], r["track"], r["split"]) not in keys]
    with RESULTS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in keep + rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})


def write_gold(split_df, path):
    """Gold (and the id list for the format checker) as <split>_<track>.jsonl with {"id", "answer"} rows.
    JSONL rather than the parquet: the scorer's requirements pin numpy<2 but not pyarrow, and current
    pyarrow wheels need numpy 2, so the scorer env cannot always read parquet."""
    cols = ["id", "answer"] if "answer" in split_df else ["id"]
    Path(path).write_text("".join(json.dumps(dict(zip(cols, map(str, v))), ensure_ascii=False) + "\n"
                                  for v in split_df[cols].itertuples(index=False)), encoding="utf-8")


def scorer_env():
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    env.pop("MMCQA_MODEL_DIR", None)          # score.py / per_item_scores.py pin the weights themselves
    return env


def run_score_py(scorer_python, gold, exp, track, split, out_json):
    """Official aggregate: scorer/score.py, pinned weights. Returns its submission_result block."""
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    log = run([scorer_python, SCORER_DIR / "scorer" / "score.py", "--gold", gold, "--pred", exp, "--lang", track,
               "--phase", split, "--out", out_json], scorer_env())
    if "weights pinned to" not in log:
        raise SystemExit(f"score.py did not pin the weights:\n{log}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_per_item(scorer_python, gold, exp, track, out_csv):
    """Per-item scores with the same scorer internals (per_item_scores.py). Returns the means."""
    log = run([scorer_python, PER_ITEM_PY, "--scorer-dir", SCORER_DIR, "--gold", gold, "--pred", exp,
               "--lang", track, "--out", out_csv], scorer_env())
    if "weights pinned to" not in log:
        raise SystemExit(f"per_item_scores.py did not pin the weights:\n{log}")
    return json.loads(log.strip().splitlines()[-1])


PER_ITEM_VS_AGG = {"bertscore_f1": "BERTScore-F1", "bertscore_p": "BERTScore-P", "bertscore_r": "BERTScore-R",
                   "rougeL": "ROUGE-L"}


def compare_means(means, block, tol=PER_ITEM_TOL):
    """|per-item mean - score.py aggregate| for each metric. score.py rounds to 6 decimals, so an exact
    match differs by at most 5e-7. Returns {metric: (per_item_mean, aggregate, diff, ok)}."""
    out = {}
    for k, v in PER_ITEM_VS_AGG.items():
        d = abs(means[k] - block[v])
        out[k] = (means[k], block[v], d, d <= tol)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--a1", action="store_true")
    ap.add_argument("--all-a1", action="store_true", help="with --a1: every *.jsonl in outputs/part3/preds")
    ap.add_argument("--split")
    ap.add_argument("--system")
    ap.add_argument("--note", default="")
    ap.add_argument("--per-item", action="store_true",
                    help="also write assignment2/results/per_item/<split>/<system>_<track>.csv and assert its means "
                         "equal score.py's aggregates to 1e-6")
    ap.add_argument("--scorer-python", type=Path, default=default_scorer_python())
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    files = []
    for f in args.files:
        files += sorted(glob.glob(f)) or [f]
    if args.all_a1:
        if not args.a1:
            raise SystemExit("--all-a1 needs --a1")
        files += sorted(str(p) for p in A1_PREDS.glob("*.jsonl"))
    if not files:
        raise SystemExit("no input files")
    if args.system and len({resolve(f, args) for f in files}) < len(files):
        raise SystemExit("--system would give several inputs the same (system, track, split)")

    cfg = C.load_config()
    commit, rev = check_scorer(cfg)
    if not args.dry_run and not args.scorer_python.exists():
        raise SystemExit(f"scorer python not found: {args.scorer_python}")
    check_py = SCORER_DIR / "format_checker" / "check_format.py"

    rows = []
    for f in files:
        system, track, split = resolve(f, args)
        exp, split_df, sha = export(cfg, f, system, track, split)
        print(f"[{system} {track} {split}] export {exp.relative_to(C.ROOT)}  sha256 {sha[:12]}", flush=True)
        if args.dry_run:
            continue
        with tempfile.TemporaryDirectory() as td:
            gold = Path(td) / f"{split}_{track}.jsonl"          # deleted with td
            write_gold(split_df, gold)
            run([args.scorer_python, check_py, "--pred", exp, "--lang", track, "--ids", gold], scorer_env())
            if split == "devtest":
                print("  devtest has no answers: format-checked only")
                continue
            t0 = time.time()
            res = run_score_py(args.scorer_python, gold, exp, track, split, SCORES_DIR / split / f"{system}_{track}.json")
            block = res["submission_result"]
            if args.per_item:
                out_csv = PER_ITEM_DIR / split / f"{system}_{track}.csv"
                means = run_per_item(args.scorer_python, gold, exp, track, out_csv)
                cmp = compare_means(means, block)
                for k, (m, a, d, ok) in cmp.items():
                    print(f"  per-item {k:<13} mean {m:.9f}  score.py {a:.6f}  |diff| {d:.1e}  {'ok' if ok else 'MISMATCH'}")
                bad = [k for k, v in cmp.items() if not v[3]]
                if bad:
                    raise SystemExit(f"{f}: per-item means differ from score.py by more than {PER_ITEM_TOL} in {bad}")
        row = {"system": system, "track": track, "split": split, "n": res["submission_metadata"]["n_items"],
               **{k: block[v] for k, v in METRICS.items()},
               "scorer_commit": commit, "hub_revision": rev, "backbone": "mmbert", "pred_sha256": sha,
               "scored_at": time.strftime("%Y-%m-%d"), "source_file": Path(f).resolve().relative_to(C.ROOT).as_posix(),
               "note": args.note}
        rows.append(row)
        upsert([row])                               # one row at a time, so a crash keeps what is done
        print(f"  bs_f1 {row['bs_f1']:.4f}  bleu {row['bleu']:.2f}  rouge_l {row['rouge_l']:.4f}  "
              f"coverage {row['coverage']}  ({time.time() - t0:.0f} s)", flush=True)
    print(f"{len(rows)} row(s) written to {RESULTS.relative_to(C.ROOT)}" if rows else "nothing scored")


if __name__ == "__main__":
    main()
