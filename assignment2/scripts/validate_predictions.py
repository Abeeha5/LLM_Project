"""
validate_predictions.py
Checks internal prediction files against CONTRACT.md section 3. Prints one PASS/FAIL line per file
and exits 1 if any file fails.

    python assignment2/scripts/validate_predictions.py <file.jsonl | dir> [...]

A directory is searched for */<split>/<system>_<track>.jsonl. Checks per file:
  - file name is <system>_<track>.jsonl inside a <split>/ directory (heldout, dev, devtest)
  - every line parses as JSON and passes a2_common.validate_row (fields, types, track, source, split)
  - track / split / system of every row agree with the path; one seed throughout
  - ids equal the split's ids exactly: no missing, no extra, no duplicates
  - no leftover <file>.needs_fp32.txt
  - if <system>_<track>.gen_config.json exists: rows with fp32_fallback=true == n_fp32_fallback, and the
    ids of the fp32_fix records are exactly the fp32_fallback rows
  - informational: empty preds and preds a2_common.is_degenerate flags
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2_common as C  # noqa: E402


def split_ids(cfg, split, track, _cache={}):
    key = (split, track)
    if key not in _cache:
        _cache[key] = list(C.load_split(cfg, split, track)["id"])
    return _cache[key]


def parse_path(p):
    split = p.parent.name
    stem = p.name[: -len(".jsonl")]
    system, _, track = stem.rpartition("_")
    return system, track, split


def validate_file(cfg, p):
    p = Path(p)
    errs, info = [], {}
    system, track, split = parse_path(p)
    if split not in C.PRED_SPLITS:
        return [f"parent directory {split!r} is not a split"], info
    if track not in C.TRACKS or not system:
        return [f"file name {p.name!r} is not <system>_<track>.jsonl"], info

    rows, bad_lines = [], 0
    for k, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            errs.append(f"line {k}: blank line")
            continue
        try:
            r = json.loads(line)
            C.validate_row(r)
        except (ValueError, json.JSONDecodeError) as e:
            bad_lines += 1
            if bad_lines <= 3:
                errs.append(f"line {k}: {e}")
            continue
        rows.append(r)
    if bad_lines > 3:
        errs.append(f"... {bad_lines} bad lines in total")

    for field, want in (("track", track), ("split", split), ("system", system)):
        wrong = sum(r[field] != want for r in rows)
        if wrong:
            errs.append(f"{wrong} rows with {field} != {want!r}")
    seeds = Counter(r["seed"] for r in rows)
    if len(seeds) > 1:
        errs.append(f"several seeds: {dict(seeds)}")

    ids = [r["id"] for r in rows]
    dup = [i for i, c in Counter(ids).items() if c > 1]
    want_ids = split_ids(cfg, split, track)
    missing = set(want_ids) - set(ids)
    extra = set(ids) - set(want_ids)
    if dup:
        errs.append(f"{len(dup)} duplicated ids")
    if missing:
        errs.append(f"{len(missing)} ids of {split}/{track} missing")
    if extra:
        errs.append(f"{len(extra)} ids not in {split}/{track}")
    if len(ids) != len(want_ids):
        errs.append(f"{len(ids)} rows, expected {len(want_ids)}")

    side = p.with_name(p.name + ".needs_fp32.txt")
    if side.exists():
        errs.append(f"leftover {side.name}")

    fb_ids = {r["id"] for r in rows if r["fp32_fallback"]}
    info["fp32_rows"] = len(fb_ids)
    gc_path = p.with_name(f"{system}_{track}.gen_config.json")
    if gc_path.exists():
        gc = json.loads(gc_path.read_text(encoding="utf-8"))
        n_gc = gc.get("n_fp32_fallback")
        if n_gc != len(fb_ids):
            errs.append(f"{len(fb_ids)} fp32_fallback rows but gen_config n_fp32_fallback={n_gc}")
        fixed = set()
        for rec in gc.get("fp32_fix") or []:
            fixed |= set(rec.get("ids", []))
        if fixed != fb_ids:
            errs.append(f"fp32_fix ids ({len(fixed)}) != fp32_fallback rows ({len(fb_ids)})")
        if gc.get("n_needs_fp32"):
            errs.append(f"gen_config n_needs_fp32={gc['n_needs_fp32']}")
        if gc.get("complete") is False:
            errs.append("gen_config complete=false")
        info["sources"] = dict(Counter(r["source"] for r in rows))
    else:
        info["gen_config"] = "absent"

    info["rows"] = len(rows)
    info["empty"] = sum(not r["pred"].strip() for r in rows)
    info["degenerate"] = sum(C.is_degenerate(r["pred"]) for r in rows)
    return errs, info


def find_files(paths):
    out = []
    for a in paths:
        a = Path(a)
        if a.is_dir():
            out += sorted(f for f in a.rglob("*.jsonl") if f.parent.name in C.PRED_SPLITS)
        else:
            out.append(a)
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit(__doc__)
    cfg = C.load_config()
    n_fail = 0
    for p in find_files(argv):
        errs, info = validate_file(cfg, p)
        n_fail += bool(errs)
        tag = "FAIL" if errs else "PASS"
        print(f"{tag}  {p.parent.name}/{p.name}  " + "  ".join(f"{k}={v}" for k, v in info.items()))
        for e in errs:
            print(f"      - {e}")
    print(f"{n_fail} file(s) failed" if n_fail else "all files passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
