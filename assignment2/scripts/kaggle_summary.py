"""
kaggle_summary.py
Summary of a Kaggle run (notebooks/mmcqa_a2_kaggle.ipynb, cell 7): one row per (track, split)
with training and generation figures, a language check of the predictions, and sample answers.

Robust by design: a missing field is shown as None (never a KeyError); a missing file or a short
prediction file is collected in `problems` instead of stopping the summary, so everything that
exists is still printed. The notebook raises on `problems` after zipping the outputs.

Language check: for msa/arz/ajp the share of predictions that contain Arabic script; for en the
share that are Latin-only (every letter in a Latin script block, at least one letter).
"""
import json
import re
import unicodedata
from pathlib import Path

ARABIC_RE = re.compile("[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
TRAIN_OK = ("done", "truncated_time_budget")


def has_arabic(text):
    return bool(ARABIC_RE.search(text or ""))


def latin_only(text):
    letters = [c for c in (text or "") if c.isalpha()]
    return bool(letters) and all(unicodedata.name(c, "").startswith("LATIN") for c in letters)


def lang_ok(track, text):
    return latin_only(text) if track == "en" else has_arabic(text)


def read_json(path, problems, what):
    path = Path(path)
    if not path.exists():
        problems.append(f"missing {what}: {path}")
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        problems.append(f"unreadable {what}: {path} ({e})")
        return {}


def read_preds(path, problems, what):
    path = Path(path)
    if not path.exists():
        problems.append(f"missing {what}: {path}")
        return []
    rows = []
    for k, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                problems.append(f"{what}: line {k + 1} is not valid JSON ({path})")
    return rows


def _gb(x):
    return round(x / 1e9, 2) if isinstance(x, (int, float)) else None


def _round(x, n):
    return round(x, n) if isinstance(x, (int, float)) else None


def summarize(cfg, C, runs, outs, system, tracks, splits, limit=None, n_samples=3):
    """Returns {"table": DataFrame, "language": DataFrame, "samples": str, "problems": [str]}.
    C is the a2_common module (split loading)."""
    import pandas as pd

    runs, outs = Path(runs), Path(outs)
    problems, rows, lang_rows, samples = [], [], [], []
    for t in tracks:
        rc = read_json(runs / f"{system}_{t}" / "run_config.json", problems, f"run_config.json of {t}")
        status = rc.get("status")
        if rc and status not in TRAIN_OK:
            problems.append(f"training of {t} did not finish: status={status} {rc.get('abort_reason') or ''}".strip())
        for sp in splits:
            f = outs / "predictions" / sp / f"{system}_{t}.jsonl"
            g = read_json(f.with_name(f.stem + ".gen_config.json"), problems, f"gen_config of {t}/{sp}")
            preds = read_preds(f, problems, f"prediction file of {t}/{sp}")
            try:
                expected = limit or len(C.load_split(cfg, sp, t))
            except Exception as e:              # noqa: BLE001 - report, do not stop the summary
                problems.append(f"cannot load split {sp}/{t}: {e}")
                expected = None
            if preds and expected is not None and len(preds) != expected:
                problems.append(f"{t}/{sp}: {len(preds)} rows, expected {expected}")
            needs = f.with_name(f.name + ".needs_fp32.txt")
            if needs.exists() and needs.read_text(encoding="utf-8").strip():
                problems.append(f"{t}/{sp}: float32 fix not done ({needs.name} still lists ids)")
            fix = g.get("fp32_fix") or []
            fix_last = fix[-1] if isinstance(fix, list) and fix and isinstance(fix[-1], dict) else {}
            rows.append({
                "track": t, "split": sp, "train_status": status, "n_train": rc.get("n_items"),
                "steps": rc.get("steps_done"), "planned": rc.get("total_optimizer_steps"),
                "sec/step": rc.get("sec_per_step_mean"), "tok/step": rc.get("tokens_per_step_mean"),
                "train_peak_GB": _gb(rc.get("peak_gpu_mem_bytes")),
                "train_min": _round((rc.get("wall_time_sec") or 0) / 60, 1) if rc.get("wall_time_sec") is not None else None,
                "scaler_skips": rc.get("skipped_steps"), "nan_items": rc.get("n_skipped_items"),
                "final_loss": _round(rc.get("final_loss"), 4),
                "gen_s/item": g.get("sec_per_item_main"), "gen_peak_GB": _gb(g.get("peak_gpu_mem_bytes")),
                "fp32_fallbacks": g.get("n_fp32_fallback"), "fp32_s/item": fix_last.get("sec_per_item"),
                "rows": len(preds) if preds else (0 if f.exists() else None), "expected": expected,
                "rows_ok": bool(preds) and expected is not None and len(preds) == expected,
            })
            if preds:
                ok = [lang_ok(t, r.get("pred", "")) for r in preds]
                lang_rows.append({
                    "track": t, "split": sp, "n": len(preds),
                    "check": "latin_only" if t == "en" else "has_arabic",
                    "share_ok": round(sum(ok) / len(preds), 3),
                    "share_arabic": round(sum(has_arabic(r.get("pred", "")) for r in preds) / len(preds), 3),
                    "share_latin_only": round(sum(latin_only(r.get("pred", "")) for r in preds) / len(preds), 3),
                    "empty": sum(not (r.get("pred") or "").strip() for r in preds),
                })
        # samples from the first split that has predictions
        for sp in splits:
            f = outs / "predictions" / sp / f"{system}_{t}.jsonl"
            if not f.exists():
                continue
            P = read_preds(f, [], "")[:n_samples]
            try:
                Q = C.load_split(cfg, sp, t).set_index("id")
            except Exception:                   # noqa: BLE001
                Q = None
            samples.append(f"--- {t} ({sp}) ---")
            for r in P:
                rid = r.get("id")
                if Q is not None and rid in Q.index:
                    samples.append(f"Q:    {Q.loc[rid, 'question']}")
                samples.append(f"pred: {r.get('pred')}" + ("   [fp32]" if r.get("fp32_fallback") else ""))
                if Q is not None and rid in Q.index and "answer" in Q.columns:
                    samples.append(f"gold: {Q.loc[rid, 'answer']}")
                samples.append("")
            break
    return {"table": pd.DataFrame(rows), "language": pd.DataFrame(lang_rows),
            "samples": "\n".join(samples), "problems": problems}
