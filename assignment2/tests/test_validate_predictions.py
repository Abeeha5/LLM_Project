"""validate_predictions.py: a CONTRACT-conform file passes; a duplicate id, a missing id and a leftover
needs_fp32 list each fail."""
import json

import pytest

import a2_common as C
import validate_predictions as V

SYS, TRACK, SPLIT = "toy", "en", "heldout"


def write_file(tmp_path, cfg, mutate=None, n_fp32=1):
    d = tmp_path / SPLIT
    d.mkdir(exist_ok=True)
    ids = C.heldout_ids(cfg, TRACK)
    rows = [{"id": i, "track": TRACK, "pred": "An answer.", "source": "lora", "system": SYS, "seed": 13,
             "fp32_fallback": k < n_fp32, "split": SPLIT} for k, i in enumerate(ids)]
    if mutate:
        rows = mutate(rows)
    p = d / f"{SYS}_{TRACK}.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    gc = {"n_fp32_fallback": n_fp32, "n_needs_fp32": 0, "complete": True,
          "fp32_fix": [{"n": n_fp32, "ids": ids[:n_fp32]}]}
    (d / f"{SYS}_{TRACK}.gen_config.json").write_text(json.dumps(gc), encoding="utf-8")
    return p


def test_good_file_passes(tmp_path, cfg):
    errs, info = V.validate_file(cfg, write_file(tmp_path, cfg))
    assert errs == [] and info["rows"] == 500 and info["fp32_rows"] == 1
    assert V.main([str(tmp_path)]) == 0


@pytest.mark.parametrize("name, mutate, expect", [
    ("duplicate", lambda rows: rows[:-1] + [rows[0]], "duplicated ids"),
    ("missing", lambda rows: rows[:-1], "ids of heldout/en missing"),
])
def test_bad_ids_fail(tmp_path, cfg, name, mutate, expect):
    errs, _ = V.validate_file(cfg, write_file(tmp_path, cfg, mutate))
    assert any(expect in e for e in errs), errs
    assert V.main([str(tmp_path)]) == 1


def test_leftover_needs_fp32_fails(tmp_path, cfg):
    p = write_file(tmp_path, cfg)
    p.with_name(p.name + ".needs_fp32.txt").write_text("some-id\n", encoding="utf-8")
    errs, _ = V.validate_file(cfg, p)
    assert any("leftover" in e for e in errs), errs
