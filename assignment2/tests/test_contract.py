"""The prediction schema in a2_common must be the table in CONTRACT.md section 3; splits follow section 1."""
import re

import a2_common as C
from conftest import ROOT

TYPES = {"str": str, "int": int, "bool": bool}


def contract_fields():
    text = (ROOT / "assignment2" / "CONTRACT.md").read_text(encoding="utf-8")
    sec = text.split("## 3. Prediction file")[1].split("## 4.")[0]
    rows = re.findall(r"^\| `(\w+)` \| (\w+) \|", sec, flags=re.M)
    return {name: TYPES[typ] for name, typ in rows}


def test_schema_matches_contract():
    assert contract_fields() == C.PRED_FIELDS


def test_validate_row():
    import pytest

    good = {"id": "x", "track": "arz", "pred": "", "source": "lora", "system": "s", "seed": 13,
            "fp32_fallback": False, "split": "heldout", "sec_per_item": 0.1}
    C.validate_row(good)
    for bad in ({**good, "seed": True}, {**good, "fp32_fallback": 0}, {**good, "source": "gate"},
                {**good, "split": "train"}, {**good, "answer": "gold"}):
        with pytest.raises(ValueError):
            C.validate_row(bad)
    for k in C.PRED_FIELDS:
        with pytest.raises(ValueError):
            C.validate_row({kk: v for kk, v in good.items() if kk != k})


def test_splits(cfg):
    held = C.heldout_ids(cfg, "en")
    assert len(held) == 500 and all(C.heldout_ids(cfg, t) == held for t in C.TRACKS)
    pools = {t: C.train_pool_ids(cfg, t) for t in C.TRACKS}
    assert {t: len(p) for t, p in pools.items()} == {"en": 9500, "msa": 9476, "arz": 9500, "ajp": 9500}
    assert len(C.dropped_ids(cfg, "msa")) == 24
    for t in C.TRACKS:
        assert not set(held) & set(pools[t])
        assert not C.dropped_ids(cfg, t) & set(pools[t])
        assert not set(held) & C.dropped_ids(cfg, "msa")
    dev = set(C.load_split(cfg, "dev", "en")["id"])
    devtest = set(C.load_split(cfg, "devtest", "en")["id"])
    assert len(dev) == len(devtest) == 1000 and not dev & devtest
    assert not (dev | devtest) & set(C.load_split(cfg, "train", "en")["id"])


def test_subset_same_ids_every_track(cfg):
    a = C.subset_ids(cfg, 300, 13)
    assert a == C.subset_ids(cfg, 300, 13) and len(set(a)) == 300
    for t in C.TRACKS:
        assert list(C.load_split(cfg, "train", t, ids=a)["id"].sort_values()) == a


def test_inputs_only_question_and_image(cfg):
    for split in C.SPLITS:
        cols = set(C.load_split(cfg, split, "msa").columns)
        assert cols <= {"id", "image", "question", "answer"}
        assert "answer" not in cols if split == "devtest" else "answer" in cols


def test_degenerate():
    for s in ["", "   ", "!!!!", "!!!! a", "1234", "...", "aaaaaab", "؟؟؟؟؟"]:
        assert C.is_degenerate(s), s
    for s in ["Yes.", "The dish is mansaf.", "هذا طبق المنسف.", "ده كشري", "It is 1990."]:
        assert not C.is_degenerate(s), s
