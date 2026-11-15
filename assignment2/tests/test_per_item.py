"""Per-item scores (per_item_scores.py) average to score.py's aggregate, on a 5-item toy file.
Needs the pinned scorer clone and its env (third_party/); skipped otherwise. CPU, about a minute."""
import csv
import json

import pytest

import score_official as S

pytestmark = pytest.mark.skipif(
    not (S.SCORER_DIR / "scorer" / "score.py").exists() or not S.default_scorer_python().exists(),
    reason="scorer clone or scorer env missing (CONTRACT section 5)")

GOLD = [
    ("t1", "The dish is mansaf, a lamb stew cooked in fermented yogurt and served on rice."),
    ("t2", "The building is a mosque with a tall minaret and a green dome."),
    ("t3", "People gather for the Eid prayer in the square in the early morning."),
    ("t4", "The pastry is kunafa, made with shredded dough, cheese and sugar syrup."),
    ("t5", "The boat is a dhow, a traditional wooden sailing vessel of the Gulf."),
]
PRED = {"t1": "This is mansaf, lamb cooked in yogurt over rice.", "t2": "A mosque with a minaret.",
        "t3": "", "t4": "Kunafa with cheese and syrup.", "t5": "A wooden dhow boat used for trade."}


def test_per_item_mean_equals_aggregate(tmp_path):
    S.check_scorer(S.C.load_config())
    gold = tmp_path / "heldout_en.jsonl"
    gold.write_text("".join(json.dumps({"id": i, "answer": a}) + "\n" for i, a in GOLD), encoding="utf-8")
    pred = tmp_path / "prediction.jsonl"
    pred.write_text("".join(json.dumps({"id": i, "answer": PRED[i]}) + "\n" for i, _ in GOLD), encoding="utf-8")
    res = S.run_score_py(S.default_scorer_python(), gold, pred, "en", "heldout", tmp_path / "agg.json")
    out_csv = tmp_path / "per_item.csv"
    means = S.run_per_item(S.default_scorer_python(), gold, pred, "en", out_csv)
    cmp = S.compare_means(means, res["submission_result"])
    assert all(ok for *_, ok in cmp.values()), cmp
    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert [r["id"] for r in rows] == sorted(PRED)
    t3 = next(r for r in rows if r["id"] == "t3")              # empty answer scores 0, as in backbone.evaluate
    assert float(t3["bertscore_f1"]) == 0.0 and float(t3["rougeL"]) == 0.0
    assert means["n_empty"] == 1 and res["submission_result"]["Coverage"] == 0.8
