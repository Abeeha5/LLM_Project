"""Cell 7 of notebooks/mmcqa_a2_kaggle.ipynb, executed as written against dry-run outputs laid out
like /kaggle/working (runs/, outputs/predictions/, logs/), including fake run dirs."""
import json
import os
import shutil
from pathlib import Path

import pytest

import a2_common as C
import kaggle_summary as KS
from conftest import ROOT, run_script

NOTEBOOK = ROOT / "assignment2" / "notebooks" / "mmcqa_a2_kaggle.ipynb"
SYS = "lora_r16_n128_smoke"
TRACKS = ["en", "arz"]


def cell_source(prefix):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    (src,) = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith(prefix)]
    return src


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """runs/<SYS>_en from a real dry-run; runs/<SYS>_arz is a fake copy of it. Held-out predictions
    (4 items) for both tracks; en has one answer through the fp32 fix."""
    w = tmp_path_factory.mktemp("kaggle_working")
    runs, outs, logs = w / "runs", w / "outputs", w / "logs"
    logs.mkdir(parents=True)
    run_script("train_lora.py", "--track", "en", "--out_dir", runs / f"{SYS}_en", "--dry-run")
    shutil.copytree(runs / f"{SYS}_en", runs / f"{SYS}_arz")                     # fake arz run dir
    rc = json.loads((runs / f"{SYS}_arz" / "run_config.json").read_text(encoding="utf-8"))
    rc["args"]["track"] = "arz"
    (runs / f"{SYS}_arz" / "run_config.json").write_text(json.dumps(rc), encoding="utf-8")
    for t in TRACKS:
        out = outs / "predictions" / "heldout" / f"{SYS}_{t}.jsonl"
        run_script("generate.py", "--track", t, "--split", "heldout", "--adapter", runs / f"{SYS}_{t}" / "adapter_final",
                   "--out", out, "--dry-run", "--force_fp32", "1")
        run_script("generate.py", "--fp32_fix", "--adapter", runs / f"{SYS}_{t}" / "adapter_final", "--in", out, "--dry-run")
        (logs / f"{t}.log").write_text("== done\n", encoding="utf-8")
    return w


def namespace(w, cfg):
    runs = w / "runs"
    return {
        "cfg": cfg, "C": C, "json": json, "os": os, "shutil": shutil, "Path": Path,
        "WORK": w, "RUNS": runs, "OUTS": w / "outputs", "LOGS": w / "logs", "SYS": SYS,
        "ALL_TRACKS": TRACKS, "GEN_SPLITS": ["heldout"], "LIMIT": 4, "SMOKE": True, "N": None, "EPOCHS": 1,
        "SPLITS": ["heldout", "dev"], "DO_DEVTEST": False, "TIME_BUDGET_MIN": 170,
        "run_dir": lambda t: runs / f"{SYS}_{t}",
    }


def copy_work(work, tmp_path):
    w = tmp_path / "w"
    shutil.copytree(work, w)
    return w


def test_cell7_runs_on_dry_run_outputs(work, tmp_path, cfg, capsys):
    w = copy_work(work, tmp_path)
    exec(cell_source("# 7."), namespace(w, cfg))
    out = capsys.readouterr().out
    assert "summary OK" in out and "Language check" in out
    assert "en   heldout  n=    4  latin_only" in out and "arz  heldout  n=    4  has_arabic" in out
    assert "projected full run en:" in out and "budget 170 min" in out
    assert "--- en (heldout) ---" in out and "Q:" in out and "[fp32]" in out
    assert (w / "a2_outputs.zip").exists() and (w / "outputs" / f"summary_{SYS}.csv").exists()
    assert (w / "outputs" / "runs_meta" / f"{SYS}_en" / "skipped_items.csv").exists()


def test_cell7_missing_fields_do_not_crash(work, tmp_path, cfg, capsys):
    w = copy_work(work, tmp_path)
    rcp = w / "runs" / f"{SYS}_arz" / "run_config.json"
    rc = json.loads(rcp.read_text(encoding="utf-8"))
    for k in ("sec_per_step_mean", "effective_batch", "n_items", "peak_gpu_mem_bytes", "final_loss",
              "n_skipped_items", "wall_time_sec"):
        rc.pop(k, None)
    rcp.write_text(json.dumps(rc), encoding="utf-8")
    gp = w / "outputs" / "predictions" / "heldout" / f"{SYS}_en.gen_config.json"
    g = json.loads(gp.read_text(encoding="utf-8"))
    for k in ("fp32_fix", "sec_per_item_main", "peak_gpu_mem_bytes", "n_fp32_fallback"):
        g.pop(k, None)
    gp.write_text(json.dumps(g), encoding="utf-8")
    exec(cell_source("# 7."), namespace(w, cfg))
    out = capsys.readouterr().out
    assert "summary OK" in out and "projected full run arz: not available" in out


def test_cell7_missing_file_is_reported_after_zip(work, tmp_path, cfg, capsys):
    w = copy_work(work, tmp_path)
    (w / "outputs" / "predictions" / "heldout" / f"{SYS}_arz.jsonl").unlink()
    rc = json.loads((w / "runs" / f"{SYS}_en" / "run_config.json").read_text(encoding="utf-8"))
    rc["status"] = "aborted"
    (w / "runs" / f"{SYS}_en" / "run_config.json").write_text(json.dumps(rc), encoding="utf-8")
    with pytest.raises(RuntimeError) as e:
        exec(cell_source("# 7."), namespace(w, cfg))
    msg = str(e.value)
    assert "missing prediction file of arz/heldout" in msg and "training of en did not finish: status=aborted" in msg
    assert (w / "a2_outputs.zip").exists()                                      # zipped before raising
    assert "en   heldout" in capsys.readouterr().out                            # the rest was still printed


def test_truncated_run_is_not_a_problem(work, tmp_path, cfg):
    w = copy_work(work, tmp_path)
    p = w / "runs" / f"{SYS}_en" / "run_config.json"
    rc = json.loads(p.read_text(encoding="utf-8"))
    rc["status"] = "truncated_time_budget"
    p.write_text(json.dumps(rc), encoding="utf-8")
    res = KS.summarize(cfg, C, w / "runs", w / "outputs", SYS, TRACKS, ["heldout"], limit=4)
    assert res["problems"] == [] and list(res["table"]["train_status"]) == ["truncated_time_budget", "done"]


def test_language_helpers():
    assert KS.has_arabic("هذا طبق المنسف.") and KS.has_arabic("It is called كشري")
    assert not KS.has_arabic("The dish is mansaf.")
    assert KS.latin_only("The dish is mansaf, café.") and not KS.latin_only("It is called كشري")
    assert not KS.latin_only("") and not KS.latin_only("1234")
    assert KS.lang_ok("en", "Yes.") and KS.lang_ok("arz", "ده كشري") and not KS.lang_ok("msa", "Yes.")
