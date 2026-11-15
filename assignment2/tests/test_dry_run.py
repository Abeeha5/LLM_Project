"""End-to-end CPU dry runs of train_lora.py and generate.py with a tiny random Qwen2.5-VL."""
import json
import shutil

import pytest
import torch
from safetensors.torch import load_file

import a2_common as C
from conftest import run_script

RUN_CONFIG_KEYS = {
    "status", "args", "hparams", "config", "model_id", "code", "versions", "n_items", "train_ids_sha256",
    "effective_batch", "total_optimizer_steps", "warmup_steps", "trainable_params", "total_params",
    "adapted_modules_count", "adapted_modules_sample", "vision_trainable_params", "train_pixels",
    "steps_done", "sec_per_step_mean", "tokens_per_step_mean", "peak_gpu_mem_bytes", "skipped_steps",
    "wall_time_sec", "final_loss", "mean_loss", "n_skipped_items", "skipped_item_ids",
    "n_skipped_micro_batches", "empty_steps",
}


@pytest.fixture(scope="module")
def train_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("train") / "run_a"
    p = run_script("train_lora.py", "--track", "en", "--out_dir", out, "--dry-run")
    print(p.stdout)
    return out, p.stdout


def test_train_dry_run_outputs(train_run):
    out, stdout = train_run
    rc = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    assert rc["status"] == "done"
    assert RUN_CONFIG_KEYS <= set(rc)
    assert rc["steps_done"] == rc["total_optimizer_steps"] == 3
    assert rc["n_items"] == 4 and rc["effective_batch"] == 2
    assert rc["vision_trainable_params"] == 0
    for k in ("python", "torch", "transformers", "peft", "accelerate", "bitsandbytes", "cuda", "gpu_count"):
        assert k in rc["versions"]
    adapted = (out / "adapted_modules.txt").read_text(encoding="utf-8").split()
    assert len(adapted) == 14 and not [a for a in adapted if "visual" in a]
    assert all(a.startswith("model.language_model.layers.") for a in adapted)
    assert {a.rsplit(".", 1)[1] for a in adapted} == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    assert sorted(p.name for p in out.glob("ckpt-*")) == ["ckpt-2", "ckpt-3"]       # keep_last_ckpts = 2
    assert (out / "adapter_final" / "adapter_model.safetensors").exists()
    keys = load_file(out / "adapter_final" / "adapter_model.safetensors").keys()
    assert keys and not [k for k in keys if "visual" in k]
    log = (out / "train_log.csv").read_text(encoding="utf-8").splitlines()
    assert log[0].startswith("step,") and log[-1].startswith("3,")
    ids = (out / "train_ids.txt").read_text(encoding="utf-8").split()
    assert len(ids) == 4
    assert rc["n_skipped_items"] == 0 and rc["skipped_item_ids"] == []
    assert (out / "skipped_items.csv").read_text(encoding="utf-8").splitlines() == ["step,id,loss"]


def test_train_nan_item_is_skipped(cfg, tmp_path):
    """A non-finite loss on one item: no backward for it, logged, training continues."""
    bad = C.subset_ids(cfg, 4, 13)[0]
    out = tmp_path / "nan_run"
    p = run_script("train_lora.py", "--track", "en", "--out_dir", out, "--dry-run", "--dry_nan_ids", bad)
    assert "micro-batch skipped" in p.stdout
    rc = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    assert rc["status"] == "done" and rc["steps_done"] == 3
    assert rc["skipped_item_ids"] == [bad] and rc["n_skipped_items"] >= 1
    assert rc["n_skipped_micro_batches"] == rc["n_skipped_items"] and rc["final_loss"] is not None
    import csv

    rows = list(csv.DictReader(open(out / "skipped_items.csv", encoding="utf-8")))
    assert len(rows) == rc["n_skipped_items"] and {r["id"] for r in rows} == {bad}
    assert all(r["loss"] == "nan" for r in rows) and all(1 <= int(r["step"]) <= 3 for r in rows)
    assert (out / "adapter_final" / "adapter_model.safetensors").exists()


def test_train_time_budget_truncates(tmp_path):
    """--time_budget_min: stop after the step that crosses the budget, save, status truncated, exit 0."""
    out = tmp_path / "budget_run"
    p = run_script("train_lora.py", "--track", "en", "--out_dir", out, "--dry-run", "--time_budget_min", "0.01")
    assert p.returncode == 0 and "time budget of 0.01 min reached after step 1/3" in p.stdout
    rc = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    assert rc["status"] == "truncated_time_budget" and rc["steps_done"] == 1 and rc["truncated_at_step"] == 1
    assert rc["total_optimizer_steps"] == 3 and rc["time_budget_min"] == 0.01
    assert (out / "adapter_final" / "adapter_model.safetensors").exists() and (out / "ckpt-1").exists()
    assert (out / "train_log.csv").read_text(encoding="utf-8").splitlines()[-1].startswith("1,")
    # a later --resume sees the finished adapter and does nothing
    q = run_script("train_lora.py", "--track", "en", "--out_dir", out, "--dry-run", "--resume")
    assert "nothing to do" in q.stdout


def test_train_aborts_when_too_many_items_skipped(cfg, tmp_path):
    """Abort rule: more than nan_max_frac of the last nan_window_micro micro-batches non-finite."""
    import yaml

    c = C.load_config()
    c["train"]["nan_window_micro"] = 4                    # small window so the dry run can hit it
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(c), encoding="utf-8")
    out = tmp_path / "abort_run"
    every = ",".join(C.subset_ids(cfg, 4, 13))
    p = run_script("train_lora.py", "--track", "en", "--out_dir", out, "--dry-run", "--config", cfg_path,
                   "--dry_nan_ids", every, check=False)
    assert p.returncode == 2 and "ABORT" in p.stdout
    rc = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    assert rc["status"] == "aborted" and "non-finite" in rc["abort_reason"]
    assert not (out / "adapter_final").exists()


def test_vision_frozen_in_model(cfg):
    """Same construction as train_lora.py: no vision parameter is trainable or adapted."""
    from peft import LoraConfig, get_peft_model

    m = C.tiny_model(cfg)
    for p in m.parameters():
        p.requires_grad_(False)
    m = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules=C.LORA_TARGET_REGEX))
    assert C.vision_trainable_params(m) == 0
    assert not [n for n in C.adapted_module_names(m) if "visual" in n]
    vision_linears = [n for n, mod in m.named_modules() if "visual" in n and n.endswith(("gate_proj", "up_proj", "down_proj"))]
    assert vision_linears and all(not hasattr(dict(m.named_modules())[n], "lora_A") for n in vision_linears)


def test_train_resume_is_exact(train_run, tmp_path):
    out_a, _ = train_run
    out_b = tmp_path / "run_b"
    shutil.copytree(out_a, out_b)
    shutil.rmtree(out_b / "ckpt-3")
    shutil.rmtree(out_b / "adapter_final")
    p = run_script("train_lora.py", "--track", "en", "--out_dir", out_b, "--dry-run", "--resume")
    assert "resumed from ckpt-2: step 2" in p.stdout
    a = load_file(out_a / "adapter_final" / "adapter_model.safetensors")
    b = load_file(out_b / "adapter_final" / "adapter_model.safetensors")
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    # an existing run is never overwritten without --resume
    q = run_script("train_lora.py", "--track", "en", "--out_dir", out_a, "--dry-run", check=False)
    assert q.returncode != 0 and "already holds a finished run" in q.stderr


def rows_of(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def needs_of(out):
    p = out.with_name(out.name + ".needs_fp32.txt")
    return p.read_text(encoding="utf-8").split() if p.exists() else None


def check_schema(rows, split, system="dryrun"):
    for r in rows:
        C.validate_row(r)
        assert set(C.PRED_FIELDS) <= set(r) <= set(C.PRED_FIELDS) | {"sec_per_item"}     # no temporary fields
        assert (r["track"], r["split"], r["source"], r["system"], r["seed"]) == ("en", split, "lora", system, 13)


def test_generate_dry_run(train_run, tmp_path, cfg):
    adapter = train_run[0] / "adapter_final"
    out = tmp_path / "predictions" / "heldout" / "dryrun_en.jsonl"
    common = ["--track", "en", "--split", "heldout", "--adapter", adapter, "--out", out, "--dry-run"]

    # ---- main pass: resumable, schema-valid, degenerate/forced ids listed, never fixed in-process
    run_script("generate.py", *common, "--limit", "2")
    assert len(rows_of(out)) == 2
    p = run_script("generate.py", *common, "--force_fp32", "1")                # limit 4 (dry-run default)
    assert "2 already written, 2 to do" in p.stdout
    rows = rows_of(out)
    held = C.heldout_ids(cfg, "en")[:4]
    assert [r["id"] for r in rows] == held                                      # split order, no duplicates
    check_schema(rows, "heldout")
    assert not any(r["fp32_fallback"] for r in rows)
    assert sum(not C.is_degenerate(r["pred"]) for r in rows) >= 3
    needs = needs_of(out)
    assert needs == [r["id"] for r in rows if r["id"] == held[0] or C.is_degenerate(r["pred"])]
    g = json.loads((out.parent / "dryrun_en.gen_config.json").read_text(encoding="utf-8"))
    assert g["n_rows"] == 4 and g["n_fp32_fallback"] == 0 and g["n_needs_fp32"] == len(needs)
    assert g["forced_fp32_ids"] == [held[0]] and g["fp32_fix"] == []
    for k in ("versions", "args", "sec_per_item_main", "peak_gpu_mem_bytes", "n_split", "adapter_sha256"):
        assert k in g

    before = out.read_bytes()
    p = run_script("generate.py", *common, "--force_fp32", "1")                # finished: nothing to do
    assert "4 already written, 0 to do" in p.stdout and out.read_bytes() == before and needs_of(out) == needs
    with open(out, "ab") as fh:                                                 # torn last line from a crash
        fh.write(b'{"id": "8e12')
    p = run_script("generate.py", *common, "--force_fp32", "1")
    assert "dropping a torn last line" in p.stdout and out.read_bytes() == before

    # a second file of the same adapter (dev), so one --fp32_fix call covers two files
    out_dev = tmp_path / "predictions" / "dev" / "dryrun_en.jsonl"
    run_script("generate.py", "--track", "en", "--split", "dev", "--adapter", adapter, "--out", out_dev,
               "--dry-run", "--limit", "2", "--force_fp32", "1")
    needs_dev = needs_of(out_dev)
    assert needs_dev and needs_dev[0] == C.load_split(cfg, "dev", "en")["id"][0]

    # ---- the fix: wrong adapter refused; then exactly the listed ids regenerated, fp32_fallback=true
    q = run_script("generate.py", "--fp32_fix", "--no-adapter", "--in", out, "--dry-run", check=False)
    assert q.returncode != 0
    p = run_script("generate.py", "--fp32_fix", "--adapter", adapter, "--in", out, out_dev, "--dry-run")
    for f, n0, want_needs, split in ((out, rows, needs, "heldout"), (out_dev, None, needs_dev, "dev")):
        fixed = rows_of(f)
        check_schema(fixed, split)
        assert [r["id"] for r in fixed if r["fp32_fallback"]] == want_needs
        if n0 is not None:                                                      # other rows untouched
            assert [r for r in fixed if not r["fp32_fallback"]] == [r for r in n0 if r["id"] not in want_needs]
        assert needs_of(f) is None                                              # list removed
        g = json.loads(f.with_name(f.stem + ".gen_config.json").read_text(encoding="utf-8"))
        assert g["n_fp32_fallback"] == len(want_needs) and g["n_needs_fp32"] == 0
        (fx,) = g["fp32_fix"]
        assert fx["n"] == len(want_needs) and fx["ids"] == want_needs and fx["sec_per_item"] > 0
    p = run_script("generate.py", "--fp32_fix", "--adapter", adapter, "--in", out, out_dev, "--dry-run")
    assert "nothing to fix" in p.stdout
    # the main pass re-run keeps the fixed rows and does not list them again
    after_fix = out.read_bytes()
    run_script("generate.py", *common, "--force_fp32", "1")
    assert out.read_bytes() == after_fix and needs_of(out) is None
    g = json.loads((out.parent / "dryrun_en.gen_config.json").read_text(encoding="utf-8"))
    assert len(g["fp32_fix"]) == 1 and g["n_fp32_fallback"] == len(needs)


def test_generate_zero_shot_and_naming(tmp_path):
    out = tmp_path / "predictions" / "dev" / "zeroshot_msa.jsonl"
    run_script("generate.py", "--track", "msa", "--split", "dev", "--no-adapter", "--out", out, "--dry-run", "--limit", "1")
    (r,) = rows_of(out)
    assert r["source"] == "zeroshot" and r["system"] == "zeroshot" and r["split"] == "dev"
    bad = tmp_path / "predictions" / "heldout" / "zeroshot_msa.jsonl"                # dir does not match --split
    p = run_script("generate.py", "--track", "msa", "--split", "dev", "--no-adapter", "--out", bad, "--dry-run", check=False)
    assert p.returncode != 0 and "CONTRACT" in p.stderr
