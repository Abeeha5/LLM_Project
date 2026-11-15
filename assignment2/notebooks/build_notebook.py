"""Generates mmcqa_a2_kaggle.ipynb (the source of truth for the notebook's cells; edit here, then rerun).

    python assignment2/notebooks/build_notebook.py [out.ipynb]
"""
import ast
import json
import sys
from pathlib import Path

OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent / "mmcqa_a2_kaggle.ipynb")

MD = r'''# MMCultureQA Task 2, Assignment 2: LoRA training + generation (Kaggle, 2x T4)

Track-agnostic. Two pipelines run in parallel, one per GPU (`CUDA_VISIBLE_DEVICES=0` / `1`). Each
pipeline loops over its tracks: `train_lora.py`, then `generate.py` (float16) for every split in `SPLITS`.
After both finish, `generate.py --fp32_fix` regenerates the degenerate answers in float32 across both
GPUs (`CUDA_VISIBLE_DEVICES=0,1`, `device_map="auto"`), one call per track (each track has its own adapter).
All code comes from the private Dataset **mmcqa-a2-inputs** (built by
`assignment2/scripts/pack_kaggle_inputs.py`); rules are in `assignment2/CONTRACT.md`.

**How to run**
1. Session options: Accelerator = **GPU T4 x2**, Internet = **On**. Add the Dataset `mmcqa-a2-inputs`.
   Optional: a Kaggle Secret `HF_TOKEN` (faster, rate-limit-free HF downloads).
2. Set `SMOKE = True` in cell 2 and run all: 128 items, 8 optimizer steps, 16 held-out answers per track,
   and 1 answer per track forced through the float32 fix (so the 2-GPU float32 path runs).
   Read the summary (cell 7), including the projected full-run time.
3. Set `SMOKE = False`, then **Save Version -> Save & Run All (Commit)**. Download `a2_outputs.zip`
   from the Output tab.

Outputs: `/kaggle/working/runs` (adapter_final + the last checkpoint per track),
`/kaggle/working/outputs` (predictions in the CONTRACT layout + run records), `/kaggle/working/logs`.
The data never goes into `/kaggle/working` (it stays in `/kaggle/input` / `/tmp`). Scoring is not done here.
'''

CELL1 = r'''# 1. Packages. transformers as in A1 Baseline B (5.16.1); peft / accelerate / bitsandbytes pinned.
#    torch and torchvision are Kaggle's own and are NOT reinstalled (checked below).
import importlib.metadata as md
import subprocess, sys

torch_before = md.version("torch")
PINS = ["transformers==5.16.1", "peft==0.21.2", "accelerate==1.15.0", "bitsandbytes==0.50.2"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=True)
assert md.version("torch") == torch_before, f"pip changed torch {torch_before} -> {md.version('torch')}"
# Kaggle ships torchao 0.10.0, which peft 0.21.2 rejects inside get_peft_model ("only versions above
# 0.16.0 supported"). We do not use torchao, so it is removed.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=True)
import importlib.util
assert importlib.util.find_spec("torchao") is None, "torchao is still importable"
try:
    md.version("torchao")
    raise AssertionError("torchao is still installed")
except md.PackageNotFoundError:
    print("torchao removed")

for pkg in ["torch", "torchvision", "transformers", "peft", "accelerate", "bitsandbytes",
            "huggingface_hub", "tokenizers", "safetensors", "numpy", "pandas", "pyarrow", "PyYAML", "pillow"]:
    try:
        print(f"{pkg:16s} {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"{pkg:16s} (not installed)")
import torch
print("python", sys.version.split()[0], "| CUDA", torch.version.cuda, "| GPUs", torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count() >= 1, "No GPU. Set Accelerator = GPU T4 x2."
subprocess.run(["nvidia-smi"])
'''

CELL2 = r'''# 2. Settings (the only cell to edit)
TRACKS_GPU0 = ["en", "msa"]       # pipeline on GPU 0, run in this order
TRACKS_GPU1 = ["arz", "ajp"]      # pipeline on GPU 1
N = None                          # training subset size per track; None = full pool (9,500; 9,476 for msa)
EPOCHS = 1
SPLITS = ["heldout", "dev"]       # prediction splits after training
DO_DEVTEST = False                # True: also predict devtest (leaderboard submission only)
SMOKE = False                     # True: n=128, max_steps=8, 16 heldout items, 1 item forced through the fp32 fix
QLORA = False                     # True: 4-bit nf4 base (bitsandbytes)
SYSTEM = None                     # run name; None = lora_r{r}[_n{N}][_qlora][_smoke]
TIME_BUDGET_MIN = 170             # per training call: stop, save adapter_final, status truncated_time_budget; None = no limit

if SMOKE:
    N_RUN, MAX_STEPS, GEN_SPLITS, LIMIT, FORCE_FP32 = 128, 8, ["heldout"], 16, 1
else:
    N_RUN, MAX_STEPS, LIMIT, FORCE_FP32 = N, None, None, 0
    GEN_SPLITS = list(SPLITS) + (["devtest"] if DO_DEVTEST and "devtest" not in SPLITS else [])
ALL_TRACKS = TRACKS_GPU0 + TRACKS_GPU1
assert len(set(ALL_TRACKS)) == len(ALL_TRACKS), "a track is listed on both GPUs"
assert set(GEN_SPLITS) <= {"heldout", "dev", "devtest"}
print("tracks", TRACKS_GPU0, "|", TRACKS_GPU1, "| n", N_RUN, "| epochs", EPOCHS, "| max_steps", MAX_STEPS,
      "| splits", GEN_SPLITS, "| limit", LIMIT, "| qlora", QLORA, "| time budget (min)", TIME_BUDGET_MIN)
'''

CELL3 = r'''# 3. Inputs: find the Dataset (the mount path varies), unzip if needed, copy the code to /kaggle/working/code.
#    Data stays where it is (MMCQA_DATA_ROOT), so it is never saved as notebook output.
import glob, json, os, shutil, zipfile
from pathlib import Path

def find_config(base):
    return [p for p in glob.glob(f"{base}/**/config.yaml", recursive=True) if Path(p).parent.name == "assignment2"]

hits = find_config("/kaggle/input")
if not hits:
    zips = glob.glob("/kaggle/input/**/mmcqa-a2-inputs*.zip", recursive=True) or glob.glob("/kaggle/input/**/*.zip", recursive=True)
    assert zips, "Dataset mmcqa-a2-inputs not found under /kaggle/input (Add Input -> Your Datasets)"
    with zipfile.ZipFile(zips[0]) as zf:
        zf.extractall("/tmp/mmcqa_inputs")
    hits = find_config("/tmp/mmcqa_inputs")
assert len(hits) == 1, f"expected one assignment2/config.yaml, found {hits}"
INPUT_ROOT = Path(hits[0]).parents[1]

CODE = Path("/kaggle/working/code")
shutil.rmtree(CODE, ignore_errors=True)
shutil.copytree(INPUT_ROOT / "assignment2", CODE / "assignment2")      # scripts, config, splits, CONTRACT
shutil.copy(INPUT_ROOT / "fetch_data.py", CODE / "fetch_data.py")
if (INPUT_ROOT / "manifest.json").exists():
    shutil.copy(INPUT_ROOT / "manifest.json", CODE / "manifest.json")
    print("dataset manifest created", json.loads((INPUT_ROOT / "manifest.json").read_text())["created"])

IMG_ROOT = Path("/tmp/mmcqa")
os.environ["MMCQA_ROOT"] = str(CODE)
os.environ["MMCQA_DATA_ROOT"] = str(INPUT_ROOT)
os.environ["MMCQA_IMAGE_ROOT"] = str(IMG_ROOT)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
SCRIPTS = CODE / "assignment2" / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(CODE))
import a2_common as C
cfg = C.load_config()
print("input root", INPUT_ROOT)
print("code      ", sorted(p.name for p in SCRIPTS.glob("*.py")))
for f in sorted((INPUT_ROOT / cfg["data"]["text_dir"]).glob("*.parquet")):
    print(f"  {f.name:24s} {f.stat().st_size / 1e6:6.2f} MB")
'''

CELL4 = r'''# 4. Images from Hugging Face into /tmp/mmcqa (repo id and archive names from fetch_data.py).
import re
import fetch_data
from huggingface_hub import hf_hub_download, list_repo_files

token = None
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("HF_TOKEN")
    os.environ["HF_TOKEN"] = token          # the train/generate subprocesses download the model with it
    print("HF_TOKEN from Kaggle Secrets")
except Exception as e:
    print("no HF_TOKEN secret, anonymous downloads:", type(e).__name__)

REPO, REGION = fetch_data.REPO, fetch_data.REGION
src = Path(fetch_data.__file__).read_text(encoding="utf-8")
pattern = re.search(r'f"(archives/images_\{REGION\}_\{split\}\.zip)"', src).group(1)
need = list(dict.fromkeys(["train"] + [s for s in GEN_SPLITS if s != "heldout"]))   # heldout images are train images
archives = {s: pattern.format(REGION=REGION, split=s) for s in need}
for s, name in archives.items():          # same names as config.yaml data.image_archives
    assert cfg["data"]["image_archives"][s] == name, (s, name)
repo_files = set(list_repo_files(REPO, repo_type="dataset", token=token))
absent = [n for n in archives.values() if n not in repo_files]
assert not absent, f"not in {REPO}: {absent}"

IMG_ROOT.mkdir(parents=True, exist_ok=True)
for s, name in archives.items():
    marker = IMG_ROOT / f".extracted_{s}"
    if marker.exists():
        print(s, "already extracted")
        continue
    z = hf_hub_download(REPO, name, repo_type="dataset", token=token, cache_dir="/tmp/hf_cache")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(IMG_ROOT)
    os.remove(os.path.realpath(z))         # free /tmp disk; the images are extracted
    marker.touch()
    print(s, name, "extracted")

for s in ["train"] + GEN_SPLITS:
    counts = {}
    for t in ALL_TRACKS:
        df = C.load_split(cfg, s, t)
        miss = C.missing_images(cfg, df)
        assert not miss, f"{s}/{t}: {len(miss)} images missing, e.g. {miss[:3]}"
        counts[t] = len(df)
    print(f"{s:8s} all images present | " + "  ".join(f"{t}: {n}" for t, n in counts.items()))
print("image files:", sum(1 for _ in (IMG_ROOT / "images").iterdir()))
'''

CELL5 = r'''# 5. Train + generate: two pipelines in parallel, one per GPU. Re-running resumes (train --resume,
#    generate skips ids already written). Logs: /kaggle/working/logs/<track>.log, pipeline_gpu<g>.log
#    Each pipeline stops at its first failing step (FAILED <step> <track> exit <code>); the other
#    pipeline runs to completion, then this cell raises.
import subprocess, time
from kaggle_pipeline import pipeline_script

R = cfg["lora"]["r"]
SYS = SYSTEM or (f"lora_r{R}" + (f"_n{N_RUN}" if N_RUN else "") + ("_qlora" if QLORA else "") + ("_smoke" if SMOKE else ""))
WORK = Path("/kaggle/working")
RUNS, OUTS, LOGS = WORK / "runs", WORK / "outputs", WORK / "logs"
for d in (RUNS, OUTS, LOGS):
    d.mkdir(parents=True, exist_ok=True)
PY = sys.executable

def pred_path(split, t):
    return OUTS / "predictions" / split / f"{SYS}_{t}.jsonl"           # CONTRACT: predictions/{split}/{system}_{track}.jsonl

def run_dir(t):
    return RUNS / f"{SYS}_{t}"

def require(path, what, t):
    """Raise a clear error instead of silently skipping a missing output."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{what} missing for track {t}: {path} (did its pipeline fail? see {LOGS / (t + '.log')})")
    return Path(path)

def track_steps(t):
    """[(track, step name, argv)] for one track: train, then one generate per split."""
    tr = [PY, "-u", SCRIPTS / "train_lora.py", "--track", t, "--out_dir", run_dir(t), "--epochs", EPOCHS,
          "--resume", "--keep_last_ckpts", 1]
    if N_RUN:
        tr += ["--n", N_RUN]
    if MAX_STEPS:
        tr += ["--max_steps", MAX_STEPS]
    if QLORA:
        tr += ["--qlora"]
    if TIME_BUDGET_MIN:
        tr += ["--time_budget_min", TIME_BUDGET_MIN]
    steps = [(t, "train", tr)]
    for sp in GEN_SPLITS:
        g = [PY, "-u", SCRIPTS / "generate.py", "--track", t, "--split", sp,
             "--adapter", run_dir(t) / "adapter_final", "--out", pred_path(sp, t)]
        if LIMIT:
            g += ["--limit", LIMIT]
        if FORCE_FP32:
            g += ["--force_fp32", FORCE_FP32]
        steps.append((t, f"generate-{sp}", g))
    return [(tt, name, [str(a) for a in argv]) for tt, name, argv in steps]

def tail(path, n=3):
    if not path.exists():
        return ["(no log yet)"]
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    return [l for l in text.splitlines() if l.strip()][-n:]

print("system", SYS)
for t in TRACKS_GPU0[:1] + TRACKS_GPU1[:1]:
    for _, name, argv in track_steps(t):
        print(f"  {name:18s}", " ".join(argv[2:]))
procs, t_start = {}, time.time()
for gpu, tracks in ((0, TRACKS_GPU0), (1, TRACKS_GPU1)):
    if tracks:
        steps = [s for t in tracks for s in track_steps(t)]
        script = pipeline_script(steps, {t: LOGS / f"{t}.log" for t in tracks})
        (LOGS / f"pipeline_gpu{gpu}.sh").write_text(script, encoding="utf-8")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        plog = open(LOGS / f"pipeline_gpu{gpu}.log", "a", encoding="utf-8")
        procs[gpu] = (tracks, subprocess.Popen(["bash", str(LOGS / f"pipeline_gpu{gpu}.sh")], env=env,
                                               stdout=plog, stderr=subprocess.STDOUT), plog)

while True:
    running = [g for g, (_, p, _) in procs.items() if p.poll() is None]
    print(f"--- {(time.time() - t_start) / 60:6.1f} min, running on GPU {running}")
    for g, (tracks, p, _) in procs.items():
        state = "running" if p.poll() is None else f"exited {p.returncode}"
        print(f"  [gpu{g}] {state}: " + " | ".join(tail(LOGS / f"pipeline_gpu{g}.log", 3)))
        for t in tracks:
            for line in tail(LOGS / f"{t}.log"):
                print(f"  [gpu{g} {t}] {line[:200]}")
    if not running:
        break
    time.sleep(60)

for _, (_, _, plog) in procs.items():
    plog.close()
codes = {g: p.returncode for g, (_, p, _) in procs.items()}
print("exit codes", codes, f"| wall {(time.time() - t_start) / 3600:.2f} h")
failed = {}
for g, c in codes.items():
    if c != 0:
        lines = [l for l in tail(LOGS / f"pipeline_gpu{g}.log", 50) if l.startswith("FAILED")]
        failed[g] = lines[-1] if lines else f"exit {c} (no FAILED line; see pipeline_gpu{g}.log)"
if failed:
    raise RuntimeError("pipeline failed: " + "; ".join(f"GPU {g}: {m}" for g, m in failed.items()) + f" (logs in {LOGS})")
'''

CELL6 = r'''# 6. float32 fix: regenerate the ids listed in <file>.needs_fp32.txt, base float32 + adapter,
#    device_map="auto" over BOTH GPUs, batch size 1. One call per track (each track has its own adapter).
def needs_count(f):
    p = f.with_name(f.name + ".needs_fp32.txt")
    return sum(1 for l in open(p, encoding="utf-8") if l.strip()) if p.exists() else 0

env2 = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", PYTHONUNBUFFERED="1")
t_fix = time.time()
for t in ALL_TRACKS:
    require(run_dir(t) / "adapter_final" / "adapter_model.safetensors", "adapter", t)
    files = [require(pred_path(sp, t), f"{sp} prediction file", t) for sp in GEN_SPLITS]
    n = sum(needs_count(f) for f in files)
    print(f"{t}: {n} answers listed for the float32 fix", {f.parent.name: needs_count(f) for f in files})
    if not n:
        continue
    cmd = [PY, "-u", str(SCRIPTS / "generate.py"), "--fp32_fix", "--adapter", str(RUNS / f"{SYS}_{t}" / "adapter_final"),
           "--in", *map(str, files)]
    log = LOGS / f"{t}_fp32.log"
    with open(log, "a", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, env=env2, stdout=fh, stderr=subprocess.STDOUT).returncode
    for line in tail(log, 4):
        print("   ", line[:200])
    if rc != 0:
        raise RuntimeError(f"fp32 fix failed for {t} (exit {rc}); see {log}")
left = {str(f): needs_count(f) for t in ALL_TRACKS for f in (pred_path(sp, t) for sp in GEN_SPLITS) if needs_count(f)}
assert not left, f"needs_fp32 lists left after the fix: {left}"
print(f"fp32 fix done in {(time.time() - t_fix) / 60:.1f} min")
'''

CELL7 = r'''# 7. Summary per track (training, generation, float32 fix, language check), sample answers, then
#    zip /kaggle/working/outputs -> a2_outputs.zip. Missing fields show as None; missing files are
#    listed and raised AFTER the zip is written, so whatever exists can still be downloaded.
import pandas as pd
from kaggle_summary import summarize

res = summarize(cfg, C, RUNS, OUTS, SYS, ALL_TRACKS, GEN_SPLITS, LIMIT)
summary, lang = res["table"], res["language"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
print(summary.to_string(index=False) if len(summary) else "(no rows)")

print("\nLanguage check (msa/arz/ajp: share with Arabic script; en: share Latin-only)")
if len(lang):
    for t in ALL_TRACKS:
        for _, r in lang[lang.track == t].iterrows():
            print(f"  {t:4s} {r['split']:8s} n={r['n']:5d}  {r['check']:11s} {r['share_ok']:.1%}"
                  f"   (arabic {r['share_arabic']:.1%}, latin-only {r['share_latin_only']:.1%}, empty {r['empty']})")
else:
    print("  (no predictions)")
print()
print(res["samples"])

if SMOKE and len(summary):
    for t in ALL_TRACKS:
        rows_t = summary[summary.track == t]
        rc = json.loads((run_dir(t) / "run_config.json").read_text(encoding="utf-8")) if (run_dir(t) / "run_config.json").exists() else {}
        sps, eff = rc.get("sec_per_step_mean"), rc.get("effective_batch")
        gsi = rows_t["gen_s/item"].dropna().mean() if len(rows_t) else None
        if not (sps and eff):
            print(f"projected full run {t}: not available (missing sec/step or effective batch)")
            continue
        n_full = N or len(C.train_pool_ids(cfg, t))
        steps = -(-n_full * EPOCHS // eff)
        gen = sum(len(C.load_split(cfg, s, t)) for s in SPLITS + (["devtest"] if DO_DEVTEST and "devtest" not in SPLITS else []))
        line = f"projected full run {t}: {steps} steps x {sps} s = {steps * sps / 60:.0f} min train"
        if TIME_BUDGET_MIN:
            line += f" (budget {TIME_BUDGET_MIN} min -> about {min(steps, int(TIME_BUDGET_MIN * 60 / sps))} steps)"
        if gsi == gsi and gsi is not None:
            line += f" + {gen} items x {gsi:.2f} s = {gen * gsi / 60:.0f} min generation"
        print(line)

# run records (small files) into outputs/, then zip outputs/
for run in sorted(RUNS.glob(f"{SYS}_*")):
    dst = OUTS / "runs_meta" / run.name
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("run_config.json", "train_log.csv", "skipped_items.csv", "adapted_modules.txt", "train_ids.txt"):
        if (run / name).exists():
            shutil.copy(run / name, dst / name)
if LOGS.exists():
    shutil.copytree(LOGS, OUTS / "logs", dirs_exist_ok=True)
summary.to_csv(OUTS / f"summary_{SYS}.csv", index=False)
lang.to_csv(OUTS / f"language_{SYS}.csv", index=False)
archive = shutil.make_archive(str(WORK / "a2_outputs"), "zip", OUTS)
print("wrote", archive, f"{os.path.getsize(archive) / 1e6:.1f} MB")
for run in sorted(RUNS.glob(f"{SYS}_*")):
    print(run.name, sorted(p.name for p in run.iterdir() if p.is_dir()))

if res["problems"]:
    raise RuntimeError("summary found problems:\n  " + "\n  ".join(res["problems"]))
print("summary OK")
'''


def code(src):
    ast.parse(src)          # every cell must at least be valid Python
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


nb = {
    "cells": [{"cell_type": "markdown", "metadata": {}, "source": MD.strip("\n").splitlines(keepends=True)}]
    + [code(c) for c in (CELL1, CELL2, CELL3, CELL4, CELL5, CELL6, CELL7)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(nb, fh, indent=1, ensure_ascii=False)
    fh.write("\n")
print("wrote", OUT)
