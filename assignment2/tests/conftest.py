"""Shared fixtures. Run from the repo root with the A1 venv:

    python -m pytest assignment2/tests -q -p no:cacheprovider

Needs the local parquets in data/qa/mena and the Qwen2.5-VL-3B processor files (tokenizer,
preprocessor, chat template; downloaded once from the Hub). No model weights are loaded: the
dry-run tests use a tiny random-init model built from the real config.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))

import a2_common as C  # noqa: E402

A1_NOTEBOOK = ROOT / "mmcqa_baseline_b.ipynb"
A1_PROMPT_CELL = 5


def a1_cell5_source():
    nb = json.loads(A1_NOTEBOOK.read_text(encoding="utf-8"))
    return "".join(nb["cells"][A1_PROMPT_CELL]["source"])


def exec_a1_cell5(processor):
    """Execute A1 cell 5 as written, with `processor` standing in for the notebook's processor.
    Returns the cell's namespace (LANG_NAME, SYSTEM, instruction, build_prompt, ...)."""
    import torch

    ns = {"torch": torch, "processor": processor, "os": os,
          "dev": {"arz": {"question": ["placeholder question"]}}}   # used by the cell's last print
    exec(compile(a1_cell5_source(), f"{A1_NOTEBOOK.name}[cell {A1_PROMPT_CELL}]", "exec"), ns)
    return ns


@pytest.fixture(scope="session")
def cfg():
    return C.load_config()


@pytest.fixture(scope="session")
def train_processor(cfg):
    tr = cfg["train"]
    return C.load_processor(cfg, tr["min_pixels"], tr["max_pixels"], padding_side="right")


def run_script(name, *args, check=True):
    env = dict(os.environ, HF_HUB_DISABLE_SYMLINKS_WARNING="1", PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, str(SCRIPTS / name), *map(str, args)], cwd=ROOT, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and p.returncode != 0:
        raise AssertionError(f"{name} {' '.join(map(str, args))} failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
    return p
