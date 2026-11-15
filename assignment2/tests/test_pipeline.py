"""The per-GPU pipeline script fails fast and reports the failing step (runs real bash)."""
import os
import shutil
import subprocess
import sys

import pytest

from kaggle_pipeline import pipeline_script

CANDIDATES = [os.environ.get("MMCQA_BASH"), r"C:\Program Files\Git\bin\bash.exe",
              r"C:\Program Files\Git\usr\bin\bash.exe", "/bin/bash", shutil.which("bash")]


def find_bash():
    for b in CANDIDATES:
        if b and os.path.exists(b):
            try:
                p = subprocess.run([b, "-c", "echo ok; date -Is"], capture_output=True, text=True, timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if p.returncode == 0 and p.stdout.startswith("ok"):
                return b
    return None


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="no working bash")
PY = sys.executable.replace("\\", "/")


def py(code):
    return [PY, "-c", code]


def run(tmp_path, steps):
    logs = {t: (tmp_path / f"{t}.log").as_posix() for t, _, _ in steps}
    p = subprocess.run([BASH, "-c", pipeline_script(steps, logs)], capture_output=True, text=True, timeout=120)
    read = {t: open(f, encoding="utf-8").read() if os.path.exists(f) else "" for t, f in logs.items()}
    return p, read


def test_all_steps_ok(tmp_path):
    steps = [("en", "train", py("print('trained en')")), ("en", "generate-heldout", py("print('gen en')")),
             ("ajp", "train", py("print('trained ajp')"))]
    p, logs = run(tmp_path, steps)
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.split() == ["start", "en", "done", "en", "start", "ajp", "done", "ajp", "PIPELINE", "OK"]
    assert "trained en" in logs["en"] and "gen en" in logs["en"] and "done en" in logs["en"]
    assert "FAILED" not in logs["en"] + logs["ajp"]


def test_fails_fast_on_crash(tmp_path):
    marker = (tmp_path / "should_not_exist").as_posix()
    steps = [("en", "train", py("import sys; print('boom', file=sys.stderr); sys.exit(3)")),
             ("en", "generate-heldout", py(f"open({marker!r}, 'w')")),
             ("ajp", "train", py(f"open({marker!r}, 'w')"))]
    p, logs = run(tmp_path, steps)
    assert p.returncode == 3
    assert "FAILED train en exit 3" in p.stdout and "PIPELINE OK" not in p.stdout and "done en" not in p.stdout
    assert "boom" in logs["en"] and "FAILED train en exit 3" in logs["en"] and "done en" not in logs["en"]
    assert not os.path.exists(marker) and logs["ajp"] == ""


def test_failure_in_a_later_step(tmp_path):
    steps = [("en", "train", py("print('ok')")), ("en", "generate-dev", py("raise SystemExit(2)")),
             ("ajp", "train", py("print('never')"))]
    p, logs = run(tmp_path, steps)
    assert p.returncode == 2 and "FAILED generate-dev en exit 2" in p.stdout
    assert "never" not in logs["ajp"]
