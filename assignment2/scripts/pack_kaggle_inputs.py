"""
pack_kaggle_inputs.py
Builds kaggle_upload/mmcqa-a2-inputs.zip, the private Kaggle Dataset `mmcqa-a2-inputs`
(CONTRACT section 6), for notebooks/mmcqa_a2_kaggle.ipynb. Run from the repo root:

    python assignment2/scripts/pack_kaggle_inputs.py

Contents (paths inside the zip mirror the repo, so a2_common resolves them unchanged)
    data/qa/mena/{train,dev,devtest}_{en,msa,arz,ajp}.parquet   local copies (with metadata columns)
    outputs/flags/quality_flags.csv
    assignment2/config.yaml, assignment2/CONTRACT.md, assignment2/splits/*.txt
    assignment2/scripts/{a2_common,train_lora,generate,kaggle_pipeline,kaggle_summary}.py + their local imports
    fetch_data.py                                                the notebook reads the HF repo id and
                                                                 image archive names from it
    manifest.json                                                sha256 of every file, code hash
No images (the notebook downloads them from Hugging Face).
"""
import ast
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2_common as C  # noqa: E402

ROOT = C.ROOT
OUT = ROOT / "kaggle_upload" / "mmcqa-a2-inputs.zip"
ENTRY_SCRIPTS = ["a2_common.py", "train_lora.py", "generate.py", "kaggle_pipeline.py", "kaggle_summary.py"]


def local_imports(script):
    """Top-level module names imported by `script` that exist as .py files next to it or at ROOT."""
    tree = ast.parse(script.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    found = []
    for n in sorted(names):
        for d in (script.parent, ROOT):
            if (d / f"{n}.py").exists():
                found.append(d / f"{n}.py")
                break
    return found


def script_closure():
    todo = [C.SCRIPTS_DIR / s for s in ENTRY_SCRIPTS]
    seen = []
    while todo:
        s = todo.pop()
        if s in seen:
            continue
        seen.append(s)
        todo += local_imports(s)
    return sorted(seen)


def main():
    cfg = C.load_config()
    files = []
    text_dir = ROOT / cfg["data"]["text_dir"]
    for split in ("train", "dev", "devtest"):
        for t in C.TRACKS:
            files.append(text_dir / f"{split}_{t}.parquet")
    files.append(ROOT / cfg["data"]["quality_flags"])
    files += [C.CONFIG_PATH, ROOT / "assignment2" / "CONTRACT.md"]
    files += sorted((ROOT / cfg["splits"]["dir"]).glob("*.txt"))
    files += script_closure()
    files.append(ROOT / "fetch_data.py")

    missing = [f for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    for f in files:
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".zip"):
            raise SystemExit(f"refusing to pack media: {f}")
    # the local parquets must still hold the metadata columns (never overwritten by fetch_data.py)
    import pyarrow.parquet as pq

    for f in files:
        if f.suffix == ".parquet" and not f.name.startswith("devtest"):
            cols = pq.read_schema(f).names
            assert {"country", "category", "subcategory", "answer"} <= set(cols), f"{f.name}: {cols}"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "code": C.code_hash(), "files": {}}
    tmp = OUT.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in files:
            arc = f.relative_to(ROOT).as_posix()
            data = f.read_bytes()
            manifest["files"][arc] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            zf.writestr(arc, data)
        zf.writestr("manifest.json", json.dumps(manifest, indent=1))
    tmp.replace(OUT)

    print(f"{'bytes':>12}  path")
    for arc, m in manifest["files"].items():
        print(f"{m['bytes']:>12,}  {arc}")
    raw = sum(m["bytes"] for m in manifest["files"].values())
    print(f"\n{len(files)} files + manifest.json, {raw / 1e6:.2f} MB uncompressed")
    print(f"wrote {OUT}  ({OUT.stat().st_size / 1e6:.2f} MB)")
    print("scripts packed:", [p.name for p in script_closure()])


if __name__ == "__main__":
    main()
