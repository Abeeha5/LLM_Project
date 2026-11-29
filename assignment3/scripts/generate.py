"""
generate.py
Greedy answers from Qwen2.5-VL-3B + a LoRA adapter (or the frozen base with --no-adapter), one
track and split per call, written in the CONTRACT prediction-file schema.

Main pass (float16, one GPU)
    python assignment2/scripts/generate.py --track arz --split heldout \
        --adapter runs/lora_r16_arz/adapter_final --out assignment2/predictions/heldout/lora_r16_arz.jsonl
    python assignment2/scripts/generate.py --track arz --split dev --no-adapter \
        --out assignment2/predictions/dev/zeroshot_arz.jsonl

float32 fix (after the main passes; base float32 + the same adapter, device_map="auto" over all
visible GPUs, batch size 1; one call per adapter, any number of that adapter's files)
    CUDA_VISIBLE_DEVICES=0,1 python assignment2/scripts/generate.py --fp32_fix \
        --adapter runs/lora_r16_arz/adapter_final \
        --in assignment2/predictions/heldout/lora_r16_arz.jsonl assignment2/predictions/dev/lora_r16_arz.jsonl

CPU dry runs (tiny random model): add --dry-run to either form.

Decoding as A1 Baseline B: greedy (do_sample=False), max_new_tokens per track from config, left
padding, batch size and inference pixels (256..768 * 28 * 28) from config, the same prompt
(a2_common.build_messages), output decoded with skip_special_tokens and stripped.

Output path: .../{split}/{system}_{track}.jsonl (CONTRACT); `system` is read from the file name.
source is "lora" with an adapter, "zeroshot" with --no-adapter.

Degenerate answers (a2_common.is_degenerate). The main pass writes every row with
fp32_fallback=false and lists the ids whose answer is degenerate in <out>.needs_fp32.txt (rebuilt
from the rows at the end of every main pass; removed when empty). --force_fp32 K also lists the
first K ids (smoke tests, to exercise the fix on a GPU). --fp32_fix regenerates exactly those ids,
rewrites the file atomically with fp32_fallback=true for them, empties the list, and records count
and time in the gen_config. No temporary field ever goes into a prediction row.

Resumable. Main pass: append mode, ids already written are skipped, every batch is flushed, a torn
last line from a crash is dropped. Fix: the file and the list are rewritten after every item.
Records: <system>_<track>.gen_config.json next to the output.
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2_common as C  # noqa: E402

DRY_DEFAULTS = {"limit": 4, "max_new_tokens": 8}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fp32_fix", action="store_true", help="float32 regeneration of the listed degenerate ids")
    ap.add_argument("--in", dest="inp", nargs="+", default=None, help="--fp32_fix: prediction files of one adapter")
    ap.add_argument("--track", choices=C.TRACKS)
    ap.add_argument("--split", choices=C.PRED_SPLITS)
    ap.add_argument("--out", help=".../{split}/{system}_{track}.jsonl")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--adapter", help="LoRA adapter directory (adapter_final or a ckpt-*)")
    g.add_argument("--no-adapter", dest="no_adapter", action="store_true", help="frozen base (zero-shot)")
    ap.add_argument("--merge", action="store_true", help="merge the LoRA into the base for speed")
    ap.add_argument("--system", default=None, help="optional; must match the name in --out")
    ap.add_argument("--batch_size", type=int, default=None, help="default: config inference.batch_size")
    ap.add_argument("--limit", type=int, default=None, help="only the first N ids of the split (smoke runs)")
    ap.add_argument("--force_fp32", type=int, default=0,
                    help="also list the first K ids for the float32 fix (smoke tests of the fix path)")
    ap.add_argument("--max_new_tokens", type=int, default=None, help="override (dry-run); default from config")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--exemplars", default=None, help="A3: exemplars_{track}.json (retrieval-augmented prompt)")
    ap.add_argument("--n_exemplars", type=int, default=2)
    ap.add_argument("--num_beams", type=int, default=1, help="A3: beam search width (1 = greedy, as A2)")
    ap.add_argument("--seed", type=int, default=None, help="A3: seed recorded in the rows (the adapter's training seed)")
    args = ap.parse_args(argv)
    if args.fp32_fix:
        if not args.inp:
            ap.error("--fp32_fix needs --in <prediction files>")
        if args.out or args.track or args.split or args.limit or args.force_fp32:
            ap.error("--fp32_fix takes --in (track, split and system come from the file names)")
    else:
        if args.inp:
            ap.error("--in is for --fp32_fix")
        if not (args.track and args.split and args.out):
            ap.error("--track, --split and --out are required")
    if args.dry_run:
        for k, v in DRY_DEFAULTS.items():
            if getattr(args, k) is None and not (args.fp32_fix and k == "limit"):
                setattr(args, k, v)
    elif args.max_new_tokens is not None:
        ap.error("--max_new_tokens is for --dry-run only")
    return args


# ----------------------------------------------------------------------------------------------
# files
# ----------------------------------------------------------------------------------------------
def parse_pred_path(path):
    """(split, system, track) from .../{split}/{system}_{track}.jsonl."""
    path = Path(path)
    split = path.parent.name
    if split not in C.PRED_SPLITS or path.suffix != ".jsonl" or "_" not in path.stem:
        raise SystemExit(f"not a CONTRACT prediction path .../{{split}}/{{system}}_{{track}}.jsonl: {path}")
    system, track = path.stem.rsplit("_", 1)
    if track not in C.TRACKS or not system:
        raise SystemExit(f"not a CONTRACT prediction path .../{{split}}/{{system}}_{{track}}.jsonl: {path}")
    return split, system, track


def system_from_out(out, split, track, system_arg):
    if out.parent.name != split:
        raise SystemExit(f"--out must be .../{split}/<system>_{track}.jsonl (CONTRACT), got {out}")
    p_split, system, p_track = parse_pred_path(out)
    if p_track != track:
        raise SystemExit(f"--out file name must be <system>_{track}.jsonl, got {out.name}")
    if system_arg is not None and system_arg != system:
        raise SystemExit(f"--system {system_arg} does not match the file name ({system})")
    return system


def needs_path(out):
    return Path(out).with_name(Path(out).name + ".needs_fp32.txt")


def gen_config_path(out):
    out = Path(out)
    return out.with_name(out.stem + ".gen_config.json")


def read_rows(path):
    """Rows already written. A torn last line (crash mid-write) is cut off the file."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    rows, good_bytes = [], 0
    for k, line in enumerate(lines):
        if not line.strip():
            good_bytes += len(line) + 1
            continue
        try:
            rows.append(json.loads(line.decode("utf-8")))
            good_bytes += len(line) + 1
        except (json.JSONDecodeError, UnicodeDecodeError):
            if k == len(lines) - 1:
                print(f"dropping a torn last line in {path.name}")
                with open(path, "r+b") as fh:
                    fh.truncate(min(good_bytes, len(raw)))
                break
            raise SystemExit(f"{path}: line {k + 1} is not valid JSON")
    return rows


def write_rows(path, rows):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_needs(out, ids):
    p = needs_path(out)
    if ids:
        tmp = Path(str(p) + ".tmp")
        tmp.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
        os.replace(tmp, p)
    else:
        p.unlink(missing_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------
# model + decoding
# ----------------------------------------------------------------------------------------------
def build_model(cfg, args, dtype, device_map):
    """base (+ adapter, optionally merged), eval mode. device_map: a dict, "auto", or "cpu" (dry-run)."""
    if args.dry_run:
        base = C.tiny_model(cfg, seed=int(cfg["seed"])).to("cpu")
    else:
        kw = {}
        if device_map == "auto":
            import torch

            # all visible GPUs, no CPU/disk offload: float32 must fit on the GPUs or fail loudly
            kw["max_memory"] = {i: f"{int(torch.cuda.get_device_properties(i).total_memory * 0.9 / 2**30)}GiB"
                                for i in range(torch.cuda.device_count())}
        from transformers import Qwen2_5_VLForConditionalGeneration

        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg["model"]["id"], dtype=dtype, device_map=device_map,
            attn_implementation=cfg["model"].get("attn_implementation", "sdpa"), **kw)
    model = base
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(base, str(args.adapter))
        if args.merge:
            model = model.merge_and_unload()
    return model.eval(), base


def run_batch(cfg, args, processor, model, device, track, max_new, sub):
    import torch

    imgs = [C.load_image(cfg, p, i, dummy=args.dry_run) for p, i in zip(sub["image"], sub["id"])]
    texts = [C.prompt_text(processor, C.build_messages(im, q, track, exemplars=C.exemplars_for(i)))
             for im, q, i in zip(imgs, sub["question"], sub["id"])]
    inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(device)
    kw = {}
    if args.dry_run:
        # the random tiny model collapses to special tokens or one repeated "\n" (which the
        # degenerate check rightly flags); force distinct ordinary tokens so the dry-run also
        # exercises the normal path. Never used outside --dry-run.
        kw["suppress_tokens"] = list(range(151643, 151936))
        kw["no_repeat_ngram_size"] = 1
    with torch.inference_mode():
        if getattr(args, "num_beams", 1) > 1:
            kw["num_beams"] = args.num_beams
        gen = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, **kw)
    gen = gen[:, inputs["input_ids"].shape[1]:]
    return [s.strip() for s in processor.batch_decode(gen, skip_special_tokens=True)]


def check_rows(rows, out, system, track, split, source, allowed_ids):
    for r in rows:
        C.validate_row(r)
        if (r["system"], r["track"], r["split"], r["source"]) != (system, track, split, source):
            raise SystemExit(f"{out} holds rows of another run: {r['system']}/{r['track']}/{r['split']}/{r['source']}")
        if r["id"] not in allowed_ids:
            raise SystemExit(f"{out} holds id {r['id'][:12]} that is not in this split (or beyond --limit)")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{out} has duplicate ids")


def adapter_info(args):
    if not args.adapter:
        return None, None
    a = Path(args.adapter)
    if not (a / "adapter_model.safetensors").exists():
        raise SystemExit(f"no adapter_model.safetensors in {a}")
    return str(a), sha256_file(a / "adapter_model.safetensors")


# ----------------------------------------------------------------------------------------------
# main pass
# ----------------------------------------------------------------------------------------------
def main_pass(args, cfg):
    import torch

    t_start = time.time()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    system = system_from_out(out, args.split, args.track, args.system)
    source = "zeroshot" if args.no_adapter else "lora"
    seed = int(args.seed if args.seed is not None else cfg["seed"])
    C.seed_everything(seed)
    inf = cfg["inference"]
    if inf.get("decoding") != "greedy":
        raise SystemExit("only greedy decoding is implemented")
    max_new = int(args.max_new_tokens or inf["max_new_tokens"][args.track])
    bs = int(args.batch_size or inf["batch_size"])
    min_px, max_px = int(inf["min_pixels"]), int(inf["max_pixels"])
    adapter, adapter_sha = adapter_info(args)

    df = C.load_split(cfg, args.split, args.track)[["id", "image", "question"]]
    n_split = len(df)
    if args.limit is not None:
        df = df.head(args.limit)
    want = list(df["id"])
    pos = {i: k for k, i in enumerate(want)}
    if not args.dry_run:
        miss = C.missing_images(cfg, df)
        if miss:
            raise SystemExit(f"{len(miss)} images missing under {C.image_root(cfg)}, e.g. {miss[:3]}")

    rows = read_rows(out)
    check_rows(rows, out, system, args.track, args.split, source, pos)
    done = {r["id"] for r in rows}
    todo = df[~df["id"].isin(done)].reset_index(drop=True)
    print(f"[{args.track}/{args.split}] {system}: {len(want)} ids, {len(done)} already written, {len(todo)} to do")

    on_gpu = torch.cuda.is_available() and not args.dry_run
    if not on_gpu and not args.dry_run and len(todo):
        raise SystemExit("no GPU; use --dry-run for a CPU check")
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    t_main, n_main = 0.0, 0
    if len(todo):
        processor = C.load_processor(cfg, min_px, max_px, padding_side="left")
        device = torch.device("cuda", 0) if on_gpu else torch.device("cpu")
        model, _ = build_model(cfg, args, torch.float32 if args.dry_run else torch.float16,
                               "cpu" if args.dry_run else {"": 0})
        with open(out, "a", encoding="utf-8") as fh:
            for s in range(0, len(todo), bs):
                sub = todo.iloc[s:s + bs]
                tb = time.perf_counter()
                preds = run_batch(cfg, args, processor, model, device, args.track, max_new, sub)
                dt = (time.perf_counter() - tb) / len(sub)
                t_main += dt * len(sub)
                n_main += len(sub)
                for i, p in zip(sub["id"], preds):
                    row = {"id": i, "track": args.track, "pred": p, "source": source, "system": system,
                           "seed": seed, "fp32_fallback": False, "split": args.split, "sec_per_item": round(dt, 3)}
                    C.validate_row(row)
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"  {min(s + bs, len(todo))}/{len(todo)}  {dt:.2f} s/item", flush=True)
        del model
        gc.collect()
        if on_gpu:
            torch.cuda.empty_cache()

    # checks, the needs-fp32 list (rebuilt from the rows), record
    rows = read_rows(out)
    check_rows(rows, out, system, args.track, args.split, source, pos)
    assert {r["id"] for r in rows} == set(want), "coverage: file ids differ from the split ids"
    ordered = sorted(rows, key=lambda r: pos[r["id"]])
    if ordered != rows:                                     # keep the file in split order
        rows = ordered
        write_rows(out, rows)
    forced = set(want[:args.force_fp32])
    degenerate = [r["id"] for r in rows if not r["fp32_fallback"] and C.is_degenerate(r["pred"])]
    needs = [r["id"] for r in rows if not r["fp32_fallback"] and (r["id"] in forced or C.is_degenerate(r["pred"]))]
    write_needs(out, needs)

    gp = gen_config_path(out)
    old = json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else {}
    prev = old.get("previous_runs", [])
    if old:
        prev = prev + [{k: old.get(k) for k in ("finished_at", "n_new_items", "sec_per_item_main")}]
    gcfg = {
        "system": system, "source": source, "track": args.track, "split": args.split, "seed": seed,
        "args": vars(args), "model_id": cfg["model"]["id"], "adapter": adapter, "adapter_sha256": adapter_sha,
        "merged": bool(args.merge and adapter), "dtype_main": "float32 (dry-run)" if args.dry_run else "float16",
        "decoding": "greedy, do_sample=False" if args.num_beams == 1 else f"beam search, num_beams={args.num_beams}, do_sample=False",
        "exemplars": {"file": args.exemplars, "k": args.n_exemplars} if args.exemplars else None,
        "max_new_tokens": max_new, "batch_size": bs,
        "min_pixels": min_px, "max_pixels": max_px, "padding_side": "left",
        "system_prompt": C.SYSTEM, "instruction": C.instruction(args.track),
        "n_split": n_split, "limit": args.limit, "n_rows": len(rows), "complete": len(rows) == n_split,
        "n_new_items": n_main, "sec_per_item_main": round(t_main / n_main, 4) if n_main else old.get("sec_per_item_main"),
        "n_degenerate_fp16": len(degenerate), "forced_fp32_ids": sorted(forced & set(needs)),
        "n_needs_fp32": len(needs), "needs_fp32_file": needs_path(out).name if needs else None,
        "n_fp32_fallback": sum(r["fp32_fallback"] for r in rows),
        "fp32_fix": old.get("fp32_fix", []),
        "peak_gpu_mem_bytes": torch.cuda.max_memory_allocated() if on_gpu else old.get("peak_gpu_mem_bytes"),
        "wall_time_sec": round(time.time() - t_start, 1), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "code": C.code_hash(), "versions": C.versions(), "previous_runs": prev,
    }
    C.write_json(gp, gcfg)
    print(f"wrote {out} ({len(rows)} rows); {len(needs)} ids need the float32 fix"
          + (f" -> {needs_path(out).name}" if needs else ""))
    return 0


# ----------------------------------------------------------------------------------------------
# float32 fix
# ----------------------------------------------------------------------------------------------
def fp32_fix(args, cfg):
    import torch

    t_start = time.time()
    source = "zeroshot" if args.no_adapter else "lora"
    adapter, adapter_sha = adapter_info(args)
    jobs = []
    for f in args.inp:
        f = Path(f)
        split, system, track = parse_pred_path(f)
        rows = read_rows(f)
        if not rows:
            raise SystemExit(f"{f}: no rows (run the main pass first)")
        df = C.load_split(cfg, split, track)[["id", "image", "question"]].set_index("id")
        check_rows(rows, f, system, track, split, source, set(df.index))
        gp = gen_config_path(f)
        gcfg = json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else {}
        if gcfg.get("adapter_sha256") != adapter_sha:
            raise SystemExit(f"{f} was generated with another adapter (sha256 differs); one call per adapter")
        np_ = needs_path(f)
        ids = C.read_ids(np_) if np_.exists() else []
        by_id = {r["id"]: r for r in rows}
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise SystemExit(f"{np_.name}: ids not in {f.name}: {unknown[:3]}")
        ids = [i for i in ids if not by_id[i]["fp32_fallback"]]    # already fixed by an interrupted run
        jobs.append({"file": f, "split": split, "system": system, "track": track, "rows": rows, "by_id": by_id,
                     "df": df, "ids": ids, "gcfg": gcfg})
        print(f"{f.name} ({split}): {len(ids)} ids to regenerate in float32")
    total = sum(len(j["ids"]) for j in jobs)
    for j in jobs:
        if not j["ids"]:
            write_needs(j["file"], [])
    if not total:
        print("nothing to fix")
        return 0

    if args.dry_run:
        device_map, device = "cpu", torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise SystemExit("--fp32_fix needs GPUs (CPU only with --dry-run)")
        device_map = "auto"
        torch.cuda.reset_peak_memory_stats()
    inf = cfg["inference"]
    processor = C.load_processor(cfg, int(inf["min_pixels"]), int(inf["max_pixels"]), padding_side="left")
    t_load = time.perf_counter()
    model, base = build_model(cfg, args, torch.float32, device_map)
    load_sec = time.perf_counter() - t_load
    if not args.dry_run:
        device = base.device            # inputs go to the first device; accelerate hooks move activations
    placement = dict(Counter(str(v) for v in getattr(base, "hf_device_map", {}).values())) or {str(device): "all"}
    print(f"float32 model loaded in {load_sec:.0f}s, placement {placement}", flush=True)

    for j in jobs:
        if not j["ids"]:
            continue
        f, track = j["file"], j["track"]
        max_new = int(args.max_new_tokens or inf["max_new_tokens"][track])
        remaining = list(j["ids"])
        t_file, still_bad, fixed = 0.0, [], []
        for i in j["ids"]:
            sub = j["df"].loc[[i]].reset_index()
            tb = time.perf_counter()
            p = run_batch(cfg, args, processor, model, device, track, max_new, sub)[0]
            dt = time.perf_counter() - tb
            t_file += dt
            j["by_id"][i].update(pred=p, fp32_fallback=True, sec_per_item=round(dt, 3))
            C.validate_row(j["by_id"][i])
            if C.is_degenerate(p):
                still_bad.append(i)
            fixed.append(i)
            remaining.remove(i)
            write_rows(f, j["rows"])                       # atomic rewrite after every item
            write_needs(f, remaining)
            print(f"  {f.name}: {len(fixed)}/{len(j['ids'])}  {dt:.1f}s", flush=True)
        g = j["gcfg"]
        g.setdefault("fp32_fix", []).append({
            "n": len(fixed), "ids": fixed, "still_degenerate": still_bad,
            "sec_per_item": round(t_file / len(fixed), 3), "total_sec": round(t_file, 1),
            "model_load_sec": round(load_sec, 1), "dtype": "float32", "batch_size": 1,
            "device_map": "cpu (dry-run)" if args.dry_run else "auto", "placement": placement,
            "peak_gpu_mem_bytes": None if args.dry_run else
            {i: torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())},
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "code": C.code_hash(), "versions": C.versions(),
        })
        g["n_fp32_fallback"] = sum(r["fp32_fallback"] for r in j["rows"])
        g["n_needs_fp32"], g["needs_fp32_file"] = 0, None
        C.write_json(gen_config_path(f), g)
        print(f"fixed {len(fixed)} in {f.name} ({t_file / len(fixed):.1f} s/item)"
              + (f"; {len(still_bad)} still degenerate in float32 (kept)" if still_bad else ""))
    print(f"fp32 fix done in {time.time() - t_start:.0f}s")
    return 0


def main(argv=None):
    args = parse_args(argv)
    cfg = C.load_config(args.config)
    if args.exemplars:
        print(f"exemplars loaded for {C.load_exemplars(args.exemplars, k=args.n_exemplars)} ids from {args.exemplars}")
    return fp32_fix(args, cfg) if args.fp32_fix else main_pass(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
