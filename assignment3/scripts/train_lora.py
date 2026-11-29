"""
train_lora.py
LoRA (or QLoRA) fine-tuning of Qwen2.5-VL-3B-Instruct on one track, for a T4 (float16 only).

    python assignment2/scripts/train_lora.py --track arz --out_dir runs/lora_r16_arz
    python assignment2/scripts/train_lora.py --track arz --n 2000 --out_dir runs/lora_r16_n2000_arz
    python assignment2/scripts/train_lora.py --track arz --out_dir runs/lora_r16_arz --resume
    python assignment2/scripts/train_lora.py --track en --out_dir <tmp> --dry-run   # CPU, tiny random model

What it does
    base model in float16 (or 4-bit nf4 with --qlora), vision tower frozen, LoRA on the language
    model's q,k,v,o,gate,up,down projections only (regex excludes everything under "visual").
    LoRA weights are float32, the forward runs under torch.autocast(float16) with a GradScaler,
    gradients are clipped to max_grad_norm. Gradient checkpointing is on.
    Loss on the answer tokens and the closing <|im_end|> only (a2_common.encode_train_example).

Non-finite losses (float16 overflow on some images, as seen in A1)
    the loss of every micro-batch is checked before backward. A non-finite one gets no backward,
    its ids go to out_dir/skipped_items.csv (step, id, loss) and accumulation continues; a step
    whose micro-batches were all skipped makes no update. The run aborts only if more than
    nan_max_frac of the last nan_window_micro micro-batches were skipped (0.2 of 800 = 50 steps
    x 16), or after max_scaler_skips_in_a_row optimizer steps skipped by the GradScaler (5).

Data
    the train pool of the track (train minus the 500 held-out ids, minus the 24 untranslated MSA
    ids for msa). --n draws a subset with the config seed from the ids common to all tracks, so
    every track gets the same ids for the same n. The ids are saved to out_dir/train_ids.txt.

Outputs in out_dir
    ckpt-<step>/       adapter + trainer_state.pt (optimizer, scheduler, scaler, step, data
                       position, RNG states, history); the last keep_last_ckpts are kept
    adapter_final/     the final adapter
    adapted_modules.txt, train_ids.txt, train_log.csv (every log_every_steps), skipped_items.csv,
    run_config.json (incl. n_skipped_items, skipped_item_ids)

--time_budget_min M stops after M minutes of wall time (model loading and resumed runs included),
checked after every optimizer step: it saves ckpt-<step> and adapter_final, writes status
"truncated_time_budget" (with steps_done, truncated_at_step) and exits 0, so generation still runs.
The cosine schedule keeps its planned length, so a truncated run ends with lr above zero.

--dry-run builds a tiny random Qwen2.5-VL from the real config (no weights are downloaded),
runs on CPU in float32 without the scaler, on 4 real train items with placeholder images:
3 optimizer steps (grad_accum 2, 2 epochs), a checkpoint every step.
"""
import argparse
import csv
import hashlib
import math
import os
import random
import re
import shutil
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2_common as C  # noqa: E402

DRY_DEFAULTS = {"n": 4, "epochs": 2, "grad_accum": 2, "max_steps": 3, "save_every_steps": 1}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", required=True, choices=C.TRACKS)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n", type=int, default=None, help="random subset of the train pool (default: all)")
    ap.add_argument("--epochs", type=int, default=None, help="default: config train.epochs")
    ap.add_argument("--max_steps", type=int, default=None, help="cap on optimizer steps (also the schedule length)")
    ap.add_argument("--resume", action="store_true", help="continue from the latest ckpt-* in out_dir")
    ap.add_argument("--qlora", action="store_true", help="4-bit nf4 base (bitsandbytes), fp16 compute")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    ap.add_argument("--grad_accum", type=int, default=None, help="override config train.grad_accumulation")
    ap.add_argument("--save_every_steps", type=int, default=None)
    ap.add_argument("--keep_last_ckpts", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--time_budget_min", type=float, default=None,
                    help="stop after this many minutes of wall time (incl. model loading and earlier resumed "
                         "runs): checkpoint + adapter_final, status truncated_time_budget, exit 0")
    ap.add_argument("--exemplars", default=None,
                    help="A3: exemplars_{track}.json; adds retrieved (question, answer) pairs to every prompt")
    ap.add_argument("--n_exemplars", type=int, default=2, help="A3: exemplars per prompt (top-k)")
    ap.add_argument("--seed", type=int, default=None,
                    help="A3: training seed (LoRA init, data order, dropout). The --n subset is always drawn with "
                         "the config seed, so every seed trains on the same items. Default: config seed")
    ap.add_argument("--stop_at_step", type=int, default=None,
                    help="A3: stop after this optimizer step but keep the planned schedule length "
                         "(reproduces an A2 run that the time budget truncated at that step)")
    ap.add_argument("--dry_nan_ids", default=None,
                    help="dry-run only: comma-separated train ids whose loss is replaced by nan (tests the skip policy)")
    args = ap.parse_args(argv)
    if args.dry_nan_ids and not args.dry_run:
        ap.error("--dry_nan_ids is for --dry-run only")
    if args.dry_run:
        for k, v in DRY_DEFAULTS.items():
            if getattr(args, k) is None:
                setattr(args, k, v)
    return args


def resolve_hparams(cfg, args):
    tr, lo = cfg["train"], cfg["lora"]
    if tr["lr_scheduler"] != "cosine":
        raise SystemExit(f"only the cosine schedule is implemented, config says {tr['lr_scheduler']}")
    C.check_target_modules(cfg)
    return {
        "seed": int(args.seed if args.seed is not None else cfg["seed"]),
        "r": int(lo["r"]), "alpha": int(lo["alpha"]), "dropout": float(lo["dropout"]), "bias": lo["bias"],
        "target_regex": C.LORA_TARGET_REGEX,
        "lr": float(tr["lr"]), "lr_scheduler": tr["lr_scheduler"], "warmup_ratio": float(tr["warmup_ratio"]),
        "epochs": int(args.epochs if args.epochs is not None else tr["epochs"]),
        "micro_batch": int(tr["per_device_batch_size"]),
        "grad_accum": int(args.grad_accum if args.grad_accum is not None else tr["grad_accumulation"]),
        "weight_decay": float(tr["weight_decay"]), "max_grad_norm": float(tr["max_grad_norm"]),
        "save_every_steps": int(args.save_every_steps or tr["save_every_steps"]),
        "keep_last_ckpts": int(args.keep_last_ckpts or tr["keep_last_ckpts"]),
        "log_every_steps": int(tr["log_every_steps"]),
        "nan_window_micro": int(tr["nan_window_micro"]), "nan_max_frac": float(tr["nan_max_frac"]),
        "max_scaler_skips_in_a_row": int(tr["max_scaler_skips_in_a_row"]),
        "train_min_pixels": int(tr["min_pixels"]), "train_max_pixels": int(tr["max_pixels"]),
        "qlora": bool(args.qlora), "dtype": "float32 (dry-run)" if args.dry_run else "float16",
    }


def micro_plan(n_items, epochs, seed):
    """(epoch, item index) for every micro example, epoch by epoch, each epoch its own seeded
    permutation, so the order is fixed by the seed alone and a resume can index into it."""
    order = []
    for ep in range(epochs):
        order += [(ep, int(i)) for i in np.random.default_rng(seed + ep).permutation(n_items)]
    return order


def list_ckpts(out_dir):
    found = []
    for p in Path(out_dir).glob("ckpt-*"):
        m = re.fullmatch(r"ckpt-(\d+)", p.name)
        if m and (p / "trainer_state.pt").exists():
            found.append((int(m.group(1)), p))
    return sorted(found)


def rng_state():
    import torch

    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    import torch

    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


class Abort(Exception):
    pass


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import get_cosine_schedule_with_warmup

    cfg = C.load_config(args.config)
    hp = resolve_hparams(cfg, args)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if (out / "adapter_final" / "adapter_model.safetensors").exists():
        if args.resume:
            print(f"{out}/adapter_final exists, nothing to do")
            return 0
        raise SystemExit(f"{out} already holds a finished run (adapter_final); use a new --out_dir")
    ckpts = list_ckpts(out)
    if ckpts and not args.resume:
        raise SystemExit(f"{out} has checkpoints {[s for s, _ in ckpts]}; pass --resume or use a new --out_dir")

    C.seed_everything(hp["seed"])
    if args.exemplars:
        n_ex = C.load_exemplars(args.exemplars, k=args.n_exemplars)
        print(f"[{args.track}] exemplars loaded for {n_ex} ids (top-{args.n_exemplars}) from {args.exemplars}")

    # ---------------- data ----------------
    ids = C.subset_ids(cfg, args.n, int(cfg["seed"])) if args.n is not None else None   # same items for every seed
    items = C.load_split(cfg, "train", args.track, ids=ids)
    ids_txt = "".join(f"{i}\n" for i in items["id"])
    ids_file = out / "train_ids.txt"
    if ids_file.exists() and ids_file.read_text(encoding="utf-8") != ids_txt:
        raise SystemExit(f"{ids_file} differs from the ids this run would train on")
    ids_file.write_text(ids_txt, encoding="utf-8")
    held = set(C.heldout_ids(cfg, args.track))
    assert not held & set(items["id"]), "held-out id in the training data"
    if not args.dry_run:
        miss = C.missing_images(cfg, items)
        if miss:
            raise SystemExit(f"{len(miss)} training images missing under {C.image_root(cfg)}, e.g. {miss[:3]}")
    n_items = len(items)
    print(f"[{args.track}] train items {n_items}" + (f" (subset n={args.n})" if args.n else " (full pool)"))

    mb, ga = hp["micro_batch"], hp["grad_accum"]
    plan = micro_plan(n_items, hp["epochs"], hp["seed"])
    groups = [plan[i:i + mb * ga] for i in range(0, len(plan), mb * ga)]
    total_steps = len(groups) if args.max_steps is None else min(len(groups), args.max_steps)
    warmup_steps = math.ceil(hp["warmup_ratio"] * total_steps)
    print(f"effective batch {mb * ga}, optimizer steps {total_steps}, warmup {warmup_steps}")

    # ---------------- model ----------------
    dev = torch.device("cpu") if args.dry_run else torch.device("cuda", 0)
    if not args.dry_run and not torch.cuda.is_available():
        raise SystemExit("no GPU; use --dry-run for a CPU check")
    amp = not args.dry_run
    if args.dry_run:
        if args.qlora:
            raise SystemExit("--qlora needs a GPU (bitsandbytes); not available in --dry-run")
        model = C.tiny_model(cfg, seed=hp["seed"])
    else:
        torch.cuda.reset_peak_memory_stats()
        model = C.load_base(cfg, torch.float16, device_map={"": 0}, qlora=args.qlora)
    processor = C.load_processor(cfg, hp["train_min_pixels"], hp["train_max_pixels"], padding_side="right")
    pad_id = processor.tokenizer.pad_token_id

    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=hp["r"], lora_alpha=hp["alpha"], lora_dropout=hp["dropout"], bias=hp["bias"],
                      target_modules=C.LORA_TARGET_REGEX)
    model = get_peft_model(model, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if args.dry_run:
        model.to(dev)

    adapted = C.adapted_module_names(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    n_layers = model.get_base_model().config.text_config.num_hidden_layers
    assert adapted, "no module was adapted"
    assert not [a for a in adapted if "visual" in a], "a vision module was adapted"
    assert len(adapted) == 7 * n_layers, f"expected {7 * n_layers} adapted modules, got {len(adapted)}"
    assert C.vision_trainable_params(model) == 0, "vision parameters require grad"
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    assert all(p.dtype == torch.float32 for p in trainable)
    (out / "adapted_modules.txt").write_text("".join(f"{a}\n" for a in adapted), encoding="utf-8")
    print(f"adapted modules {len(adapted)} (none under visual), e.g. {adapted[:2]} ... {adapted[-1]}")
    print(f"trainable params {n_trainable:,} of {n_total:,} ({100 * n_trainable / n_total:.3f}%)")

    opt = torch.optim.AdamW(trainable, lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    resume_key = {k: hp[k] for k in ("seed", "r", "alpha", "dropout", "lr", "epochs", "micro_batch",
                                       "grad_accum", "weight_decay", "train_min_pixels", "train_max_pixels", "qlora")}
    resume_key.update(track=args.track, n=args.n, n_items=n_items, total_steps=total_steps,
                      exemplars=hashlib.sha256(Path(args.exemplars).read_bytes()).hexdigest() if args.exemplars else None,
                      n_exemplars=args.n_exemplars if args.exemplars else None)
    # loss: per optimizer step, None if every micro-batch of the step was skipped (non-finite loss)
    # skipped: step skipped by the GradScaler; micro_skipped: per micro-batch, non-finite loss
    hist = {"loss": [], "sec": [], "tokens": [], "skipped": [], "grad_norm": [], "micro_skipped": [],
            "skipped_items": [], "empty_steps": 0}
    start_step, wall_prev = 0, 0.0
    if args.resume and ckpts:
        step_saved, ck = ckpts[-1]
        st = torch.load(ck / "trainer_state.pt", map_location="cpu", weights_only=False)
        if st["resume_key"] != resume_key:
            diff = {k: (st["resume_key"].get(k), v) for k, v in resume_key.items() if st["resume_key"].get(k) != v}
            raise SystemExit(f"cannot resume {ck}: settings differ {diff}")
        res = set_peft_model_state_dict(model, load_file(ck / "adapter_model.safetensors"))
        if getattr(res, "unexpected_keys", None):
            raise SystemExit(f"unexpected adapter keys on resume: {res.unexpected_keys[:3]}")
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        start_step, hist, wall_prev = st["step"], st["history"], st["wall_time"]
        assert st["micro_pos"] == sum(len(g) for g in groups[:start_step])
        set_rng_state(st["rng"])
        print(f"resumed from {ck.name}: step {start_step}, data position {st['micro_pos']}")
        for name in ("train_log.csv", "skipped_items.csv"):   # drop rows written after the checkpoint
            path = out / name
            if path.exists():
                with open(path, encoding="utf-8") as fh:
                    rd = csv.DictReader(fh)
                    fields, rows = rd.fieldnames, list(rd)
                keep = [r for r in rows if int(r["step"]) <= start_step]
                if len(keep) != len(rows):
                    with open(path, "w", newline="", encoding="utf-8") as fh:
                        w = csv.DictWriter(fh, fieldnames=fields)
                        w.writeheader()
                        w.writerows(keep)

    run_cfg = {
        "status": "running", "args": vars(args), "hparams": hp, "config": cfg, "model_id": cfg["model"]["id"],
        "code": C.code_hash(), "versions": C.versions(), "n_items": n_items,
        "train_ids_sha256": hashlib.sha256(ids_txt.encode()).hexdigest(),
        "effective_batch": mb * ga, "total_optimizer_steps": total_steps, "warmup_steps": warmup_steps,
        "trainable_params": n_trainable, "total_params": n_total, "adapted_modules_count": len(adapted),
        "adapted_modules_sample": adapted[:3] + adapted[-2:], "vision_trainable_params": 0,
        "train_pixels": [hp["train_min_pixels"], hp["train_max_pixels"]],
        "exemplars": {"file": args.exemplars, "k": args.n_exemplars, "sha256": resume_key["exemplars"],
                      "header": C.EXEMPLAR_HEADER} if args.exemplars else None,
        "stop_at_step": args.stop_at_step,
    }
    C.write_json(out / "run_config.json", run_cfg)

    def save_ckpt(step):
        final = out / f"ckpt-{step}"
        tmp = out / f".tmp-ckpt-{step}"
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(tmp)
        torch.save({"step": step, "micro_pos": sum(len(g) for g in groups[:step]),
                    "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                    "rng": rng_state(), "history": hist, "wall_time": wall_prev + time.time() - t_start,
                    "resume_key": resume_key}, tmp / "trainer_state.pt")
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        for _, old in list_ckpts(out)[:-hp["keep_last_ckpts"]]:
            shutil.rmtree(old, ignore_errors=True)

    log_path = out / "train_log.csv"
    log_fields = ["step", "epoch", "loss", "loss_last", "lr", "grad_norm", "scale", "skipped_total",
                  "sec_per_step", "tokens_per_step", "elapsed_sec"]
    if not log_path.exists():
        with open(log_path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(log_fields)
    skip_path = out / "skipped_items.csv"
    if not skip_path.exists():
        with open(skip_path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(["step", "id", "loss"])
    W = hp["nan_window_micro"]
    micro_window = deque(hist["micro_skipped"][-W:], maxlen=W)
    scaler_run = 0                                   # GradScaler-skipped steps in a row (restored on resume)
    for s in reversed(hist["skipped"]):
        if not s:
            break
        scaler_run += 1
    nan_ids = set(args.dry_nan_ids.split(",")) if args.dry_nan_ids else set()
    last_log = start_step

    def mean_loss(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None

    def abort(reason):
        run_cfg.update(status="aborted", abort_reason=reason, aborted_at_step=step)
        C.write_json(out / "run_config.json", run_cfg)
        raise Abort(reason)

    model.train()
    step = start_step
    truncated = False
    try:
        for step in range(start_step, total_steps):
            group = groups[step]
            t0 = time.perf_counter()
            losses, tokens = [], 0
            chunks = [group[j:j + mb] for j in range(0, len(group), mb)]
            for chunk in chunks:
                exs, chunk_ids = [], []
                for _, i in chunk:
                    row = items.iloc[i]
                    chunk_ids.append(row["id"])
                    img = C.load_image(cfg, row["image"], row["id"], dummy=args.dry_run)
                    exs.append(C.encode_train_example(processor, img, row["question"], row["answer"], args.track,
                                                      exemplars=C.exemplars_for(row["id"])))
                batch = {k: v.to(dev) for k, v in C.collate_train(exs, pad_id).items()}
                tokens += int(batch["attention_mask"].sum())
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    loss = model(**batch).loss
                loss = loss.float()
                if nan_ids & set(chunk_ids):
                    loss = loss * float("nan")
                # finiteness is checked BEFORE backward: a non-finite micro-batch gets no backward
                if not torch.isfinite(loss):
                    lv = float(loss.item())
                    micro_window.append(True)
                    hist["micro_skipped"].append(True)
                    with open(skip_path, "a", newline="", encoding="utf-8") as fh:
                        for cid in chunk_ids:
                            hist["skipped_items"].append({"step": step + 1, "id": cid, "loss": lv})
                            csv.writer(fh).writerow([step + 1, cid, lv])
                    print(f"step {step + 1}: non-finite loss ({lv}) on {[c[:12] for c in chunk_ids]}, micro-batch skipped",
                          flush=True)
                    del loss, batch
                    if sum(micro_window) > hp["nan_max_frac"] * W:
                        abort(f"{sum(micro_window)} of the last {W} micro-batches had a non-finite loss (step {step + 1})")
                    continue
                micro_window.append(False)
                hist["micro_skipped"].append(False)
                scaler.scale(loss / len(chunks)).backward()
                losses.append(loss.item())
            if losses:
                scaler.unscale_(opt)
                gn = float(torch.nn.utils.clip_grad_norm_(trainable, hp["max_grad_norm"]))
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                skipped = bool(amp and scaler.get_scale() < scale_before)
            else:                                  # every micro-batch skipped: no gradients, no update
                gn, skipped = float("nan"), False
                hist["empty_steps"] += 1
            sched.step()                           # the schedule follows the step count either way
            opt.zero_grad(set_to_none=True)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            step_loss = float(np.mean(losses)) if losses else None
            hist["loss"].append(step_loss)
            hist["sec"].append(dt)
            hist["tokens"].append(tokens)
            hist["skipped"].append(skipped)
            hist["grad_norm"].append(gn)
            done = step + 1
            scaler_run = scaler_run + 1 if skipped else 0
            if scaler_run >= hp["max_scaler_skips_in_a_row"]:
                abort(f"{scaler_run} optimizer steps in a row skipped by the GradScaler (step {done})")

            elapsed_min = (wall_prev + time.time() - t_start) / 60
            out_of_time = (((args.time_budget_min is not None and elapsed_min >= args.time_budget_min)
                            or (args.stop_at_step is not None and done >= args.stop_at_step))
                           and done < total_steps)
            if done % hp["log_every_steps"] == 0 or done == total_steps or out_of_time:
                k = done - last_log
                ml = mean_loss(hist["loss"][-k:])
                with open(log_path, "a", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerow([
                        done, group[-1][0], None if ml is None else round(ml, 6),
                        None if step_loss is None else round(step_loss, 6),
                        sched.get_last_lr()[0], round(gn, 4), scaler.get_scale(), sum(hist["skipped"]),
                        round(float(np.mean(hist["sec"][-k:])), 3), int(np.mean(hist["tokens"][-k:])),
                        round(wall_prev + time.time() - t_start, 1)])
                last_log = done
                print(f"step {done}/{total_steps} loss {ml} lr {sched.get_last_lr()[0]:.2e}"
                      f" scaler-skipped {sum(hist['skipped'])} skipped items {len(hist['skipped_items'])}"
                      f" {np.mean(hist['sec'][-k:]):.2f}s/step", flush=True)
            if out_of_time:
                truncated = True
                print(f"stop (time budget {args.time_budget_min} min / stop_at_step {args.stop_at_step}) after step {done}/{total_steps}"
                      f" ({elapsed_min:.1f} min); saving and stopping", flush=True)
                break
            if done % hp["save_every_steps"] == 0 and done < total_steps:
                save_ckpt(done)
    except Abort as e:
        print("ABORT:", e, flush=True)
        return 2

    steps_done = len(hist["loss"])
    save_ckpt(steps_done)
    model.save_pretrained(out / "adapter_final")
    shutil.copy(out / "adapted_modules.txt", out / "adapter_final" / "adapted_modules.txt")

    after = [s for i, s in enumerate(hist["sec"]) if i >= warmup_steps] or hist["sec"]
    run_cfg.update(
        status="truncated_time_budget" if truncated else "done",
        steps_done=steps_done,
        time_budget_min=args.time_budget_min,
        truncated_at_step=steps_done if truncated else None,
        sec_per_step_mean=round(float(np.mean(after)), 4) if after else None,
        sec_per_step_steps_used=f"steps {warmup_steps + 1}..{steps_done} (after warmup)" if len(after) < len(hist["sec"]) else "all",
        tokens_per_step_mean=round(float(np.mean(hist["tokens"])), 1) if hist["tokens"] else None,
        peak_gpu_mem_bytes=torch.cuda.max_memory_allocated() if dev.type == "cuda" else None,
        peak_gpu_mem_note=None if dev.type == "cuda" else "CPU run",
        skipped_steps=int(sum(hist["skipped"])),           # optimizer steps skipped by the GradScaler
        n_skipped_items=len(hist["skipped_items"]),          # micro-batch items with a non-finite loss
        skipped_item_ids=sorted({r["id"] for r in hist["skipped_items"]}),
        n_skipped_micro_batches=int(sum(hist["micro_skipped"])),
        empty_steps=hist["empty_steps"],
        wall_time_sec=round(wall_prev + time.time() - t_start, 1),
        final_loss=next((x for x in reversed(hist["loss"]) if x is not None), None),
        mean_loss=mean_loss(hist["loss"]),
        resumed_from_step=start_step if args.resume else None,
    )
    C.write_json(out / "run_config.json", run_cfg)
    print(f"{run_cfg['status']}: {out / 'adapter_final'}  steps {steps_done}/{total_steps}"
          f"  final loss {run_cfg['final_loss']}  wall {run_cfg['wall_time_sec']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
