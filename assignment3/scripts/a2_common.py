"""
a2_common.py
Code shared by train_lora.py and generate.py (Assignment 2, LoRA on Qwen2.5-VL-3B).

    prompt        the A1 Baseline B prompt, image condition, copied verbatim from cell 5 of
                  mmcqa_baseline_b.ipynb (tests/test_prompt.py asserts it is identical)
    splits        train / heldout / dev / devtest, using the CONTRACT ids
    encoding      prompt + answer with the chat template, labels on the answer + <|im_end|> only
    schema        the CONTRACT prediction-file fields
    models        processor, base model (fp16 / fp32 / 4-bit), tiny random model for --dry-run

No text normalisation anywhere: questions go into the prompt as they are, and answers are the
training targets as they are. Only id, image, question (and answer, as the target) are ever read
from the parquets; the metadata columns are never loaded (CONTRACT rule 2.4).

Paths. ROOT is the repo root (two levels above this file), or $MMCQA_ROOT. Data files (the
parquets and quality_flags.csv) are resolved against $MMCQA_DATA_ROOT if set, otherwise ROOT, so
on Kaggle the code can live in /kaggle/working while the data stays in /kaggle/input. Images are
resolved against $MMCQA_IMAGE_ROOT, otherwise config data.image_root.
"""
import hashlib
import json
import os
import platform
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(os.environ.get("MMCQA_ROOT") or Path(__file__).resolve().parents[2])
CONFIG_PATH = ROOT / "assignment2" / "config.yaml"
SCRIPTS_DIR = Path(__file__).resolve().parent
TRACKS = ("en", "msa", "arz", "ajp")
SPLITS = ("train", "heldout", "dev", "devtest")

# ----------------------------------------------------------------------------------------------
# Prompt. Copied verbatim from mmcqa_baseline_b.ipynb, cell 5 (A1 Baseline B), image condition.
# Do not edit: tests/test_prompt.py checks these against the notebook.
# ----------------------------------------------------------------------------------------------
LANG_NAME = {
    "en": "English",
    "msa": "Modern Standard Arabic",
    "arz": "Egyptian Arabic",
    "ajp": "Levantine Arabic",
}
SYSTEM = ("You are an expert on the cultures of the Middle East and North Africa. "
          "You answer questions about photos accurately and concisely.")


def instruction(lang):
    """A1 cell 5 instruction(lang, cond) for cond == "image" (the text-only branch is not used)."""
    base = (f"Answer in {LANG_NAME[lang]}. Write one or two complete sentences that answer every part "
            f"of the question. Do not add anything else.")
    return base


def build_messages(image, question, track, exemplars=None):
    """The exact A1 chat structure: system, then user = [image, "question\\n\\ninstruction"].

    As in A1, the content item is {"type": "image"} and the PIL image itself is passed to the
    processor with images=[...]. `image` must be given (image condition only).

    A3 retrieval-augmented variant: with `exemplars` (a list of (question, answer) pairs from the
    training pool, never the item itself), an exemplar block goes in front of the question. Without
    exemplars the prompt is byte-identical to A2."""
    if image is None:
        raise ValueError("image condition only: an image is required")
    content = [{"type": "image"}]
    text = f"{question}\n\n{instruction(track)}"
    if exemplars:
        text = exemplar_block(exemplars) + text
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


# ----------------------------------------------------------------------------------------------
# A3: retrieved exemplars (retrieval-augmented LoRA). Built once by build_exemplars.py:
# exemplars_{track}.json = {item id: [[question, answer], ...]} for train-pool, held-out, dev and
# devtest ids, with the leakage rules of CONTRACT.md section 2 (an item never sees itself; held-out
# items only see the training pool; training items never see held-out items).
# ----------------------------------------------------------------------------------------------
EXEMPLAR_HEADER = ("For reference, here are answers to similar questions about other photos. "
                   "They may describe different places or objects, so answer about this photo.")
_EXEMPLARS = {}


def exemplar_block(exemplars):
    parts = [EXEMPLAR_HEADER]
    for q, a in exemplars:
        parts.append(f"Question: {q}\nAnswer: {a}")
    parts.append("Question about this photo:")
    return "\n\n".join(parts) + "\n"


def load_exemplars(path, k=None):
    """Loads exemplars_{track}.json into the module-level map. k keeps the top-k per item."""
    global _EXEMPLARS
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    _EXEMPLARS = {i: [tuple(x) for x in v[:k] if x] for i, v in data.items()} if k else \
                 {i: [tuple(x) for x in v] for i, v in data.items()}
    return len(_EXEMPLARS)


def exemplars_for(item_id, required=True):
    """Exemplars of an item, or None when no exemplar file is loaded (plain A2 prompt)."""
    if not _EXEMPLARS:
        return None
    ex = _EXEMPLARS.get(str(item_id))
    if ex is None and required:
        raise KeyError(f"no exemplars for id {str(item_id)[:12]}")
    return ex


def prompt_text(processor, messages):
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ----------------------------------------------------------------------------------------------
# Config and paths
# ----------------------------------------------------------------------------------------------
def load_config(path=None):
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def data_root():
    return Path(os.environ.get("MMCQA_DATA_ROOT") or ROOT)


def image_root(cfg):
    return Path(os.environ.get("MMCQA_IMAGE_ROOT") or cfg["data"]["image_root"])


def parquet_path(cfg, split, track):
    """heldout and train both come from the train parquet."""
    if track not in TRACKS:
        raise ValueError(f"unknown track {track!r}")
    file_split = {"train": "train", "heldout": "train", "dev": "dev", "devtest": "devtest"}[split]
    return data_root() / cfg["data"]["text_dir"] / f"{file_split}_{track}.parquet"


def splits_dir(cfg):
    return ROOT / cfg["splits"]["dir"]


def read_ids(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def heldout_ids(cfg, track):
    return read_ids(splits_dir(cfg) / f"heldout_ids_{track}.txt")


def dropped_ids(cfg, track):
    """The untranslated_answer train ids of this track (24 for msa, none for the others)."""
    fl = pd.read_csv(data_root() / cfg["data"]["quality_flags"])
    sel = (fl["flag"] == cfg["data"]["drop_flag"]) & (fl["split"] == "train") & (fl["lang"] == track)
    return set(fl.loc[sel, "id"].astype(str))


def _read_parquet(cfg, split, track, with_answer):
    cols = ["id", "image", "question"] + (["answer"] if with_answer else [])
    df = pd.read_parquet(parquet_path(cfg, split, track), columns=cols)
    df["id"] = df["id"].astype(str)
    return df


def train_pool_ids(cfg, track):
    """Train ids minus the held-out ids, minus the dropped (untranslated) ids of this track.
    In parquet order. Equals lora_train_ids_{track}.txt when that file holds the full pool."""
    df = _read_parquet(cfg, "train", track, with_answer=False)
    held = set(heldout_ids(cfg, track))
    drop = dropped_ids(cfg, track)
    pool = [i for i in df["id"] if i not in held and i not in drop]
    lt = splits_dir(cfg) / f"lora_train_ids_{track}.txt"
    if lt.exists():
        file_ids = read_ids(lt)
        if len(file_ids) == len(pool) and set(file_ids) != set(pool):
            raise AssertionError(f"train pool of {track} disagrees with {lt.name}")
    return pool


def subset_ids(cfg, n, seed):
    """n ids drawn once (seed) from the pool common to all four tracks, so every track trains on
    the same items for the same n. Returned sorted."""
    pools = [set(train_pool_ids(cfg, t)) for t in TRACKS]
    common = sorted(set.intersection(*pools))
    if n > len(common):
        raise SystemExit(f"--n {n} is larger than the {len(common)} ids common to all tracks")
    rng = np.random.default_rng(seed)
    pick = [common[i] for i in rng.permutation(len(common))[:n]]
    return sorted(pick)


def load_split(cfg, split, track, ids=None):
    """DataFrame with id, image, question (+ answer for train/heldout/dev).

    train    the train pool (or `ids`, which must lie inside it)
    heldout  the 500 make_splits ids, in file order
    dev      the dev parquet, in file order
    devtest  the devtest parquet (no answers), in file order
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    df = _read_parquet(cfg, split, track, with_answer=(split != "devtest"))
    if split == "train":
        pool = train_pool_ids(cfg, track)
        if ids is not None:
            bad = set(ids) - set(pool)
            if bad:
                raise AssertionError(f"{len(bad)} requested ids are not in the {track} train pool")
            keep = set(ids)
            pool = [i for i in pool if i in keep]
        df = df.set_index("id").loc[pool].reset_index()
    elif split == "heldout":
        df = df.set_index("id").loc[heldout_ids(cfg, track)].reset_index()
    if not df["id"].is_unique:
        raise AssertionError(f"duplicate ids in {split}/{track}")
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------------------------
def dummy_image(item_id):
    """Deterministic placeholder image for --dry-run and tests (no real images locally)."""
    from PIL import Image

    h = hashlib.sha256(str(item_id).encode()).digest()
    w, hgt = 64 + h[0] % 64, 48 + h[1] % 64
    arr = np.random.default_rng(int.from_bytes(h[:4], "little")).integers(0, 255, (hgt, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def load_image(cfg, rel_path, item_id=None, dummy=False):
    from PIL import Image

    if dummy:
        return dummy_image(item_id if item_id is not None else rel_path)
    with Image.open(image_root(cfg) / rel_path) as im:
        return im.convert("RGB")


def missing_images(cfg, df):
    root = image_root(cfg)
    return [p for p in df["image"] if not (root / p).exists()]


# ----------------------------------------------------------------------------------------------
# Training example encoding
# ----------------------------------------------------------------------------------------------
IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"


def encode_train_example(processor, image, question, answer, track, exemplars=None):
    """Full sequence = chat template(prompt + assistant answer). Labels are -100 everywhere except
    the answer tokens and the assistant turn's closing <|im_end|>.

    The answer span is found by token position: the prompt (generation prompt included) is
    encoded on its own with the same image, after the processor has expanded the image pad
    tokens, and must be an exact token prefix of the full sequence. The span runs from the end of
    that prefix to the first <|im_end|> after it (inclusive). The template's trailing newline
    after <|im_end|> stays masked."""
    import torch

    msgs = build_messages(image, question, track, exemplars=exemplars)
    prompt = prompt_text(processor, msgs)
    full = processor.apply_chat_template(msgs + [{"role": "assistant", "content": answer}],
                                         tokenize=False, add_generation_prompt=False)
    if not full.startswith(prompt):
        raise AssertionError("chat template: full sequence does not start with the prompt")
    p_enc = processor(text=[prompt], images=[image], return_tensors="pt")
    f_enc = processor(text=[full], images=[image], return_tensors="pt")
    ids = f_enc["input_ids"][0]
    p_ids = p_enc["input_ids"][0]
    n_prompt = p_ids.shape[0]
    if ids.shape[0] <= n_prompt or not torch.equal(ids[:n_prompt], p_ids):
        raise AssertionError("prompt tokens are not a prefix of the full sequence")
    im_end = processor.tokenizer.convert_tokens_to_ids(IM_END)
    after = (ids[n_prompt:] == im_end).nonzero()
    if len(after) == 0:
        raise AssertionError("no <|im_end|> after the prompt")
    end = n_prompt + int(after[0])
    labels = torch.full_like(ids, -100)
    labels[n_prompt:end + 1] = ids[n_prompt:end + 1]
    out = dict(f_enc)
    out["labels"] = labels.unsqueeze(0)
    out["n_prompt"] = n_prompt
    return out


def collate_train(examples, pad_id):
    """Right-pads a list of encode_train_example outputs into one batch."""
    import torch

    L = max(e["input_ids"].shape[1] for e in examples)
    seq_keys = [k for k in examples[0] if k in ("input_ids", "attention_mask", "labels", "mm_token_type_ids")]
    fill = {"input_ids": pad_id, "attention_mask": 0, "labels": -100, "mm_token_type_ids": 0}
    batch = {}
    for k in seq_keys:
        rows = []
        for e in examples:
            t = e[k][0]
            rows.append(torch.cat([t, torch.full((L - t.shape[0],), fill[k], dtype=t.dtype)]))
        batch[k] = torch.stack(rows)
    batch["pixel_values"] = torch.cat([e["pixel_values"] for e in examples], dim=0)
    batch["image_grid_thw"] = torch.cat([e["image_grid_thw"] for e in examples], dim=0)
    return batch


# ----------------------------------------------------------------------------------------------
# Prediction-file schema (CONTRACT.md section 3). tests/test_contract.py checks this against the
# table in CONTRACT.md.
# ----------------------------------------------------------------------------------------------
PRED_FIELDS = {
    "id": str,
    "track": str,
    "pred": str,
    "source": str,
    "system": str,
    "seed": int,
    "fp32_fallback": bool,
    "split": str,
}
SOURCES = ("lora", "zeroshot", "retrieval")
PRED_SPLITS = ("heldout", "dev", "devtest")


def validate_row(row):
    for k, typ in PRED_FIELDS.items():
        if k not in row:
            raise ValueError(f"missing field {k!r}")
        v = row[k]
        if typ is int and isinstance(v, bool) or not isinstance(v, typ):
            raise ValueError(f"field {k!r} has type {type(v).__name__}, expected {typ.__name__}")
    if row["track"] not in TRACKS:
        raise ValueError(f"bad track {row['track']!r}")
    if row["source"] not in SOURCES:
        raise ValueError(f"bad source {row['source']!r}")
    if row["split"] not in PRED_SPLITS:
        raise ValueError(f"bad split {row['split']!r}")
    if "answer" in row:
        raise ValueError("gold answers are not stored in prediction files")


def is_degenerate(text):
    """Empty, no letters at all, or more than half of the non-space characters are '!' or one
    repeated character (the A1 float16 overflow produced answers like '!!!!')."""
    s = text.strip()
    if not s:
        return True
    if not any(c.isalpha() for c in s):
        return True
    chars = [c for c in s if not c.isspace()]
    if chars.count("!") / len(chars) > 0.5:
        return True
    return Counter(chars).most_common(1)[0][1] / len(chars) > 0.5


# ----------------------------------------------------------------------------------------------
# Reproducibility records
# ----------------------------------------------------------------------------------------------
def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def code_hash(files=("a2_common.py", "train_lora.py", "generate.py")):
    per_file, total = {}, hashlib.sha256()
    for name in files:
        data = (SCRIPTS_DIR / name).read_bytes()
        per_file[name] = hashlib.sha256(data).hexdigest()
        total.update(name.encode() + b"\0" + data)
    return {"sha256": total.hexdigest(), "files": per_file}


def versions():
    import importlib.metadata as md

    import torch

    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("torch", "torchvision", "transformers", "peft", "accelerate", "bitsandbytes",
                "huggingface_hub", "tokenizers", "numpy", "pandas", "pillow"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    out["cuda"] = torch.version.cuda
    out["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    out["gpu_count"] = n
    out["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(n)]
    out["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    return out


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
# LoRA targets: q,k,v,o,gate,up,down of the language model decoder layers only. The vision blocks
# also have mlp.gate_proj/up_proj/down_proj, so anything under "visual" is excluded explicitly
# (PEFT full-matches a string target against the module name).
LORA_TARGET_REGEX = r"^(?!.*visual).*\blayers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"


def check_target_modules(cfg):
    want = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    got = set(cfg["lora"]["target_modules"])
    if got != want:
        raise AssertionError(f"config lora.target_modules {sorted(got)} != the regex targets {sorted(want)}")


def load_processor(cfg, min_pixels, max_pixels, padding_side):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(cfg["model"]["id"], min_pixels=min_pixels, max_pixels=max_pixels)
    proc.tokenizer.padding_side = padding_side
    return proc


def tiny_model(cfg, seed=13):
    """Random-init Qwen2.5-VL with the real config's token ids and module naming, shrunk to a few
    layers and a small hidden size. Only config.json is fetched, never weights."""
    import torch
    from transformers import AutoConfig, Qwen2_5_VLForConditionalGeneration

    c = AutoConfig.from_pretrained(cfg["model"]["id"])
    t, v = c.text_config, c.vision_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 64, 128, 2
    t.num_attention_heads, t.num_key_value_heads = 4, 2
    t.layer_types = list(t.layer_types)[:2]
    rp = dict(t.rope_parameters)
    rp["mrope_section"] = [2, 3, 3]                      # sums to head_dim / 2 = 8
    t.rope_parameters = rp
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads = 2, 32, 64, 2
    v.out_hidden_size = t.hidden_size
    v.fullatt_block_indexes = [1]
    torch.manual_seed(seed)
    m = Qwen2_5_VLForConditionalGeneration(c).to(torch.float32)
    m.generation_config.pad_token_id = 151643
    m.generation_config.eos_token_id = [151645, 151643]
    return m


def load_base(cfg, dtype, device_map, qlora=False):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration

    kw = {}
    if qlora:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"])
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg["model"]["id"], dtype=dtype, device_map=device_map,
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"), **kw)


def adapted_module_names(model):
    """Names of the modules that carry a LoRA adapter (PEFT prefix stripped)."""
    names = []
    for n, mod in model.named_modules():
        if hasattr(mod, "lora_A") and len(getattr(mod, "lora_A", {})) > 0:
            names.append(n.removeprefix("base_model.model."))
    return names


def vision_trainable_params(model):
    return sum(p.numel() for n, p in model.named_parameters() if "visual" in n and p.requires_grad)
