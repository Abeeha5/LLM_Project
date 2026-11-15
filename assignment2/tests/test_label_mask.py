"""Label mask of the training examples, with the real Qwen2.5-VL-3B processor (no weights) and
placeholder images, on 3 real train items per track."""
import pytest
from PIL import Image

import a2_common as C
from conftest import exec_a1_cell5

N_PER_TRACK = 3


@pytest.mark.parametrize("track", C.TRACKS)
def test_label_mask(cfg, train_processor, track):
    tok = train_processor.tokenizer
    img_pad = tok.convert_tokens_to_ids(C.IMAGE_PAD)
    a1 = exec_a1_cell5(train_processor)
    items = C.load_split(cfg, "train", track).head(N_PER_TRACK)
    for _, row in items.iterrows():
        img = C.dummy_image(row["id"])
        enc = C.encode_train_example(train_processor, img, row["question"], row["answer"], track)
        ids, labels, n_prompt = enc["input_ids"][0], enc["labels"][0], enc["n_prompt"]

        # supervised tokens decode to exactly the answer + <|im_end|>
        assert tok.decode(ids[labels != -100], skip_special_tokens=False) == row["answer"] + C.IM_END
        # supervised tokens are one contiguous span right after the prompt
        sup = (labels != -100).nonzero().flatten()
        assert int(sup[0]) == n_prompt and int(sup[-1]) - int(sup[0]) + 1 == len(sup)
        assert (labels[sup] == ids[sup]).all()

        # the whole prompt is masked, image pad tokens included
        assert (labels[:n_prompt] == -100).all()
        n_pad = int((ids == img_pad).sum())
        assert n_pad == int(enc["image_grid_thw"][0].prod()) // 4 and n_pad > 1
        assert (labels[ids == img_pad] == -100).all()
        # the trailing newline after <|im_end|> is masked
        assert int(sup[-1]) == len(ids) - 2 and tok.decode(ids[-1:]) == "\n"

        # the prompt is the A1 cell 5 prompt, token for token once the image pads are collapsed
        prompt = a1["build_prompt"](row["question"], track, "image")
        assert prompt == C.prompt_text(train_processor, C.build_messages(img, row["question"], track))
        dec = tok.decode(ids[:n_prompt], skip_special_tokens=False)
        assert dec.replace(C.IMAGE_PAD * n_pad, C.IMAGE_PAD) == prompt


def test_train_pixel_cap(cfg, train_processor):
    """config train.max_pixels reaches the processor: a large image is capped at 384 visual tokens."""
    big = Image.new("RGB", (2400, 1600), (10, 120, 200))
    enc = C.encode_train_example(train_processor, big, "q?", "a.", "en")
    n_pad = int((enc["input_ids"][0] == train_processor.tokenizer.convert_tokens_to_ids(C.IMAGE_PAD)).sum())
    assert n_pad <= cfg["train"]["max_pixels"] // (28 * 28) and n_pad > 300


def test_collate_pads_right(cfg, train_processor):
    items = C.load_split(cfg, "train", "en").head(2)
    exs = [C.encode_train_example(train_processor, C.dummy_image(r["id"]), r["question"], r["answer"], "en")
           for _, r in items.iterrows()]
    b = C.collate_train(exs, train_processor.tokenizer.pad_token_id)
    L = max(e["input_ids"].shape[1] for e in exs)
    assert b["input_ids"].shape == (2, L) and b["labels"].shape == (2, L)
    for k, e in enumerate(exs):
        n = e["input_ids"].shape[1]
        assert (b["labels"][k, n:] == -100).all() and (b["attention_mask"][k, n:] == 0).all()
        assert (b["labels"][k, :n] == e["labels"][0]).all()
