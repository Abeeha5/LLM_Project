"""
fetch_data.py
Downloads the Task 2 (Textual Visual QA) text files for the MENA region and
builds a small image metadata table, so the EDA can run without the 10+ GB
of media.

Run this on any machine that can reach huggingface.co (your laptop or Colab).

    pip install huggingface_hub pandas pyarrow pillow
    python fetch_data.py --out data

Outputs (all small, a few MB in total)
    data/qa/mena/{train,dev}_{en,msa,arz,ajp}.parquet   question/answer text
    data/image_meta.csv                                  width/height/bytes per image

Pass --no-images to skip the image archives (the EDA still runs, it just
skips the image feature group).
"""
import argparse
import csv
import os
import zipfile

from huggingface_hub import hf_hub_download

REPO = "QCRI/MMCQA-SemEval27"
REGION = "mena"
VARIETIES = ["en", "msa", "arz", "ajp"]
SPLITS = ["train", "dev"]


def fetch_text(out):
    for split in SPLITS:
        for lang in VARIETIES:
            rel = f"qa/{REGION}/{split}_{lang}.parquet"
            path = hf_hub_download(REPO, rel, repo_type="dataset", local_dir=out)
            print("got", path)


def image_meta(out):
    from PIL import Image

    rows = []
    for split in SPLITS:
        name = f"archives/images_{REGION}_{split}.zip"
        zpath = hf_hub_download(REPO, name, repo_type="dataset")
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                if info.is_dir() or not info.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    continue
                img_id = os.path.splitext(os.path.basename(info.filename))[0]
                try:
                    with zf.open(info) as fh:
                        im = Image.open(fh)
                        w, h = im.size
                        fmt, mode = im.format, im.mode
                except Exception as exc:  # corrupt or unreadable image, keep a record of it
                    w = h = None
                    fmt, mode = "ERROR", str(exc)[:80]
                rows.append([split, img_id, w, h, info.file_size, fmt, mode])
        print(f"{split}: {sum(r[0] == split for r in rows)} images scanned")

    dest = os.path.join(out, "image_meta.csv")
    with open(dest, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["split", "id", "width", "height", "bytes", "format", "mode"])
        wr.writerows(rows)
    print("wrote", dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fetch_text(args.out)
    if not args.no_images:
        image_meta(args.out)
