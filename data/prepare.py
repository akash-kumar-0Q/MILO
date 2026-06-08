"""
Data preparation script.

Downloads a training text dataset, builds the tokenizer vocabulary,
then encodes the entire corpus and saves it as a binary numpy file
(much faster to load during training than raw text).

Supported datasets:
  shakespeare  — ~1 MB, trains in minutes, good for testing
  bible        — ~4 MB, trains in ~20 min
  custom       — point to any .txt file you want

Run:
    python data/prepare.py --dataset shakespeare
    python data/prepare.py --dataset custom --file my_text.txt
"""

import os
import sys
import argparse
import urllib.request
import numpy as np

# Allow imports from parent directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tokenizer import CharTokenizer


DATASETS = {
    "shakespeare": {
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "filename": "shakespeare.txt",
    },
    "bible": {
        "url": "https://raw.githubusercontent.com/mxw/grmr/master/src/finaltests/bible.txt",
        "filename": "bible.txt",
    },
}

DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def download(url: str, dest: str):
    if os.path.exists(dest):
        print(f"Already downloaded: {dest}")
        return
    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, dest)
    print("Download complete.")


def prepare(dataset: str = "shakespeare", custom_file: str = None):
    # ── Get raw text ───────────────────────────────────────────────────────
    if custom_file:
        txt_path = custom_file
        if not os.path.exists(txt_path):
            raise FileNotFoundError(f"Custom file not found: {txt_path}")
    elif dataset in DATASETS:
        info = DATASETS[dataset]
        txt_path = os.path.join(DATA_DIR, info["filename"])
        download(info["url"], txt_path)
    else:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose: {list(DATASETS.keys())}")

    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Dataset: {len(text):,} characters loaded")

    # ── Build tokenizer ────────────────────────────────────────────────────
    tokenizer = CharTokenizer(text=text)
    tokenizer.save(os.path.join(DATA_DIR, "tokenizer.json"))

    # ── Encode full dataset ────────────────────────────────────────────────
    data = np.array(tokenizer.encode(text), dtype=np.uint16)

    # 90% train / 10% validation split
    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data   = data[split:]

    train_path = os.path.join(DATA_DIR, "train.bin")
    val_path   = os.path.join(DATA_DIR, "val.bin")

    train_data.tofile(train_path)
    val_data.tofile(val_path)

    print(f"Train tokens : {len(train_data):,}  → {train_path}")
    print(f"Val tokens   : {len(val_data):,}  → {val_path}")
    print(f"Vocab size   : {tokenizer.vocab_size}")
    print("\nData preparation complete! Now run: python train.py")

    return tokenizer.vocab_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="shakespeare",
                        help="Dataset name: shakespeare | bible")
    parser.add_argument("--file", default=None,
                        help="Path to custom .txt file")
    args = parser.parse_args()
    prepare(dataset=args.dataset, custom_file=args.file)
