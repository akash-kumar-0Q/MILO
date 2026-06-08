"""
Character-level tokenizer.

The simplest possible tokenizer:
  - vocabulary = every unique character found in the training text
  - encode("hello") → [46, 43, 50, 50, 53]
  - decode([46, 43, 50, 50, 53]) → "hello"

This is what GPT-1 used before BPE was adopted.
"""

import json
import os


class CharTokenizer:
    def __init__(self, text: str = None, vocab_file: str = None):
        """
        Build from raw text  OR  load from a saved vocab file.

        text       : raw training corpus (used to build vocabulary)
        vocab_file : path to previously saved tokenizer JSON
        """
        if vocab_file and os.path.exists(vocab_file):
            self._load(vocab_file)
        elif text:
            self._build(text)
        else:
            raise ValueError("Provide either 'text' or an existing 'vocab_file'.")

    # ── Build ──────────────────────────────────────────────────────────────

    def _build(self, text: str):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}  # char → id
        self.itos = {i: ch for i, ch in enumerate(chars)}  # id  → char
        print(f"Tokenizer built: {self.vocab_size} unique characters")

    # ── Encode / Decode ────────────────────────────────────────────────────

    def encode(self, text: str) -> list[int]:
        """Convert a string to a list of integer token IDs."""
        return [self.stoi.get(ch, 0) for ch in text]

    def decode(self, ids: list[int]) -> str:
        """Convert a list of integer token IDs back to a string."""
        return "".join(self.itos.get(i, "") for i in ids)

    # ── Save / Load ────────────────────────────────────────────────────────

    def save(self, path: str):
        data = {"stoi": self.stoi, "itos": {str(k): v for k, v in self.itos.items()}}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Tokenizer saved → {path}")

    def _load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.stoi = data["stoi"]
        self.itos = {int(k): v for k, v in data["itos"].items()}
        self.vocab_size = len(self.stoi)
        print(f"Tokenizer loaded: {self.vocab_size} unique characters")
