"""Small byte-level BPE tokenizer trained from a supplied text corpus.

The base vocabulary contains all 256 byte values. Learned merges are stored in
order, so the tokenizer can encode any UTF-8 text without an unknown token.
"""

from collections import Counter
import json
from pathlib import Path


class ByteBPETokenizer:
    BASE_VOCAB_SIZE = 256

    def __init__(self, merges=()):
        self.merges = [tuple(pair) for pair in merges]
        self._token_bytes = [bytes((value,)) for value in range(self.BASE_VOCAB_SIZE)]

        for index, pair in enumerate(self.merges):
            if len(pair) != 2:
                raise ValueError(f"Merge {index} must contain exactly two token IDs.")
            left, right = pair
            next_id = self.BASE_VOCAB_SIZE + index
            if not (0 <= left < next_id and 0 <= right < next_id):
                raise ValueError(f"Merge {index} references a token that is not defined yet.")
            self._token_bytes.append(self._token_bytes[left] + self._token_bytes[right])

        self.vocab_size = len(self._token_bytes)

    @staticmethod
    def _merge_sequence(ids, pair, new_id):
        merged = []
        index = 0
        while index < len(ids):
            if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
                merged.append(new_id)
                index += 2
            else:
                merged.append(ids[index])
                index += 1
        return merged

    @classmethod
    def train(cls, text, max_vocab_size=512, min_frequency=2):
        if max_vocab_size < cls.BASE_VOCAB_SIZE:
            raise ValueError(f"max_vocab_size must be at least {cls.BASE_VOCAB_SIZE}.")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2.")

        ids = list(text.encode("utf-8"))
        merges = []
        while cls.BASE_VOCAB_SIZE + len(merges) < max_vocab_size and len(ids) > 1:
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            pair, frequency = max(
                counts.items(),
                key=lambda item: (item[1], -item[0][0], -item[0][1]),
            )
            if frequency < min_frequency:
                break
            merges.append(pair)
            ids = cls._merge_sequence(ids, pair, cls.BASE_VOCAB_SIZE + len(merges) - 1)

        return cls(merges)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        for merge_index, pair in enumerate(self.merges):
            ids = self._merge_sequence(
                ids,
                pair,
                self.BASE_VOCAB_SIZE + merge_index,
            )
        return ids

    def decode(self, ids):
        token_bytes = []
        for token_id in ids:
            try:
                token_id = int(token_id)
            except (TypeError, ValueError) as exc:
                raise ValueError("Token ID must be an integer.") from exc
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError("Token ID is outside this tokenizer's vocabulary.")
            token_bytes.append(self._token_bytes[token_id])
        raw = b"".join(token_bytes)
        return raw.decode("utf-8", errors="replace")

    def save(self, path):
        payload = {
            "format": "milo_byte_bpe_v1",
            "base_vocab_size": self.BASE_VOCAB_SIZE,
            "vocab_size": self.vocab_size,
            "merges": [list(pair) for pair in self.merges],
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "milo_byte_bpe_v1":
            raise ValueError("Unsupported BPE tokenizer format.")
        if payload.get("base_vocab_size") != cls.BASE_VOCAB_SIZE:
            raise ValueError("Tokenizer base vocabulary size is invalid.")
        tokenizer = cls(payload.get("merges", []))
        if tokenizer.vocab_size != payload.get("vocab_size"):
            raise ValueError("Tokenizer vocabulary size does not match its merges.")
        return tokenizer
