import json
from collections.abc import Iterable, Iterator
from itertools import pairwise
from pathlib import Path
from typing import Self

import regex as re

from cs336_basics.bpe import PRETOKEN_PATTERN, gpt2_byte_alphabet


def merge(indices: list[int], pair: tuple[int, int], new_index: int) -> list[int]:
    """Replace each non-overlapping pair of token IDs with the merged ID, left to right."""
    new_indices = []
    i = 0
    while i < len(indices):
        if i + 1 < len(indices) and indices[i] == pair[0] and indices[i + 1] == pair[1]:
            new_indices.append(new_index)
            i += 2
        else:
            new_indices.append(indices[i])
            i += 1
    return new_indices


class BPETokenizer:
    """Encode text using a byte vocabulary and the merge order learned during training."""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab.copy()
        self.merges = merges
        self.special_tokens = special_tokens or []
        token_ids = {token: idx for idx, token in self.vocab.items()}

        self.special_ids: dict[str, int] = {}
        next_id = max(self.vocab, default=-1) + 1
        for text in self.special_tokens:
            if not text:
                raise ValueError("Special tokens cannot be empty.")
            token = text.encode("utf-8")
            if token not in token_ids:
                self.vocab[next_id] = token
                token_ids[token] = next_id
                next_id += 1
            self.special_ids[text] = token_ids[token]

        # Match the longest special token first when several start at the same position.
        specials = sorted(self.special_ids, key=len, reverse=True)
        self.special_pattern = re.compile("|".join(map(re.escape, specials))) if specials else None
        self.max_special_length = len(specials[0]) if specials else 1

        # Token IDs can differ from byte values, especially in GPT-2 vocabularies.
        self.byte_ids = {token[0]: idx for token, idx in token_ids.items() if len(token) == 1}
        self.merge_ranks: dict[tuple[int, int], int] = {}
        self.merged_ids: dict[tuple[int, int], int] = {}
        for rank, (left, right) in enumerate(merges):
            pair = (token_ids[left], token_ids[right])
            self.merge_ranks[pair] = rank
            self.merged_ids[pair] = token_ids[left + right]

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | Path,
        merges_filepath: str | Path,
        special_tokens: list[str] | None = None,
    ) -> Self:
        """Load vocab.json and merges.txt, converting GPT-2's printable symbols back to bytes."""
        byte_values = {char: value for value, char in enumerate(gpt2_byte_alphabet())}

        def token_bytes(text: str) -> bytes:
            return bytes(byte_values[char] for char in text)

        with open(vocab_filepath, encoding="utf-8") as f:
            vocab = {idx: token_bytes(token) for token, idx in json.load(f).items()}

        merges = []
        with open(merges_filepath, encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#version:"):
                    continue
                left, right = line.split()
                merges.append((token_bytes(left), token_bytes(right)))

        return cls(vocab, merges, special_tokens)

    def _encode_token(self, text: str) -> list[int]:
        """Apply BPE to one pre-token, or emit one ID for a special token."""
        if text in self.special_ids:
            return [self.special_ids[text]]

        ids = [self.byte_ids[b] for b in text.encode("utf-8")]
        while len(ids) > 1:
            # A lower rank means the trainer learned this pair earlier.
            best_pair = None
            best_rank = len(self.merges)
            for pair in pairwise(ids):
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_pair = pair
                    best_rank = rank

            if best_pair is None:
                break
            ids = merge(ids, best_pair, self.merged_ids[best_pair])
        return ids

    def _pre_tokens(self, text: str, *, final: bool) -> Iterator[str]:
        """Yield complete pre-tokens, leaving any unfinished suffix for the next chunk."""
        # Only commit to a special token if the longest possible match would fit.
        # A match starting at or after safe_end might continue in the next chunk.
        safe_end = len(text) if final else len(text) - self.max_special_length + 1
        start = 0
        if self.special_pattern is not None:
            for special in self.special_pattern.finditer(text):
                if special.start() >= safe_end:
                    break
                for match in PRETOKEN_PATTERN.finditer(text, start, special.start()):
                    yield match.group()
                yield special.group()
                start = special.end()

        for match in PRETOKEN_PATTERN.finditer(text, start):
            # Keep any unfinished word or whitespace. Two characters can also
            # start a contraction that ends in the next chunk, like "'r" + "e".
            if not final and match.end() > safe_end - 2:
                break
            yield match.group()

    def encode(self, text: str) -> list[int]:
        """Encode a complete string in the original text order."""
        ids = []
        for token in self._pre_tokens(text, final=True):
            ids.extend(self._encode_token(token))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Encode a stream without splitting a pre-token at a chunk boundary."""
        pending = ""
        for chunk in iterable:
            pending += chunk
            consumed = 0
            for token in self._pre_tokens(pending, final=False):
                yield from self._encode_token(token)
                consumed += len(token)
            pending = pending[consumed:]

        for token in self._pre_tokens(pending, final=True):
            yield from self._encode_token(token)

    def decode(self, ids: list[int]) -> str:
        """Join the bytes before decoding because one character can span several IDs."""
        data = b"".join(self.vocab[idx] for idx in ids)
        return data.decode("utf-8", errors="replace")


Tokenizer = BPETokenizer
