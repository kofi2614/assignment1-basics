import os
import string
from abc import ABC
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from multiprocessing import Pool
from typing import BinaryIO

import regex as re
from cs336_basics.pretokenization_example import find_chunk_boundaries


# class Tokenizer(ABC):
#     """Abstract interface for a tokenizer."""

#     def encode(self, string: str) -> list[int]:
#         raise NotImplementedError

#     def decode(self, indices: list[int]) -> str:
#         raise NotImplementedError


# @dataclass(frozen=True)
# class BPETokenizerParams:
#     """All you need to specify a BPETokenizer."""

#     vocab: dict[int, bytes]  # index -> bytes
#     merges: dict[tuple[int, int], int]  # index1,index2 -> new_index


# class BPETokenizer(Tokenizer):
#     """BPE tokenizer given a set of merges and a vocabulary."""

#     def __init__(self, params: BPETokenizerParams):
#         self.params = params

#     def encode(self, string: str) -> list[int]:
#         indices = list(map(int, string.encode("utf-8")))  # @inspect indices
#         # Note: this is a very slow implementation
#         for (
#             pair,
#             new_index,
#         ) in self.params.merges.items():  # @inspect pair, @inspect new_index
#             indices = merge(indices, pair, new_index)  # @stepover
#         return indices

#     def decode(self, indices: list[int]) -> str:
#         bytes_list = list(map(self.params.vocab.get, indices))  # @inspect bytes_list
#         string = b"".join(bytes_list).decode("utf-8")  # @inspect string
#         return string


def pretokenize_by_chunk(
    chunk: str,
    special_tokens: list[str],
) -> list[str]:
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    special_pattern = "|".join(
        re.escape(token)
        for token in sorted(special_tokens, key=len, reverse=True)
        if token
    )
    splits = re.split(special_pattern, chunk) if special_pattern else [chunk]
    return [match.group() for split in splits for match in re.finditer(PAT, split)]


def count_adjacent_pairs(
    indices: tuple[bytes, ...],
) -> dict[tuple[bytes, bytes], int]:
    """Return a dictionary mapping each adjacent pair of tokens in `indices` to the number of times it occurs."""
    counts = defaultdict(int)
    for byte1, byte2 in zip(indices, indices[1:]):
        counts[(byte1, byte2)] += 1
    return counts


def _count_chunk(
    input_path: str | os.PathLike,
    special_tokens: list[str],
    bounds: tuple[int, int],
) -> Counter[str]:
    start, end = bounds
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
    return Counter(pretokenize_by_chunk(chunk, special_tokens))


def count_pretokens(
    input_path: str | os.PathLike,
    special_tokens: list[str],
    num_processes: int = 4,
) -> Counter[str]:
    size = os.path.getsize(input_path)
    count_chunk = partial(_count_chunk, input_path, special_tokens)
    delimiter = max(special_tokens, key=lambda token: len(token), default="")
    if not delimiter or num_processes == 1:
        return count_chunk((0, size))

    chunk_bytes = 8 * 1024 * 1024
    num_chunks = max(num_processes, (size + chunk_bytes - 1) // chunk_bytes)
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_chunks, delimiter.encode("utf-8"))
    if len(boundaries) <= 2:
        return count_chunk((0, size))

    counts = Counter()
    with Pool(processes=min(num_processes, len(boundaries) - 1)) as pool:
        for chunk_counts in pool.imap_unordered(count_chunk, pairwise(boundaries)):
            counts.update(chunk_counts)
    return counts


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    merges: list[tuple[bytes, bytes]] = []  # index1, index2 => merged index
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)}  # index -> bytes
    max_idx = len(vocab)
    for i in range(1, len(special_tokens) + 1):
        vocab[max_idx] = special_tokens[i - 1].encode("utf-8")

    token_cnt = count_pretokens(input_path, special_tokens)

    freq_table = {
        tuple(bytes([b]) for b in k.encode("utf-8")): v for k, v in token_cnt.items()
    }
    pair_cnt = {}
    for key, freq in freq_table.items():
        current_pair = count_adjacent_pairs(key)
        for pair, cnt in current_pair.items():
            if pair not in pair_cnt:
                pair_cnt[pair] = {"cnt": 0, "keys": set()}
            pair_cnt[pair]["cnt"] += cnt * freq
            pair_cnt[pair]["keys"].add(key)
    if not pair_cnt:
        return {}, []

    while len(vocab) < vocab_size:

        pair = max(pair_cnt, key=lambda p: (pair_cnt[p]["cnt"], p))
        new_index = len(vocab)
        vocab[new_index] = pair[0] + pair[1]
        merges.append(pair)
        old_key_set = pair_cnt[pair]["keys"].copy()
        for key in old_key_set:
            merged = []
            i = 0
            while i < len(key):
                if key[i : i + 2] == pair:
                    merged.append(vocab[new_index])
                    i += 2
                else:
                    merged.append(key[i])
                    i += 1
            new_key = tuple(merged)
            old_pairs = count_adjacent_pairs(key)
            new_pairs = count_adjacent_pairs(new_key)

            freq = freq_table.pop(key)
            for old_pair, old_cnt in old_pairs.items():
                pair_cnt[old_pair]["cnt"] -= freq * old_cnt
                pair_cnt[old_pair]["keys"].remove(key)
            for new_pair, new_cnt in new_pairs.items():
                if new_pair not in pair_cnt:
                    pair_cnt[new_pair] = {"cnt": 0, "keys": set()}
                pair_cnt[new_pair]["cnt"] += freq * new_cnt
                pair_cnt[new_pair]["keys"].add(new_key)
            freq_table[new_key] = freq_table.get(new_key, 0) + freq

    return vocab, merges
