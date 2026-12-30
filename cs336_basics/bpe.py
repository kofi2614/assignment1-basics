import argparse
import json
import os
import string
import sys
import time
from abc import ABC
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import count, pairwise
from multiprocessing import Pool, active_children, set_start_method
from pathlib import Path
from threading import Event
from typing import BinaryIO

import psutil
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


PRETOKEN_PATTERN = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def pretokenize_by_chunk(
    chunk: str,
    special_tokens: list[str],
) -> list[str]:
    special_pattern = "|".join(
        re.escape(token)
        for token in sorted(special_tokens, key=len, reverse=True)
        if token
    )
    splits = re.split(special_pattern, chunk) if special_pattern else [chunk]
    return [match.group() for split in splits for match in PRETOKEN_PATTERN.finditer(split)]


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
    while pair_cnt and len(vocab) < vocab_size:
        pair = max(pair_cnt, key=lambda p: (pair_cnt[p]["cnt"], p))
        if pair_cnt[pair]["cnt"] == 0:
            break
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


def gpt2_byte_alphabet() -> list[str]:
    # GPT-2 maps whitespace and nonprinting bytes to printable characters above U+00FF.
    extra = count(256)
    return [
        chr(b) if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255 else chr(next(extra))
        for b in range(256)
    ]


def save_bpe(output_path: Path, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]]) -> None:
    alphabet = gpt2_byte_alphabet()

    def encode_token(token: bytes) -> str:
        return "".join(alphabet[b] for b in token)

    token_ids = {encode_token(token): idx for idx, token in vocab.items()}
    with (output_path / "vocab.json").open("w", encoding="utf-8") as f:
        json.dump(token_ids, f, ensure_ascii=False, indent=2)
    with (output_path / "merges.txt").open("w", encoding="utf-8") as f:
        for left, right in merges:
            f.write(f"{encode_token(left)} {encode_token(right)}\n")


def _monitor_memory(stop: Event, start: float) -> int:
    parent = psutil.Process()
    peak_rss = 0
    next_report = 10
    while True:
        rss = parent.memory_info().rss
        for worker in active_children():
            try:
                rss += psutil.Process(worker.pid).memory_info().rss
            except psutil.NoSuchProcess:
                continue
        peak_rss = max(peak_rss, rss)
        elapsed = time.perf_counter() - start
        if elapsed >= next_report:
            print(
                f"Elapsed {elapsed:.0f}s | RSS {rss / 2**20:.1f} MiB | Peak {peak_rss / 2**20:.1f} MiB",
                file=sys.stderr,
                flush=True,
            )
            next_report += 10
        if stop.wait(0.1):
            return max(peak_rss, parent.memory_info().rss)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer.")
    parser.add_argument(
        "--input_path",
        "--input-path",
        required=True,
        help="Path to the UTF-8 training text.",
    )
    parser.add_argument(
        "--vocab_size",
        "--vocab-size",
        required=True,
        type=int,
        help="Target vocabulary size including special tokens.",
    )
    parser.add_argument(
        "--output_path",
        "--output-path",
        required=True,
        type=Path,
        help="Directory for vocab.json, merges.txt, and stats.json.",
    )
    args = parser.parse_args()

    special_tokens = ["<|endoftext|>"]
    if not os.path.isfile(args.input_path):
        parser.error(f"Training file not found: {args.input_path}")
    if args.vocab_size < 256 + len(special_tokens):
        parser.error(
            "Vocabulary size must include 256 byte tokens and one special token (minimum 257)."
        )

    output = args.output_path
    try:
        output.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        parser.error(str(exc))
    for name in ("vocab.json", "merges.txt", "stats.json"):
        if (output / name).exists() and (output / name).samefile(args.input_path):
            parser.error(f"Output would overwrite the training file: {output / name}")

    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        start = time.perf_counter()
        monitor = executor.submit(_monitor_memory, stop, start)
        try:
            vocab, merges = train_bpe(args.input_path, args.vocab_size, special_tokens)
        finally:
            elapsed = time.perf_counter() - start
            stop.set()
        peak_mib = monitor.result() / 2**20

    longest_id = max(vocab, key=lambda idx: len(vocab[idx]))
    longest = vocab[longest_id]
    save_bpe(output, vocab, merges)
    stats = {
        "vocab_size": len(vocab),
        "num_merges": len(merges),
        "longest_token_id": longest_id,
        "longest_token": longest.decode("utf-8", errors="backslashreplace"),
        "longest_token_bytes": len(longest),
        "training_seconds": elapsed,
        "sampled_peak_rss_mib": peak_mib,
    }
    with (output / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"Trained a vocabulary of {len(vocab)} tokens with {len(merges)} merges.")
    print(f"Longest token (ID {longest_id}, {len(longest)} bytes): {stats['longest_token']!r}")
    print(f"Training time: {elapsed:.2f}s | Sampled peak RSS including workers: {peak_mib:.1f} MiB")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    # Avoid forking while the memory monitor thread is running.
    set_start_method("spawn")
    main()
