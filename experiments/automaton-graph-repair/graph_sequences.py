"""Exact generic joint-DFA counts and uniform conditional rank sampling."""
from functools import lru_cache
import random

import numpy as np


class SequenceSampler:
    def __init__(self, graph):
        self.old = tuple(map(tuple, graph["original_transitions"]))
        self.new = tuple(map(tuple, graph["desired_transitions"]))
        self.initial = graph["initial_state"]
        changed = np.argwhere(np.asarray(self.old) != np.asarray(self.new))
        if len(changed) != 1:
            raise ValueError("Exactly one changed edge is required")
        self.edge = tuple(map(int, changed[0]))

    @staticmethod
    def label(old, new, visited):
        return "target" if old != new else "reconverged" if visited else "never"

    def advance(self, old, new, visited, symbol):
        return self.old[old][symbol], self.new[new][symbol], visited or (old, symbol) == self.edge

    @lru_cache(maxsize=None)
    def count(self, remaining, old, new, visited, partition):
        if remaining == 0:
            return int(partition == "all" or self.label(old, new, visited) == partition)
        return sum(self.count(remaining - 1, *self.advance(old, new, visited, symbol), partition) for symbol in (0, 1))

    def support_count(self, length, partition):
        if length < 0 or partition not in ("target", "never", "reconverged", "all"):
            raise ValueError("Invalid length or partition")
        return self.count(length, self.initial, self.initial, False, partition)

    def unrank(self, rank, length, partition):
        if not 0 <= rank < self.support_count(length, partition):
            raise ValueError("Rank outside conditional support")
        old = new = self.initial
        visited = False
        output = []
        for remaining in range(length - 1, -1, -1):
            zero_state = self.advance(old, new, visited, 0)
            zero_count = self.count(remaining, *zero_state, partition)
            symbol = int(rank >= zero_count)
            if symbol:
                rank -= zero_count
            old, new, visited = self.advance(old, new, visited, symbol)
            output.append(symbol)
        return output

    def sample(self, seed, n, length, partition="all"):
        support = self.support_count(length, partition)
        if n < 0 or n > support:
            raise ValueError(f"Requested{n} unique sequences from support{support}")
        rng = random.Random(int(seed))
        ranks = set()
        for maximum in range(support - n, support):
            draw = rng.randrange(maximum + 1)
            ranks.add(maximum if draw in ranks else draw)
        ordered = sorted(ranks)
        rng.shuffle(ordered)
        return np.asarray([self.unrank(rank, length, partition) for rank in ordered], dtype=np.int64).reshape(n, length)

    def labels(self, symbols):
        result = []
        for row in symbols:
            old = new = self.initial
            visited = False
            for symbol in row:
                old, new, visited = self.advance(old, new, visited, int(symbol))
            result.append(self.label(old, new, visited))
        return np.asarray(result)


def batches(graph, seed, lengths, n):
    sampler = SequenceSampler(graph)
    result = {}
    for length in lengths:
        for offset, partition in enumerate(("target", "never", "reconverged")):
            name = "target" if partition == "target" else "guard_" + partition
            result[f"{name}_{length}"] = sampler.sample(seed + 10 * length + offset, n, length, partition)
    return result
