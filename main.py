# SPDX-License-Identifier: MIT
"""Exact minimum set cover: bitmask branch-and-bound.

Preprocess: drop empty/duplicate/dominated subsets. Upper bound from several
deterministic greedy passes. Search branches on the uncovered element with
the fewest covering subsets, prunes with a packing lower bound (elements no
two of which share a subset each need their own subset) plus a size bound,
and memoises visited uncovered masks at their best depth.
Reads the sole /input/*.in file, writes /output/<id>.out.
"""
import os
import sys
from bisect import bisect_left


def solve_one(universe, subsets):
    full = (1 << universe) - 1
    masks = []
    seen = set()
    for m in subsets:
        if m and m not in seen:
            seen.add(m)
            masks.append(m)
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # Drop dominated subsets (a subset of another never helps a minimum cover
    # counted only by cardinality).
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        dominated = False
        for k in kept:
            if m & ~k == 0:
                dominated = True
                break
        if not dominated:
            kept.append(m)
    masks = kept
    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    # prefix sums of largest sizes for the size lower bound
    size_prefix = [0]
    for s in sizes:
        size_prefix.append(size_prefix[-1] + s)

    def size_lb(bits):
        # smallest k with sum of k largest subset sizes >= bits
        return bisect_left(size_prefix, bits)

    # element -> subsets covering it
    covering = [[] for _ in range(universe)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            covering[b.bit_length() - 1].append(i)
            mm ^= b
    # conflict mask per element: elements sharing some subset with it
    conflict = [0] * universe
    for e in range(universe):
        c = 0
        for i in covering[e]:
            c |= masks[i]
        conflict[e] = c

    def greedy(order_bias):
        uncovered = full
        count = 0
        while uncovered:
            best = -1
            best_gain = -1
            for i, m in enumerate(masks):
                gain = (m & uncovered).bit_count()
                if order_bias and gain:
                    gain = gain * 64 - (i % order_bias)
                if gain > best_gain:
                    best_gain = gain
                    best = i
            if best_gain <= 0:
                return 10 ** 9
            uncovered &= ~masks[best]
            count += 1
        return count

    best = min(greedy(0), greedy(7), greedy(13))
    if best <= size_lb(universe):
        return best

    memo = {}
    sys.setrecursionlimit(10000)

    def packing_lb(uncovered):
        # Greedy maximal set of uncovered elements pairwise sharing no subset.
        count = 0
        rest = uncovered
        while rest:
            # pick element with smallest conflict intersection (cheap heuristic:
            # lowest set bit first is usually fine; try a few candidates)
            b = rest & -rest
            e = b.bit_length() - 1
            count += 1
            rest &= ~conflict[e]
        return count

    def dfs(uncovered, depth):
        nonlocal best
        if not uncovered:
            if depth < best:
                best = depth
            return
        bits = uncovered.bit_count()
        lb = size_lb(bits)
        if depth + lb >= best:
            return
        prev = memo.get(uncovered)
        if prev is not None and prev <= depth:
            return
        memo[uncovered] = depth
        if depth + lb + 3 >= best and depth + packing_lb(uncovered) >= best:
            return
        # Branch on uncovered element with fewest covering subsets.
        chosen = None
        chosen_opts = None
        rest = uncovered
        while rest:
            b = rest & -rest
            e = b.bit_length() - 1
            rest ^= b
            opts = covering[e]
            if chosen_opts is None or len(opts) < len(chosen_opts):
                chosen = e
                chosen_opts = opts
                if len(opts) <= 2:
                    break
        # Try subsets covering the most uncovered first.
        ordered = sorted(chosen_opts,
                           key=lambda i: -(masks[i] & uncovered).bit_count())
        for i in ordered:
            dfs(uncovered & ~masks[i], depth + 1)
            if depth + lb >= best:
                return

    dfs(full, 0)
    return best


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(input_dir)[0]
    with open(os.path.join(input_dir, name), "rb") as f:
        data = list(map(int, f.read().split()))
    out = []
    pos = 0
    if data:
        t = data[0]
        pos = 1
        for _ in range(t):
            if pos >= len(data):
                break
            universe = data[pos]
            m = data[pos + 1]
            pos += 2
            subsets = []
            for _ in range(m):
                k = data[pos]
                pos += 1
                mask = 0
                for j in range(k):
                    mask |= 1 << data[pos + j]
                pos += k
                subsets.append(mask)
            out.append(str(solve_one(universe, subsets)))
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, name[:-3] + ".out"), "w") as f:
        f.write("\n".join(out) + ("\n" if out else ""))


main()
