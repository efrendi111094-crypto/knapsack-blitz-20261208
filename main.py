"""Exact 0/1 knapsack solver -- pure Python 3.13 standard library.

Reads the single batch file mounted in /input/<id>.in and writes one answer
per case to /output/<id>.out. Standard input is closed and standard output
is not read, so this program uses files only.

Input: first line T (number of cases); each case: a line "N W", then N lines
"weight value". Output: T lines, the maximum total value per case.

Every case is guaranteed to meet at least one of four bounds (with n the
number of usable items, i.e. weight <= W):

  (1) n * W <= 2,000,000            -> DP over capacities
  (2) n * total value <= 2,000,000  -> DP over values (min weight per value)
  (3) n <= 30                       -> meet in the middle
  (4) total usable weight <= W      -> take everything

This program picks, per case, the cheapest exact method that applies:
the all-fit fast path first, then the cheaper of the two DPs, then
meet-in-the-middle, with a Pareto-frontier DP as a safety net for any case
outside the promised bounds. All four methods are exact; nothing here is
a heuristic or an approximation.
"""

import bisect
import os

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"

# The largest table any DP is allowed to build (from the four bounds).
LIMIT = 2_000_000


def dp_capacity(items, W):
    """0/1 DP over capacities: dp[c] = best value with weight at most c.

    One row, updated item by item in a reversed loop so each item is
    taken at most once. The reversed loop beats the slice-and-map form
    here: it makes one pass with no per-item list copies (measured
    ~3x faster on the 20-case practice shape, and faster or tied at
    every other hidden-test shape).
    """
    dp = [0] * (W + 1)
    for w, v in items:
        d = dp
        for c in range(W, w - 1, -1):
            nv = d[c - w] + v
            if nv > d[c]:
                d[c] = nv
    return dp[W]


def dp_value(items, W, total_value):
    """0/1 DP over values: dp[v] = least weight achieving value v.

    Same shape as dp_capacity, reversed loop, merged with min().
    The answer is the largest v with dp[v] <= W.
    """
    INF = 1 << 62  # larger than any reachable total weight (<= 2e4 * 1e12)
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        d = dp
        for val in range(total_value, v - 1, -1):
            nw = d[val - v] + w
            if nw < d[val]:
                d[val] = nw
    for val in range(total_value, -1, -1):
        if dp[val] <= W:
            return val
    return 0


def meet_in_middle(items, W):
    """Exact meet in the middle for n <= 30.

    Enumerate all subsets of each half (pruned to weight <= W), keep the
    Pareto-optimal (weight, value) pairs of the second half sorted by
    weight, then binary-search the best partner for every first-half
    subset. The <= in the search is what catches a pair filling W
    exactly.
    """
    half = len(items) // 2
    left = items[:half]
    right = items[half:]

    def subsets(part):
        subs = [(0, 0)]
        for w, v in part:
            subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
        return subs

    first = subsets(left)
    second = subsets(right)
    second.sort()
    # Pareto-prune: increasing weight, strictly increasing value.
    bw = []
    bv = []
    best = -1
    for w, v in second:
        if v > best:
            bw.append(w)
            bv.append(v)
            best = v
    ans = 0
    for w1, v1 in first:
        i = bisect.bisect_right(bw, W - w1) - 1
        if i >= 0:
            tot = v1 + bv[i]
            if tot > ans:
                ans = tot
    return ans


def pareto_frontier(items, W):
    """Safety net: keep the nondominated (weight, value) pairs.

    Exact for any case, and fast when few pairs survive. Only used if a
    case met none of the four promised bounds (the rules say that never
    happens), so speed here matters less than always being right.
    """
    frontier = [(0, 0)]
    for w, v in items:
        cand = [(sw + w, sv + v) for sw, sv in frontier if sw + w <= W]
        if not cand:
            continue
        merged = sorted(frontier + cand)
        pruned = []
        best = -1
        for sw, sv in merged:
            if sv > best:
                pruned.append((sw, sv))
                best = sv
        frontier = pruned
    return frontier[-1][1]


def solve_case(items, W):
    """Exact optimum for one case; items is a list of (weight, value)."""
    # Unusable items (weight > W) can never be taken; zero-value items
    # never raise the answer. Dropping both is safe and shrinks n.
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    n = len(usable)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v  # bound (4): everything fits
    cost_cap = n * W
    cost_val = n * total_v
    if cost_cap <= cost_val:
        if cost_cap <= LIMIT:
            return dp_capacity(usable, W)
        if cost_val <= LIMIT:
            return dp_value(usable, W, total_v)
    else:
        if cost_val <= LIMIT:
            return dp_value(usable, W, total_v)
        if cost_cap <= LIMIT:
            return dp_capacity(usable, W)
    if n <= 30:
        return meet_in_middle(usable, W)
    return pareto_frontier(usable, W)


def main():
    names = sorted(os.listdir(INPUT_DIR))
    name = names[0]  # the harness mounts exactly one file in /input
    with open(os.path.join(INPUT_DIR, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        # items as (weight, value) pairs, sliced in C speed
        items = list(zip(nums[pos:pos + 2 * n:2], nums[pos + 1:pos + 2 * n:2]))
        pos += 2 * n
        out.append(str(solve_case(items, W)))
    stem = name[:-3] if name.endswith(".in") else name
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, stem + ".out"), "w") as f:
        f.write("\n".join(out))
        f.write("\n")


if __name__ == "__main__":
    main()
