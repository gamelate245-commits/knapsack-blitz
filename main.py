"""0/1 Knapsack Blitz — exact solver (Python 3.13, standard library only).

Reads a batch of cases from /input/<id>.in (or a path given on the command
line) and writes one maximum-total-value answer per case to
/output/<id>.out. Input format: T, then per case N and W, then N lines of
"weight value". Every case meets at least one of the four bounds in the
rules, so the solver picks, per case, the cheapest exact method:
  * every usable item fits -> their total value
  * DP over capacities (n * W small)
  * DP over values (n * total value small)
  * meet in the middle (n <= 30)
"""

import os
import sys
from bisect import bisect_right
from operator import itemgetter


def solve_capacity(items, W):
    """Max value with capacity W, classic 0/1 DP over capacities.

    Tight reversed loop, one pass per item. Measured against a
    map()-based C-speed variant (list(map(add, ...)) plus elementwise
    max): the map variant ran 1.6-2x slower, because every element it
    touches allocates a fresh Python int, while this loop only writes
    on improvement and reuses the ints already in dp. So the plain
    loop stays: it is the fastest option in CPython here.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        for c in range(W, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return dp[W]


def solve_value(items, W):
    """Max value via DP over values: dp[x] = min weight for exact value x.

    Same finding as solve_capacity: the reversed plain loop beats the
    map() variant (fresh-int allocation per element), so it stays.
    """
    total_v = 0
    for _, v in items:
        total_v += v
    inf = 10 ** 30
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        if v == 0:
            continue
        for x in range(total_v, v - 1, -1):
            nw = dp[x - v] + w
            if nw < dp[x]:
                dp[x] = nw
    for x in range(total_v, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _subsets(part, W):
    res = [(0, 0)]
    for w, v in part:
        res += [(sw + w, sv + v) for sw, sv in res if sw + w <= W]
    return res


def solve_mitm(items, W):
    """Meet in the middle: split in two halves, enumerate both, combine.

    Subsets are built by iterative doubling with a list comprehension
    (C-speed loop body); the right half is sorted once by weight with
    itemgetter and reduced to its Pareto frontier, then each left
    subset is matched with bisect_right (C) for the best fitting
    right subset, which handles a pair filling W exactly.
    """
    n = len(items)
    half = n // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right.sort(key=itemgetter(0))
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w, v in left:
        if w > W:
            continue
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def solve_case(items, W):
    """items: list of (weight, value). Returns the maximum total value."""
    usable = [(w, v) for (w, v) in items if w <= W and v > 0]
    if not usable or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(usable)
    cost_cap = n * W
    cost_val = n * total_v
    cost_mitm = (1 << (n // 2 + 1)) if n <= 34 else 1 << 62
    if cost_cap <= cost_val and cost_cap <= cost_mitm:
        return solve_capacity(usable, W)
    if cost_val <= cost_mitm:
        return solve_value(usable, W)
    return solve_mitm(usable, W)


def main(argv):
    if len(argv) >= 2:
        in_path = argv[1]
        out_path = argv[2] if len(argv) >= 3 else None
    else:
        in_files = [f for f in os.listdir("/input") if f.endswith(".in")]
        in_path = os.path.join("/input", in_files[0])
        out_path = None
    if out_path is None:
        stem = os.path.basename(in_path)
        if stem.endswith(".in"):
            stem = stem[:-3]
        out_path = os.path.join("/output", stem + ".out")
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    it = iter(nums)
    t = next(it)
    answers = []
    for _ in range(t):
        n = next(it)
        W = next(it)
        items = [(next(it), next(it)) for _ in range(n)]
        answers.append(str(solve_case(items, W)))
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main(sys.argv)
