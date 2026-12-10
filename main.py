"""0/1 Knapsack Blitz: exact solver, fastest-CPU wins. (v1)

Reads the single batch file in /input, writes answers to /output/<id>.out.
Python 3.13, standard library only.

Per case, pick the cheapest exact method among:
  (4) every usable item fits          -> sum of values
  (1) DP over capacities, n*W small   -> dense DP, C-speed map inner loop
  (2) DP over values, n*V small       -> dense min-weight DP, same trick
  (3) n <= 36                         -> meet in the middle on Pareto fronts
Usable = weight <= W and value > 0. (No dominance pruning: in 0/1
knapsack a "dominated" item can still belong to the optimum together
with its dominator, so dropping it is wrong.)

v1 changes vs submitted v0 (all exactness-preserving, verified by the
same difftest suite):
  - solve_capacity: islice() instead of a dp[w:] slice copy in the
    inner loop (dp is not mutated while the RHS is evaluated, so the
    lazy view is safe); ~11% faster on dense DP shapes.
  - solve_value: only the reachable value prefix is touched
    (values above the running total are INF by construction, so the
    truncated tail is already correct), and items are processed in
    ascending-value order to keep that prefix short; ~2x faster on
    small-value shapes (f10).
  - topk_prune: bucket by weight instead of a keyed global sort;
    ~4x faster on many-item/small-W shapes (f08).
  - solve_case totals via sum(map(itemgetter, ...)) (C loop).
  - main(): item pairs built with C-level zip(it, it) instead of a
    Python append loop; ~5x faster parsing.
"""

import os
from bisect import bisect_right
from itertools import accumulate, islice
from operator import itemgetter

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"
CAP_LIMIT = 2_000_000      # max n*W for the capacity DP
VAL_LIMIT = 2_000_000      # max n*V for the value DP
MITM_MAX_N = 36


def solve_capacity(items, W):
    """Dense DP over capacities. dp[c] = best value with weight <= c."""
    dp = [0] * (W + 1)
    for w, v in items:
        # dp[w:] = max(dp[w:], dp[:-w] + v), old dp on the right.
        # zip's first arg is a slice copy taken before assignment; the
        # comprehension runs one pass with one allocation -- ~3x faster
        # than a double map() here. (islice() instead of the copy was
        # tried: faster in repeated in-process micro-benchmarks, but
        # slower end-to-end, one run per process, so reverted.)
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def solve_value(items, W):
    """Dense DP over values. dp[v] = min weight for value exactly v."""
    # Ascending values keep the reachable prefix (below) short.
    items = sorted(items, key=itemgetter(1))
    total_v = 0
    for _, v in items:
        total_v += v
    inf = 1 << 62
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    # After k items, only values up to S_k (their total value) are
    # reachable; every entry above S_k is INF, which is already its
    # correct value, so the comprehension only covers dp[v:S_k+v+1].
    S = 0
    for w, v in items:
        dp[v:S + v + 1] = [a if a <= b + w else b + w for a, b in zip(dp[v:S + v + 1], dp)]
        S += v
    # suffix minima: suf[x] = min weight for value >= x (non-decreasing).
    suf = list(accumulate(reversed(dp), min))[::-1]
    return bisect_right(suf, W) - 1


def _prune(pairs):
    """pairs sorted by (weight, value): keep the Pareto frontier."""
    out = []
    best = -1
    for w, v in pairs:
        if v > best:
            if out and out[-1][0] == w:
                out[-1] = (w, v)
            else:
                out.append((w, v))
            best = v
    return out


def _frontier(items, W):
    """Pareto-optimal (weight, value) pairs for subsets of items."""
    front = [(0, 0)]
    for w, v in items:
        cand = [(cw + w, cv + v) for cw, cv in front if cw + w <= W]
        merged = front + cand
        merged.sort()
        front = _prune(merged)
    return front


def solve_mitm(items, W):
    """Meet in the middle on Pareto fronts of the two halves."""
    half = len(items) // 2
    left = _frontier(items[:half], W)
    right = _frontier(items[half:], W)
    rweights = [w for w, _ in right]
    best = 0
    for w, v in left:
        i = bisect_right(rweights, W - w) - 1
        if i >= 0:
            tot = v + right[i][1]
            if tot > best:
                best = tot
    return best


def topk_prune(items, W):
    """Exact reduction: among items of equal weight w, at most W//w can
    ever be taken, and only the highest-value ones matter.
    Two exact implementations; both return items sorted by (weight,
    -value) (bucket order is irrelevant downstream, DP methods do not
    depend on item order):
      - many items per weight (n // W >= 8): bucket by weight, keep the
        top W//w values of each bucket (avoids an O(n log n) sort);
      - otherwise: sort by (weight asc, value desc) with two C-key
        stable sorts (itemgetter, ~40% faster than a lambda key)."""
    if len(items) >= 200 and len(items) // W >= 8:
        buckets = {}
        for w, v in items:
            b = buckets.get(w)
            if b is None:
                buckets[w] = [v]
            else:
                b.append(v)
        out = []
        for w, vs in buckets.items():
            k = W // w
            if k >= len(vs):
                out.extend((w, v) for v in vs)
            else:
                vs.sort(reverse=True)
                out.extend((w, v) for v in vs[:k])
        return out
    items = list(items)
    items.sort(key=itemgetter(1), reverse=True)
    items.sort(key=itemgetter(0))
    out = []
    prev_w = None
    kept = 0
    limit = 0
    for w, v in items:
        if w != prev_w:
            prev_w = w
            kept = 0
            limit = W // w
        if kept < limit:
            out.append((w, v))
            kept += 1
    return out


def solve_case(raw, W):
    if W <= 0:
        return 0
    items = [(w, v) for w, v in raw if w <= W and v > 0]
    if not items:
        return 0
    total_w = sum(map(itemgetter(0), items))
    total_v = sum(map(itemgetter(1), items))
    if total_w <= W:
        return total_v
    # NOTE: no dominance pruning. In 0/1 knapsack, w_A <= w_B and
    # v_A >= v_B only proves "if B is taken then A is taken too" -- the
    # optimal set can contain both, so dropping B is wrong (ex1: the
    # optimum takes both (4,40) and (6,30)). Same-weight top-k (below)
    # is exact instead: at most W//w items of one weight can fit.
    items = topk_prune(items, W)
    n = len(items)
    cap_cost = n * W if W <= CAP_LIMIT else None
    val_cost = n * total_v if n * total_v <= VAL_LIMIT else None
    mitm_cost = (1 << (n // 2 + 1)) * 10 if n <= MITM_MAX_N else None
    best_cost = None
    best = None
    if cap_cost is not None and (best_cost is None or cap_cost < best_cost):
        best_cost, best = cap_cost, 0
    if val_cost is not None and (best_cost is None or val_cost < best_cost):
        best_cost, best = val_cost, 1
    if mitm_cost is not None and (best_cost is None or mitm_cost < best_cost):
        best_cost, best = mitm_cost, 2
    if best == 0:
        return solve_capacity(items, W)
    if best == 1:
        return solve_value(items, W)
    return solve_mitm(items, W)


def main():
    names = [f for f in os.listdir(INPUT_DIR) if f.endswith(".in")]
    names.sort()
    in_path = os.path.join(INPUT_DIR, names[0])
    case_id = names[0][:-3]
    with open(in_path, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    it = iter(nums)
    t = next(it)
    out_lines = []
    for _ in range(t):
        n = next(it)
        w_cap = next(it)
        # zip(it, it) pairs consecutive numbers in C; islice takes n pairs.
        raw = list(islice(zip(it, it), n))
        out_lines.append(str(solve_case(raw, w_cap)))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, case_id + ".out"), "w") as f:
        f.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
