"""Whole-percent rounding of the failure map (Figure 4): the two functions are shared by the figure and by the
summary that `explain/aggregate.py` prints."""


def shown_pct(k, n):
    """Exact half-up rounding on the counts (1/8 -> 13, 7/8 -> 88), no float ties."""
    k, n = int(k), int(n)
    return (200 * k + n) // (2 * n) if n else 0


def lr_shares(v):
    """Largest-remainder rounding of the five group shares of one agent on one row, on exact integers, so they sum to 100.
    Floor of 100*k/n for every group; a non-zero count is shown as at least 1% (a tinted cell never prints 0%); the points still
    missing go to the largest remainders among the other cells (ties: larger count, then earlier group); if the 1% floor overshoots,
    the cells with the smallest remainders give a point back (never below 1%)."""
    k = [int(x) for x in v]; n = sum(k)
    if n == 0: return [0] * len(k)
    fl = [100 * x // n for x in k]; rem = [100 * x % n for x in k]
    sh = [max(f, 1) if x > 0 else 0 for f, x in zip(fl, k)]
    free = [j for j in range(len(k)) if sh[j] == fl[j]]          # cells not lifted to the 1% floor
    d = 100 - sum(sh)
    if d > 0:
        for j in sorted(free, key=lambda j: (-rem[j], -k[j], j))[:d]: sh[j] += 1
    elif d < 0:
        give = sorted([j for j in free if sh[j] > 1], key=lambda j: (rem[j], k[j], -j))
        assert len(give) >= -d
        for j in give[:-d]: sh[j] -= 1
    assert sum(sh) == 100 and all((x > 0) == (y > 0) for x, y in zip(k, sh)), (k, sh)
    return sh
