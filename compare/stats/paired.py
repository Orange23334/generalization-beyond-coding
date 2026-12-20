"""Paired statistics for two agents scored on the same instances.

Every function takes the per-instance scores of agent A and agent B in the benchmark's canonical
instance order (the ``seq`` column of the records file, ``results/README.md``). The order matters: the bootstrap
maps random draws to clusters in order of first appearance, so another order gives another interval
in the last digit.

The quantities are

* the paired difference ``100 * mean(a_i - b_i)``, in points;
* a 95% percentile interval from a paired bootstrap with 20,000 resamples that resamples whole
  clusters of instances sharing a source (a benchmark without clusters resamples instances);
* a two-sided test: the exact McNemar test for right-or-wrong scores, a paired sign-flip test for
  graded scores;
* the verdict: A better if ``p < .05`` and the difference is positive, B better if ``p < .05`` and
  the difference is negative, otherwise no significant difference. The interval is not part of the
  rule.

Two ways to compute a row are provided.

``paper_row`` reproduces the paper's results table digit for digit. The paper's rows were computed
with one of seven combinations of interval and test (``PAPER_METHODS``); which one a benchmark uses
is recorded in ``results/benchmarks.csv``. The differences between them are which random generator
drives the resampling and whether the test enumerates sign patterns or samples them. They are kept
exactly, seeds included, so that the printed numbers can be recomputed.

``unified_row`` applies ONE method to every benchmark: the cluster bootstrap with Python's generator
(seed 20260923), the exact McNemar test for 0/1 scores and a sign-flip test otherwise (exact where
that is feasible). Where a benchmark's own method differs, its cells can differ from the printed
table in the last digit (see ``results/README.md``). Use it for new comparisons.

Only the three numpy-based paper methods need numpy; everything else is standard library.
"""
import collections
import itertools
import itertools as _it
import math
import random
from decimal import Decimal, ROUND_HALF_UP

try:
    import numpy as np
except ImportError:  # only three of the paper's per-benchmark methods need numpy
    np = None

EPS = 1e-9                       # win / tie tolerance for graded scores
ALPHA = 0.05

DEFAULT_METHOD = 'bootstrap+mcnemar'
PAPER_METHODS = (
    'bootstrap+mcnemar',                            # cluster bootstrap (Python generator); exact McNemar
    'bootstrap+signflip_exact',                     # same interval; exact sign-flip on integer differences
    'bootstrap+signflip_cluster_exact',             # same interval; exact sign-flip over cluster sums
    'numpy_bootstrap+signflip_mc',                  # instance bootstrap and sampled sign-flip, numpy generators
    'numpy_cluster_bootstrap+signflip_cluster_mc',  # cluster bootstrap and sampled cluster sign-flip, one numpy generator
    'numpy_cluster_concat_bootstrap+mcnemar',       # cluster bootstrap on concatenated instances, numpy; exact McNemar
    'stratified_bootstrap+signflip_mc',             # macro mean over strata, stratified bootstrap; sampled sign-flip
)
NUMPY_METHODS = tuple(m for m in PAPER_METHODS if m.startswith('numpy_'))


# ------------------------------------------------------------------ tests
def mcnemar_p(b, c):
    """Exact two-sided McNemar test on the discordant counts b (only A right) and c (only B right)."""
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def signflip_exact_int(diffs):
    """Exact two-sided paired sign-flip test for integer per-instance differences.

    All sign patterns are enumerated by dynamic programming over the reachable sums. Used for scores
    such as CRAG's truthfulness in {-1, 0, +1}, which are not right-or-wrong.
    """
    assert all(abs(d - round(d)) < 1e-12 for d in diffs)
    a = [abs(int(round(d))) for d in diffs if round(d) != 0]
    obs = abs(sum(int(round(d)) for d in diffs))
    dist = {0: 1}
    for x in a:
        nd = collections.defaultdict(int)
        for s, c in dist.items(): nd[s + x] += c; nd[s - x] += c
        dist = nd
    return sum(c for s, c in dist.items() if abs(s) >= obs) / 2 ** len(a)


def signflip_cluster_exact(cd, cm, cl):
    """Exact two-sided sign-flip test on cluster-summed differences: every one of the 2^G sign patterns
    of the G clusters is enumerated. Returns (p, number of clusters, number of patterns at least as
    extreme as the observed one). Feasible for a small number of clusters (OOLONG has eight)."""
    g = collections.OrderedDict()
    for a, b, c in zip(cd, cm, cl):
        g[c] = g.get(c, 0.0) + (a - b)
    sm = list(g.values()); obs = abs(sum(sm))
    hits = sum(1 for s in _it.product((-1, 1), repeat=len(sm)) if abs(sum(x * v for x, v in zip(s, sm))) >= obs - 1e-12)
    return hits / 2 ** len(sm), len(sm), hits


def sign_flip_p(cdx, cmp, clusters=None, B=20000, seed=7):
    """Two-sided paired sign-flip test with B sampled sign patterns (Python generator), on the
    per-instance differences or, when clusters are given, on the cluster-summed differences."""
    rnd = random.Random(seed)
    diffs = [a - b for a, b in zip(cdx, cmp)]
    if clusters is None: sums = diffs
    else:
        g = collections.defaultdict(float)
        for d, c in zip(diffs, clusters): g[c] += d
        sums = list(g.values())
    obs = abs(sum(sums))
    cnt = 0
    for _ in range(B):
        s = sum(x if rnd.random() < 0.5 else -x for x in sums)
        if abs(s) >= obs - 1e-12: cnt += 1
    return (cnt + 1) / (B + 1)


# ------------------------------------------------------------------ intervals
def boot_py(cdx, cmp, clusters=None, B=20000, seed=20260923):
    """Paired cluster bootstrap of the difference in points.

    Whole clusters are drawn with replacement (without ``clusters`` every instance is its own
    cluster); the statistic of a resample is the ratio estimator
    ``100 * sum(differences in the drawn clusters) / sum(sizes of the drawn clusters)``.
    Returns (difference, lower bound, upper bound, number of clusters); the bounds are the sorted
    resample values at index ``int(0.025 * B)`` and ``int(0.975 * B) - 1``.
    """
    rnd = random.Random(seed)
    diffs = [a - b for a, b in zip(cdx, cmp)]
    if clusters is None:
        groups = [[i] for i in range(len(diffs))]
    else:
        g = collections.defaultdict(list)
        for i, c in enumerate(clusters): g[c].append(i)
        groups = list(g.values())
    gs = [(sum(diffs[i] for i in grp), len(grp)) for grp in groups]
    G = len(gs); st = []
    for _ in range(B):
        s = 0.0; m = 0
        for _ in range(G):
            a, l = gs[rnd.randrange(G)]; s += a; m += l
        st.append(100 * s / m)
    st.sort()
    return 100 * sum(diffs) / len(diffs), st[int(0.025 * B)], st[int(0.975 * B) - 1], G


def gisa_stats(x, y):
    """The GISA row: instance bootstrap with ``numpy.random.default_rng(20260923)`` (20,000 resamples,
    ``numpy.percentile`` bounds) and a sign-flip test over instances, exact for 20 or fewer instances
    and otherwise 200,000 sampled patterns from ``default_rng(7)``. Scores are scaled to 0-100 first.
    Returns (mean A, mean B, difference, lower, upper, p, description of the test)."""
    x = np.asarray(x, float) * 100; y = np.asarray(y, float) * 100; d = x - y; n = len(d)
    rng = np.random.default_rng(20260923); bs = d[rng.integers(0, n, size=(20000, n))].mean(1)
    obs = abs(d.sum())
    if n <= 20:
        Sg = np.array(list(itertools.product((-1.0, 1.0), repeat=n))); p = float((np.abs(Sg @ d) >= obs - 1e-9).mean()); how = f'exact ({2 ** n})'
    else:
        rng2 = np.random.default_rng(7); T = np.empty(200000)
        for i in range(0, 200000, 20000):
            T[i:i + 20000] = np.abs((rng2.choice([-1.0, 1.0], size=(20000, n)) * d).sum(1))
        p = float((T >= obs - 1e-9).mean()); how = 'Monte Carlo (200000, seed 7)'
    return float(x.mean()), float(y.mean()), float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), p, how


def cluster_stats_numpy(cd, cm, cl):
    """The InsightBench row: cluster bootstrap (ratio estimator, clusters in sorted label order) and a
    sign-flip test on the cluster sums with 200,000 sampled patterns, both drawn from ONE
    ``numpy.random.default_rng(7)`` in this order. Scores are scaled to 0-100 first.
    Returns (mean A, mean B, difference, lower, upper, p, number of clusters)."""
    x = np.array(cd) * 100; y = np.array(cm) * 100; d = x - y
    clv = list(cl); u = sorted(set(clv)); grp = [np.array([i for i, c in enumerate(clv) if c == k]) for k in u]
    rng = np.random.default_rng(7); sz = np.array([len(g) for g in grp]); sm = np.array([d[g].sum() for g in grp])
    pk = rng.integers(0, len(u), size=(20000, len(u))); bs = sm[pk].sum(1) / sz[pk].sum(1)
    T = np.abs((rng.choice([-1.0, 1.0], size=(200000, len(u))) * sm).sum(1)); p = float((T >= abs(sm.sum()) - 1e-9).mean())
    return float(x.mean()), float(y.mean()), float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), p, len(u)


def cluster_concat_ci_numpy(cd, cm, cl):
    """The FrontierScience row: cluster bootstrap with ``numpy.random.default_rng(7)`` in which the
    instances of the drawn clusters are concatenated and the two means are subtracted (clusters in
    sorted label order; right-or-wrong scores). Returns (lower, upper, number of clusters)."""
    a = np.array([int(v) for v in cd]); b = np.array([int(v) for v in cm])
    c = np.array(cl); uc = sorted(set(cl)); idx = {k: np.where(c == k)[0] for k in uc}
    rng = np.random.default_rng(7); ds = []
    for _ in range(20000):
        pk = rng.integers(0, len(uc), len(uc)); ii = np.concatenate([idx[uc[k]] for k in pk]); ds.append(100 * (a[ii].mean() - b[ii].mean()))
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), len(uc)


def stratified_macro_stats(strata, cd, cm, B=20000):
    """The BRIGHT row: the score of an agent is the macro mean over strata (BRIGHT's domains) of the
    mean within the stratum; the interval is a stratified bootstrap of the macro difference that
    resamples instances within each stratum with ``random.Random(1)``.
    Returns (macro mean A, macro mean B, difference, lower, upper, number of strata)."""
    dom = collections.defaultdict(list)
    for i, s in enumerate(strata): dom[s].append(i)
    def macro(sel, which):
        return sum(sum(which[i] for i in v) / len(v) for v in sel.values()) / len(sel)
    est = 100 * (macro(dom, cd) - macro(dom, cm))
    rnd = random.Random(1); st = []
    for _ in range(B):
        s = {d: [v[rnd.randrange(len(v))] for _ in v] for d, v in dom.items()}
        st.append(100 * (macro(s, cd) - macro(s, cm)))
    st.sort(); lo, hi = st[int(.025 * B)], st[int(.975 * B) - 1]
    return 100 * macro(dom, cd), 100 * macro(dom, cm), est, lo, hi, len(dom)


# ------------------------------------------------------------------ wins, verdict
def wins(cd, cm):
    """(instances on which A scores strictly higher, instances on which B does), with a tolerance of
    1e-9. For right-or-wrong scores these are the two discordant counts of the McNemar test."""
    return (sum(1 for a, b in zip(cd, cm) if a > b + EPS), sum(1 for a, b in zip(cd, cm) if b > a + EPS))


def verdict(p, delta, alpha=ALPHA):
    """'a' if A is significantly better, 'b' if B is, 'none' otherwise. Uses p and the sign of the
    difference only; the interval is not part of the rule."""
    return 'a' if float(p) < alpha and float(delta) > 0 else ('b' if float(p) < alpha and float(delta) < 0 else 'none')


# ------------------------------------------------------------------ one row
def _need_numpy(method):
    if np is None:
        raise RuntimeError("method %r needs numpy; install numpy or use the unified method" % method)


def paper_row(cd, cm, cl=None, strata=None, method=DEFAULT_METHOD):
    """One row of the paper's table with the benchmark's own method (one of ``PAPER_METHODS``).

    cd, cm: scores of A and B in canonical order; cl: cluster label per instance or None;
    strata: stratum label per instance (only for the stratified method).
    Returns a dict: n, mean_a, mean_b, delta, ci_lo, ci_hi, p, wins_a, wins_b, n_clusters, method.
    Means, difference and bounds are in points (scores times 100).
    """
    if method not in PAPER_METHODS:
        raise ValueError("unknown method %r (known: %s)" % (method, ', '.join(PAPER_METHODS)))
    cd = [float(v) for v in cd]; cm = [float(v) for v in cm]; n = len(cd)
    co, po = wins(cd, cm)
    mc, mp = 100 * sum(cd) / n, 100 * sum(cm) / n; delta = 100 * sum(a - b for a, b in zip(cd, cm)) / n
    interval, test = method.split('+')
    if interval == 'bootstrap':
        _, lo, hi, G = boot_py(cd, cm, cl)
    elif interval == 'numpy_bootstrap':
        _need_numpy(method)
        mc, mp, delta, lo, hi, p, _ = gisa_stats(cd, cm); G = n
    elif interval == 'numpy_cluster_bootstrap':
        _need_numpy(method)
        mc, mp, delta, lo, hi, p, G = cluster_stats_numpy(cd, cm, cl)
    elif interval == 'numpy_cluster_concat_bootstrap':
        _need_numpy(method)
        lo, hi, G = cluster_concat_ci_numpy(cd, cm, cl)
    elif interval == 'stratified_bootstrap':
        mc, mp, delta, lo, hi, G = stratified_macro_stats(strata, cd, cm)
    if test == 'mcnemar': p = mcnemar_p(co, po)
    elif test == 'signflip_exact': p = signflip_exact_int([a - b for a, b in zip(cd, cm)])
    elif test == 'signflip_cluster_exact': p = signflip_cluster_exact(cd, cm, cl)[0]
    elif test == 'signflip_mc' and interval == 'stratified_bootstrap': p = sign_flip_p(cd, cm)
    return dict(n=n, mean_a=mc, mean_b=mp, delta=delta, ci_lo=lo, ci_hi=hi, p=p, wins_a=co, wins_b=po, n_clusters=G, method=method)


def unified_row(cd, cm, cl=None, B=20000, seed=20260923):
    """One row with the single method for every benchmark.

    Interval: ``boot_py`` (cluster bootstrap when ``cl`` is given). Test: exact McNemar when every
    score is 0 or 1; otherwise a sign-flip test: over clusters when ``cl`` is given (exact for 20
    or fewer clusters, else sampled), over instances otherwise (exact for integer differences, else
    sampled). Returns the same dict as ``paper_row``; ``method`` names the test that was chosen.
    """
    cd = [float(v) for v in cd]; cm = [float(v) for v in cm]; n = len(cd)
    _, lo, hi, G = boot_py(cd, cm, cl, B=B, seed=seed); d = [a - b for a, b in zip(cd, cm)]
    binary = all(v in (0.0, 1.0) for v in cd + cm)
    co = sum(1 for x in d if x > 1e-9); po = sum(1 for x in d if x < -1e-9)
    if binary: p, test = mcnemar_p(co, po), 'mcnemar'
    elif cl and len(set(cl)) <= 20: p, test = signflip_cluster_exact(cd, cm, cl)[0], 'signflip_cluster_exact'
    elif cl: p, test = sign_flip_p(cd, cm, cl), 'signflip_cluster_mc'
    elif all(abs(x - round(x)) < 1e-12 for x in d): p, test = signflip_exact_int(d), 'signflip_exact'
    else: p, test = sign_flip_p(cd, cm), 'signflip_mc'
    return dict(n=n, mean_a=100 * sum(cd) / n, mean_b=100 * sum(cm) / n, delta=100 * sum(d) / n, ci_lo=lo, ci_hi=hi, p=p,
                wins_a=co, wins_b=po, n_clusters=G, method='bootstrap+' + test)


# ------------------------------------------------------------------ printing
def hu(x, nd=1):
    """Round half up on the unrounded value (never round twice)."""
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def fmt_p(p):
    """p as the paper prints it: '<.001', three decimals below .01, else two; no leading zero."""
    if p < .001: return '<.001'
    if p < .01: return str(hu(p, 3)).lstrip('0')
    s = str(hu(p, 2)); return s if s.startswith('1') else s.lstrip('0')


def fmt_signed(v):
    """A difference or bound as the paper prints it: one decimal, explicit sign, '0.0' for zero."""
    if abs(hu(v)) == 0: return '0.0'
    return ('+' if v > 0 else ('-' if v < 0 else '')) + str(abs(hu(v)))


def cells(r):
    """The printed cells of a row: [n, mean A, mean B, difference, lower, upper, p]."""
    return [str(r['n']), str(hu(r['mean_a'])), str(hu(r['mean_b'])), fmt_signed(r['delta']), fmt_signed(r['ci_lo']),
            fmt_signed(r['ci_hi']), fmt_p(r['p'])]
