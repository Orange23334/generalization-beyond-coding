"""Model cost of agent B relative to agent A, per benchmark and by outcome.

Input per benchmark: a list of paired instances, each a dict with the scores ``a`` and ``b`` and the
model cost in USD ``cost_a`` and ``cost_b`` (``None`` where a run has no token counts). Instances
without a cost on either side are left out of every ratio.

Definitions (those of the paper's cost column and cost-by-outcome table):

* outcome groups, right-or-wrong benchmarks: both right / only A right / only B right / both wrong,
  where right means a score of exactly 1.0 (on CRAG: truthfulness +1);
  graded benchmarks: A higher / B higher / equal scores;
* a cell is B's cost summed over the group divided by A's cost summed over the group (a ratio of
  sums), with the number of instances;
* pooled cells are the same ratio of sums over all right-or-wrong benchmarks, and over all graded ones;
* the cost ratio of a benchmark (``cost_ratio``) is the ratio of sums on the instances both agents
  answer correctly (``both_right``), on those where both scores are at least 0.5 (``both_half``), or
  on all paired instances (``all_pairs``); the rule of each benchmark is in ``results/benchmarks.csv``;
* the whole-set ratio uses all paired instances with a cost.

Ratios are rounded once, half up, from the unrounded value.
"""
import math
from decimal import Decimal, ROUND_HALF_UP

GB = ["both right", "only A right", "only B right", "both wrong"]
GC = ["A higher", "B higher", "equal scores"]
COST_RULES = ("both_right", "both_half", "all_pairs")


def q(x, nd=2):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def group(graded, x):
    """Outcome group of one paired instance."""
    if graded:
        return "A higher" if x["a"] > x["b"] + 1e-12 else ("B higher" if x["b"] > x["a"] + 1e-12 else "equal scores")
    a, b = x["a"] == 1.0, x["b"] == 1.0
    return {(True, True): "both right", (True, False): "only A right", (False, True): "only B right", (False, False): "both wrong"}[(a, b)]


def cost_ratio(rows, rule):
    """The benchmark's cost ratio by its rule: dict(rule, n, cost_a, cost_b, ratio)."""
    rows = [x for x in rows if x["cost_a"] is not None and x["cost_b"] is not None]
    if rule == "all_pairs": J = rows
    elif rule == "both_half": J = [x for x in rows if x["a"] >= 0.5 and x["b"] >= 0.5]
    elif rule == "both_right": J = [x for x in rows if x["a"] == 1.0 and x["b"] == 1.0]
    else: raise ValueError("unknown cost rule %r (known: %s)" % (rule, ", ".join(COST_RULES)))
    mine = dict(rule=rule, n=len(J), cost_b=sum(x["cost_b"] for x in J), cost_a=sum(x["cost_a"] for x in J))
    mine["ratio"] = mine["cost_b"] / mine["cost_a"] if J and mine["cost_a"] else None
    return mine


def analyze(D, order, graded):
    """Cost by outcome.

    D: benchmark -> list of paired instances; order: benchmarks in table order; graded: the set of
    benchmarks with graded scores. Benchmarks without any costed pair are skipped.
    Returns dict(rows, pooled_right_wrong, pooled_graded, summary).
    """
    T = {}
    for r in order:
        X = [x for x in D[r] if x["cost_a"] is not None and x["cost_b"] is not None]
        if not X: continue
        gs = GC if r in graded else GB
        tab = {}
        for k in gs:
            L = [x for x in X if group(r in graded, x) == k]
            cc = sum(x["cost_a"] for x in L); pc = sum(x["cost_b"] for x in L)
            tab[k] = dict(n=len(L), cost_a=cc, cost_b=pc, ratio=(pc / cc if L and cc else None))
        tc = sum(x["cost_a"] for x in X); tp = sum(x["cost_b"] for x in X)
        t = dict(groups=tab, n=len(X), excluded_without_cost=len(D[r]) - len(X), total_a=tc, total_b=tp, whole_set_ratio=tp / tc if tc else None,
                 mean_a=tc / len(X), mean_b=tp / len(X))
        if r not in graded:
            rc = [x for x in X if x["a"] == 1.0]; wc = [x for x in X if x["a"] != 1.0]
            rp = [x for x in X if x["b"] == 1.0]; wp = [x for x in X if x["b"] != 1.0]
            t.update(a_right=len(rc), b_right=len(rp), a_cost_per_correct=tc / len(rc) if rc else None, b_cost_per_correct=tp / len(rp) if rp else None,
                     per_correct_ratio=(tp / len(rp)) / (tc / len(rc)) if rc and rp and tc else None,
                     a_right_sum=sum(x["cost_a"] for x in rc), a_wrong_sum=sum(x["cost_a"] for x in wc), a_wrong=len(wc),
                     b_right_sum=sum(x["cost_b"] for x in rp), b_wrong_sum=sum(x["cost_b"] for x in wp), b_wrong=len(wp))
            t["a_wrong_over_right"] = (t["a_wrong_sum"] / len(wc)) / (t["a_right_sum"] / len(rc)) if wc and rc and t["a_right_sum"] else None
            t["b_wrong_over_right"] = (t["b_wrong_sum"] / len(wp)) / (t["b_right_sum"] / len(rp)) if wp and rp and t["b_right_sum"] else None
        T[r] = t
    B = [r for r in order if r in T and r not in graded]
    C = [r for r in order if r in T and r in graded]
    pool = {k: dict(n=sum(T[r]["groups"][k]["n"] for r in B), cost_a=sum(T[r]["groups"][k]["cost_a"] for r in B),
                    cost_b=sum(T[r]["groups"][k]["cost_b"] for r in B)) for k in GB}
    for v in pool.values(): v["ratio"] = v["cost_b"] / v["cost_a"] if v["cost_a"] else None
    poolc = {k: dict(n=sum(T[r]["groups"][k]["n"] for r in C), cost_a=sum(T[r]["groups"][k]["cost_a"] for r in C),
                     cost_b=sum(T[r]["groups"][k]["cost_b"] for r in C)) for k in GC}
    for v in poolc.values(): v["ratio"] = v["cost_b"] / v["cost_a"] if v["cost_a"] else None
    gm = lambda v: math.exp(sum(math.log(x) for x in v) / len(v)) if v else None
    cw = [T[r]["a_wrong_over_right"] for r in B if T[r]["a_wrong_over_right"]]
    pw = [T[r]["b_wrong_over_right"] for r in B if T[r]["b_wrong_over_right"]]
    per = lambda s, n: (sum(T[r][s] for r in B) / sum(T[r][n] for r in B)) if sum(T[r][n] for r in B) else None
    summ = dict(
        b_costs_more_per_correct=[r for r in B if (T[r]["per_correct_ratio"] or 0) > 1], n_right_wrong=len(B),
        a_wrong_costlier=[r for r in B if (T[r]["a_wrong_over_right"] or 0) > 1], a_wrong_over_right_geomean=gm(cw), a_benchmarks_with_both=len(cw),
        b_wrong_costlier=[r for r in B if (T[r]["b_wrong_over_right"] or 0) > 1], b_wrong_over_right_geomean=gm(pw), b_benchmarks_with_both=len(pw),
        usd_per_instance=dict(b_right=per("b_right_sum", "b_right"), b_wrong=per("b_wrong_sum", "b_wrong"),
                              a_right=per("a_right_sum", "a_right"), a_wrong=per("a_wrong_sum", "a_wrong")),
        b_costs_more_whole_set=[r for r in T if (T[r]["whole_set_ratio"] or 0) > 1],
        instances_right_wrong=sum(T[r]["n"] for r in B), instances_graded=sum(T[r]["n"] for r in C))
    return dict(rows=T, pooled_right_wrong=pool, pooled_graded=poolc, summary=summ)


def cell(g):
    """A table cell 'ratio (n)': two decimals, one decimal from 10 upwards, '--' for an empty group."""
    if not g["n"] or g["ratio"] is None: return "--"
    r = g["ratio"]
    return f"{q(r, 1) if r >= 9.995 else q(r)} ({g['n']:,})"
