"""Wins of the coding agent: shares of the reason codes among the instances only Codex solves.

Reads codex_only_wins.csv through `common`. Each win carries one reason code (`explain/win_reasons.md`): P-STAGE-LOSS,
P-DROP, P-BRANCH, P-BUDGET/TOOL (the four codes of an answer lost inside the purpose-built agent's own pipeline),
P-INFRA/DELIVERY, C-ANY, V-READ, G-GOLD.

`run(ib)`: count and share of every code with a 95% interval from resampling benchmarks (B = 20000, seed 20260923,
  percentile indices int(.025 B) and int(.975 B) - 1); the pipeline-loss share ('PIPELINE_all'), the same without
  unsubmitted branches, and under the strict code ('PIPELINE_conservative', which counts unsubmitted branches and
  low-confidence losses between stages as same-information wins); the pipeline-loss count per benchmark; how many labels
  come from a direct read of both traces.

`ib` = True pools the 20 benchmarks, False leaves InsightBench out.
"""
from .common import *  # noqa

PIPE = {'P-STAGE-LOSS', 'P-DROP', 'P-BRANCH', 'P-BUDGET/TOOL'}


def run(ib):
    rows = read_v2('rq5', ib)
    for r in rows:
        m = r['mechanism']
        if m in ('C-COMPUTE', 'C-ACCESS', 'C-WHOLE-INPUT'): assert r['mech2'] == 'C-ANY', (r['row'], r['id'])
        elif m == 'P-DROPPED-CANDIDATE': assert r['mech2'] in ('P-DROP', 'P-BRANCH'), (r['row'], r['id'])
        elif r['v2_source'] == 'earlier': assert r['mech2'] == m, (r['row'], r['id'])
    by = collections.defaultdict(list)
    for r in rows: by[r['row']].append(r['mech2'])

    def boot(pred, byx, B=20000, seed=20260923):
        keys = list(byx); rnd = random.Random(seed); st = []
        for _ in range(B):
            s = [byx[keys[rnd.randrange(len(keys))]] for _ in keys]
            st.append(sum(sum(1 for m in x if pred(m)) for x in s) / sum(len(x) for x in s))
        st.sort(); k = sum(sum(1 for m in x if pred(m)) for x in byx.values()); n = sum(len(x) for x in byx.values())
        return [k, n, round(100 * k / n, 1), round(100 * st[int(.025 * B)], 1), round(100 * st[int(.975 * B) - 1], 1),
                [100 * k / n, 100 * st[int(.025 * B)], 100 * st[int(.975 * B) - 1]]]   # [5] unrounded
    out = {m: boot(lambda x, m=m: x == m, by) for m in sorted(set(r['mech2'] for r in rows))}
    out['PIPELINE_all'] = boot(lambda x: x in PIPE, by)
    out['PIPELINE_excl_branch'] = boot(lambda x: x in PIPE - {'P-BRANCH'}, by)
    byc = collections.defaultdict(list)
    for r in rows: byc[r['row']].append(r['mech_conservative'])
    out['PIPELINE_conservative'] = boot(lambda x: x in PIPE, byc)
    out['per_row_pipeline'] = {k: [sum(1 for m in v if m in PIPE), len(v)] for k, v in by.items()}
    pr = out['per_row_pipeline']
    out['rows_share_gt_half'] = sorted(k for k, v in pr.items() if v[1] and 2 * v[0] > v[1])
    out['rows_share_zero'] = sorted(k for k, v in pr.items() if v[1] and v[0] == 0)
    out['s1_rows'] = {k: pr.get(k) for k in ('biomni_eval1', 'chembench', 'matscibench')}
    out['s1_pipeline_items'] = [f"{r['row']}:{r['id']}:{r['mech2']}" for r in rows
                                if r['row'] in ('biomni_eval1', 'chembench', 'matscibench') and r['mech2'] in PIPE]
    out['mech_counts'] = dict(collections.Counter(r['mech2'] for r in rows))
    out['direct_read'] = dict(direct_read=sum(1 for r in rows if r['v2_source'] == 'earlier' and r['b2_source'].startswith('hand')),
                              two_annotators=sum(1 for r in rows if r['v2_source'] != 'earlier'), total=len(rows))
    return out


def main():
    """Write wins_codex_{ib20,ib19}.json into the output folder; return the statistics of the 20-benchmark pool."""
    ret = None
    for ib in (True, False):
        tag = 'ib20' if ib else 'ib19'
        out = run(ib)
        dump(out, STATS + f'wins_codex_{tag}.json')
        print(tag, json.dumps(out))
        if ib:
            ret = out
    return ret
