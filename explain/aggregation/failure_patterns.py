"""Failure patterns: shares of each agent's own failures by pattern and by group, pooled and per benchmark.

Reads failure_labels.csv and instances.csv through `common`. A failure label carries one primary code of the codebook
(`explain/codebook.md`). Disputable gold answers (GOLD_ISSUE) and failures caused by the deployment (INFRA) are set
aside; what remains are the agent's own failures.

`run(ib, sens)`:
  - pooled share of every pattern and every group among an agent's own failures, with a 95% interval from resampling
    benchmarks (B = 20000, seed 20260924, percentile indices int(.025 B) and int(.975 B) - 1);
  - the difference Codex minus purpose-built agent with the same resampling;
  - shared failures (instances both agents fail: same pattern, same group) and exclusive failures;
  - per-benchmark counts (the input of the failure map and of the heat map);
  - the failures for information an agent could not access, by benchmark.
  `sens='srcgold'` is the sensitivity run that counts disputable gold answers resting on a source contradicting its
  key as the agents' own reasoning errors.
`rates(ib)`: failures per 100 paired instances on the common denominator (all paired instances), with the same
  benchmark resampling.

`ib` = True pools the 20 benchmarks, False leaves InsightBench out.
"""
from .common import *  # noqa

SETS = load_sets()
FAMS = [('Retrieval failure', ['ACCESS_GAP', 'RETRIEVAL_MISS']), ('Processing loss', ['EVIDENCE_LOSS', 'SELECTION_ERROR']),
        ('Reasoning error', ['TASK_MISREAD', 'KNOWLEDGE_REASONING', 'COMPUTATION']), ('Early termination', ['BUDGET_STOP', 'TOOL_RUNTIME', 'ABSTAIN']),
        ('Format error', ['OUTPUT_FORMAT'])]
# Failures caused by the deployment (INFRA) are not the agents' failures; they are set aside like disputable gold
# answers, and the fifth group is the answer format alone ('Format error').
EXCLUDED = ('GOLD_ISSUE', 'INFRA')
CODES = [c for _, cs in FAMS for c in cs]
FAM = {c: f for f, cs in FAMS for c in cs}


def run(ib, sens=''):
    ROWS = rows_used(ib)
    L = [dict(r) for r in read_v2('failure', ib)]
    if sens == 'srcgold':
        for r in L:
            if r['primary'] == 'GOLD_ISSUE' and r.get('_gold_source_contradiction'): r['primary'] = 'KNOWLEDGE_REASONING'
    outcome = {(row, i): fail_outcome(o) for row in ROWS for i, o in SETS[row].items()}
    lab = {(r['row'], str(r['id']), r['arm']): r['primary'] for r in L}

    def counts(arm, sel=lambda r: True):
        c = collections.defaultdict(collections.Counter)
        for r in L:
            if r['arm'] == arm and sel(r): c[r['row']][r['primary']] += 1
        return c
    CNT = {a: counts(a) for a in ('codex', 'purpose_built')}

    def genuine(c): return {k: v for k, v in c.items() if k not in EXCLUDED}

    def pooled_ci(arm, codes, cnt=None, Bn=20000, raw=False):
        cnt = cnt or CNT[arm]; rows = [r for r in ROWS if sum(genuine(cnt[r]).values())]
        tot = {r: sum(genuine(cnt[r]).values()) for r in rows}; k = {r: sum(cnt[r][c] for c in codes) for r in rows}
        est = sum(k.values()) / sum(tot.values()); rnd = random.Random(20260924); bs = []
        for _ in range(Bn):
            s = [rows[rnd.randrange(len(rows))] for _ in rows]; bs.append(sum(k[x] for x in s) / sum(tot[x] for x in s))
        bs.sort()
        if raw: return [sum(k.values()), sum(tot.values()), 100 * est, 100 * bs[int(.025 * Bn)], 100 * bs[int(.975 * Bn) - 1]]
        return [sum(k.values()), sum(tot.values()), round(100 * est, 1), round(100 * bs[int(.025 * Bn)], 1), round(100 * bs[int(.975 * Bn) - 1], 1)]

    UNR_DIFF = {}

    def diff_ci(codes, Bn=20000):
        rows = [r for r in ROWS if sum(genuine(CNT['codex'][r]).values()) and sum(genuine(CNT['purpose_built'][r]).values())]
        def sh(arm, s): return sum(sum(CNT[arm][x][c] for c in codes) for x in s) / sum(sum(genuine(CNT[arm][x]).values()) for x in s)
        est = sh('codex', rows) - sh('purpose_built', rows); rnd = random.Random(20260924); bs = []
        for _ in range(Bn):
            s = [rows[rnd.randrange(len(rows))] for _ in rows]; bs.append(sh('codex', s) - sh('purpose_built', s))
        bs.sort(); UNR_DIFF[tuple(codes)] = [100 * est, 100 * bs[int(.025 * Bn)], 100 * bs[int(.975 * Bn) - 1]]
        return [round(100 * est, 1), round(100 * bs[int(.025 * Bn)], 1), round(100 * bs[int(.975 * Bn) - 1], 1)], est
    stats = dict(source='failure_labels.csv', rows=ROWS, include_insightbench=ib, sensitivity=sens or None,
                 n_labels=len(L), per_arm={}, families={}, diff={}, diff_family={},
                 diff_family_unrounded={}, gold={})
    for arm in ('codex', 'purpose_built'):
        allc = collections.Counter(); [allc.update(CNT[arm][r]) for r in ROWS]
        stats['gold'][arm] = dict(gold=allc['GOLD_ISSUE'], infra=allc['INFRA'], scored_failures=sum(allc.values()), genuine=sum(genuine(allc).values()))
        stats['per_arm'][arm] = {c: pooled_ci(arm, [c]) for c in CODES}
        stats['families'][arm] = {f: pooled_ci(arm, cs) for f, cs in FAMS}
    stats['diff'] = {c: diff_ci([c])[0] for c in CODES}
    for f, cs in FAMS:
        stats['diff_family'][f], stats['diff_family_unrounded'][f] = diff_ci(cs)
    both = [(lab[(r, i, 'codex')], lab[(r, i, 'purpose_built')], r) for (r, i), o in outcome.items() if o == 'both_fail'
            and (r, i, 'codex') in lab and (r, i, 'purpose_built') in lab]
    bg = [(a, b, r) for a, b, r in both if a not in EXCLUDED and b not in EXCLUDED]
    stats['shared'] = dict(n_both_fail=len(both), n_both_fail_items_in_sets=sum(1 for o in outcome.values() if o == 'both_fail'),
                           n_both_genuine=len(bg), gold_on_both=sum(1 for a, b, _ in both if a == b == 'GOLD_ISSUE'),
                           same_primary=sum(a == b for a, b, _ in bg), same_family=sum(FAM[a] == FAM[b] for a, b, _ in bg),
                           crosstab={f'{a}|{b}': v for (a, b), v in collections.Counter((a, b) for a, b, _ in bg).most_common()})
    EXC = {a: counts(a, lambda r, a=a: outcome.get((r['row'], str(r['id']))) == ('codex_only_fail' if a == 'codex' else 'purpose_built_only_fail'))
           for a in ('codex', 'purpose_built')}
    stats['exclusive'] = {a: {f: pooled_ci(a, cs, EXC[a]) for f, cs in FAMS} for a in ('codex', 'purpose_built')}
    # unrounded values (rendering to integers / 1 dp must start from these, never from the 1-dp lists above)
    stats['unrounded'] = dict(
        per_arm={arm: {c: pooled_ci(arm, [c], raw=True) for c in CODES} for arm in ('codex', 'purpose_built')},
        families={arm: {f: pooled_ci(arm, cs, raw=True) for f, cs in FAMS} for arm in ('codex', 'purpose_built')},
        exclusive={a: {f: pooled_ci(a, cs, EXC[a], raw=True) for f, cs in FAMS} for a in ('codex', 'purpose_built')},
        diff={c: UNR_DIFF[(c,)] for c in CODES}, diff_family={f: UNR_DIFF[tuple(cs)] for f, cs in FAMS},
        note='[k, n, est, lo, hi] in percent (per_arm/families/exclusive); [est, lo, hi] (diff); unrounded')
    # per-row counts (own failures by pattern and family; GOLD separately), used by the figures and numbers
    stats['per_row'] = {row: {arm: dict(patterns=dict(CNT[arm][row]),
                                        families={f: sum(CNT[arm][row][c] for c in cs) for f, cs in FAMS},
                                        own=sum(genuine(CNT[arm][row]).values()), gold=CNT[arm][row]['GOLD_ISSUE'], infra=CNT[arm][row]['INFRA'],
                                        scored=sum(CNT[arm][row].values()))
                              for arm in ('codex', 'purpose_built')} for row in ROWS}
    # access gap (Codex): rows
    ag = collections.Counter(r['row'] for r in L if r['arm'] == 'codex' and r['primary'] == 'ACCESS_GAP')
    stats['codex_access_gap'] = dict(total=sum(ag.values()), by_row=dict(ag.most_common()),
                                     on_biomni_crag_chembench_earthbench=sum(ag[x] for x in ('biomni_eval1', 'crag', 'chembench', 'earthbench')),
                                     on_data_or_tools_group=sum(ag[x] for x in RES5))
    agp = collections.Counter(r['row'] for r in L if r['arm'] == 'purpose_built' and r['primary'] == 'ACCESS_GAP')
    stats['purpose_built_access_gap'] = dict(total=sum(agp.values()), by_row=dict(agp.most_common()))
    return stats


def rates(ib):
    """Failures per 100 paired instances (common denominator), purpose-built agent minus Codex. Keys: the group, the
    group + '_C' (Codex rate) and the group + '_P' (purpose-built rate); 'other' = early termination or format error;
    'gold' = disputable gold or scorer."""
    ROWS = rows_used(ib)
    F2 = {'ACCESS_GAP': 'access', 'RETRIEVAL_MISS': 'access', 'EVIDENCE_LOSS': 'handling', 'SELECTION_ERROR': 'handling',
          'TASK_MISREAD': 'reasoning', 'KNOWLEDGE_REASONING': 'reasoning', 'COMPUTATION': 'reasoning',
          'BUDGET_STOP': 'other', 'TOOL_RUNTIME': 'other', 'ABSTAIN': 'other', 'OUTPUT_FORMAT': 'other', 'INFRA': 'infra'}  # INFRA is set aside (its bucket is not in fams)
    fams = ['access', 'handling', 'reasoning', 'other', 'gold']
    cnt = collections.defaultdict(collections.Counter)
    for r in read_v2('failure', ib):
        cnt[(r['row'], r['arm'])][F2.get(r['primary'], 'gold')] += 1
    d = {}
    for row in ROWS:
        n = len(SETS[row]); c = cnt[(row, 'codex')]; s = cnt[(row, 'purpose_built')]
        d[row] = {'n': n, **{f: [c[f], s[f]] for f in fams}}
    def stat(sample):
        n = sum(d[r]['n'] for r in sample)
        return {f: 100 * sum(d[r][f][1] - d[r][f][0] for r in sample) / n for f in fams} | \
               {f + '_C': 100 * sum(d[r][f][0] for r in sample) / n for f in fams} | \
               {f + '_P': 100 * sum(d[r][f][1] for r in sample) / n for f in fams}
    pt = stat(ROWS); rng = random.Random(20260924); B = 20000
    bs = [stat([rng.choice(ROWS) for _ in ROWS]) for _ in range(B)]
    out = {}
    for k in pt:
        v = sorted(b[k] for b in bs)
        out[k] = [round(pt[k], 2), round(v[int(.025 * B)], 2), round(v[int(.975 * B) - 1], 2)]
        out.setdefault('_unrounded_ci', {})[k] = [pt[k], v[int(.025 * B)], v[int(.975 * B) - 1]]
    out['_unrounded'] = pt
    out['_n_questions'] = sum(d[r]['n'] for r in ROWS)
    out['_per_row'] = d
    return out


def main():
    """Write pattern_stats_{ib20,ib19}{,_srcgold}.json and rates_{ib20,ib19}.json into the output folder; return the
    statistics of the 20-benchmark pool as (pattern_stats, rates)."""
    ret = None
    for ib in (True, False):
        tag = 'ib20' if ib else 'ib19'
        for sens, suf in (('', ''), ('srcgold', '_srcgold')):
            st = run(ib, sens)
            dump(st, STATS + f'pattern_stats_{tag}{suf}.json')
            if suf == '':
                print(tag, 'gold', st['gold'])
                for arm in ('codex', 'purpose_built'):
                    print(' ', arm, {f: v for f, v in st['families'][arm].items()})
                print('  diff_family', st['diff_family'])
                print('  shared', {k: v for k, v in st['shared'].items() if k != 'crosstab'})
                print('  exclusive', st['exclusive'])
                print('  access', st['codex_access_gap'])
                keep = st
            elif suf == '_srcgold':
                print('  srcgold diff_family', st['diff_family'])
        rt = rates(ib)
        dump(rt, STATS + f'rates_{tag}.json')
        print('  rates', {k: v for k, v in rt.items() if not k.startswith('_')}, rt['_n_questions'])
        if ib:
            ret = (keep, rt)
    return ret
