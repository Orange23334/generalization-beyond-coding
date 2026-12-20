"""Wins of the purpose-built agent: shares of the reason codes among the instances only the purpose-built agent solves.

Reads purpose_built_only_wins.csv and instances.csv through `common`. Each win carries one reason code
(`explain/win_reasons.md`): R-DATA, R-TOOL (together R-REACH), W-STEP, V-READ, I-ARTIFACT, G-GOLD. The statistics here
count the codes as the annotators assigned them; the paper's regrouping of eight wins and of the I-ARTIFACT code is
applied in `explain/aggregate.py` from the `reason` column.

`pooled(items)`: count and share of every code with a 95% interval from resampling benchmarks (B = 20000, seed
  20260923, percentile indices 500 and 19499), on all benchmarks, on the data-and-tools group ('resource5') and on the
  other benchmarks ('text'); once with the unsplit resource code and once with the data / tool split.
`run(ib)`: the pooled shares, the capability table (which data, tool or explicit step the purpose-built agent had on
  the wins credited to one; `CAP` gives each capability's code and benchmark rule), how many explicit-step wins show
  an attempt of the same step in Codex's trace, and how many labels come from a direct read of both traces.

`ib` = True pools the 20 benchmarks, False leaves InsightBench out.
"""
from .common import *  # noqa

SETS = load_sets()
M1 = ('R-REACH', 'W-STEP', 'V-READ', 'I-ARTIFACT', 'G-GOLD')
M2 = ('R-DATA', 'R-TOOL', 'W-STEP', 'V-READ', 'I-ARTIFACT', 'G-GOLD')
CAP = [('Live data services and APIs', 'R-DATA', lambda i: i['row'] in ('crag', 'biomni_eval1') or (i['row'] == 'chembench' and 'rdkit' not in i['sub_c'].lower())),
       ('Reasoning-embedding ranking of documents Codex also retrieved', 'R-TOOL', lambda i: i['row'] == 'bright'),
       ("Benchmark's own answer-generating tools", 'R-TOOL', lambda i: i['row'] == 'earthbench'),
       ('RDKit descriptors and alerts', 'R-TOOL', lambda i: i['row'] == 'chembench' and 'rdkit' in i['sub_c'].lower()),
       ('Curated clinical experience memory', 'R-DATA', lambda i: i['row'] == 'medagentsbench'),
       ('Forced second pass when <2 options chosen', 'W-STEP', lambda i: i['row'] == 'elaipbench'),
       ('Evidence standard tuned on labelled data', 'W-STEP', lambda i: i['row'] == 'scitab'),
       ('Read-and-rerank over retrieved candidates', 'W-STEP', lambda i: i['row'] == 'bright'),
       ('Abstain when evidence is missing', 'W-STEP', lambda i: i['row'] == 'crag'),
       ('Per-record extraction, then exact count', 'W-STEP', lambda i: i['row'] == 'oolong'),
       ('Recompute from raw cells; claim roles', 'W-STEP', lambda i: i['row'] in ('financemath', 'multihiertt')),
       ('Exhaustive fact-store enumeration', 'W-STEP', lambda i: i['row'] == 'test_of_time'),
       ('Confidence filter on candidate lists', 'W-STEP', lambda i: i['row'] == 'mortarbench'),
       ('Neighbourhood search + branch vote', 'W-STEP', lambda i: i['row'] == 'stark'),
       ('Exhaustive multi-query web search', 'W-STEP', lambda i: i['row'] == 'gisa'),
       ('Forced code execution for arithmetic', 'W-STEP', lambda i: i['row'] == 'biomni_eval1'),
       # the capability the adjudication added for one InsightBench win
       ('Wide question tree, one insight per branch', 'W-STEP', lambda i: i['row'] == 'insightbench')]


def pooled(sub, col='mech_c', mechs=M1):
    by = collections.defaultdict(list)
    for it in sub: by[it['row']].append(it[col])
    keys = list(by); out = {}
    for m in mechs:
        rnd = random.Random(20260923); st = []
        for _ in range(20000):
            s = [by[keys[rnd.randrange(len(keys))]] for _ in keys]; n = sum(len(x) for x in s)
            st.append(sum(x.count(m) for x in s) / n if n else 0)
        st.sort(); k = sum(x.count(m) for x in by.values()); n = sum(len(x) for x in by.values())
        out[m] = [k, n, round(100 * k / n, 1), round(100 * st[500], 1), round(100 * st[19499], 1), [100 * k / n, 100 * st[500], 100 * st[19499]]]   # [5] unrounded
    return out


def run(ib):
    items = read_v2('rq4', ib)
    for it in items:   # the split rule of the resource code must hold on every row
        if it['mech_c'] == 'R-REACH':
            tool = it['row'] in ('bright', 'earthbench') or (it['row'] == 'chembench' and 'rdkit' in it['sub_c'].lower())
            assert it['mech_c2'] == ('R-TOOL' if tool else 'R-DATA'), (it['row'], it['id'], it['mech_c2'])
        else:
            assert it['mech_c2'] == it['mech_c'], (it['row'], it['id'])
    res5 = [i for i in items if i['row'] in RES5]; text = [i for i in items if i['row'] not in RES5]
    res = {'all': pooled(items), 'resource5': pooled(res5), 'text': pooled(text)}
    res['split'] = {'all': pooled(items, 'mech_c2', M2), 'resource5': pooled(res5, 'mech_c2', M2), 'text': pooled(text, 'mech_c2', M2)}
    res['n_rows'] = dict(all=len({i['row'] for i in items}), resource5=len({i['row'] for i in res5}), text=len({i['row'] for i in text}),
                         text_rows_annotated=len([r for r in rows_used(ib) if r not in RES5]))
    disc = {row: sum(1 for o in SETS[row].values() if o['win'] in ('codex_only', 'purpose_built_only')) for row in rows_used(ib)}
    caps = []; covered = collections.Counter()
    for name, mech, pred in CAP:
        sel = [i for i in items if i['mech_c2'] == mech and pred(i)]
        for i in sel: covered[(i['row'], i['id'])] += 1
        rws = sorted(set(i['row'] for i in sel)); d = sum(disc[r] for r in rws)
        attempted = sum(1 for i in sel if i['codex_attempted_c'] == '1') if mech == 'W-STEP' else None
        caps.append(dict(capability=name, mechanism=mech, wins=len(sel), rows=';'.join(rws),
                         share_of_rows_discordance=round(100 * len(sel) / d, 1) if d else None, codex_attempted=attempted))
    rw = [i for i in items if i['mech_c2'] in ('R-DATA', 'R-TOOL', 'W-STEP')]
    assert all(covered[(i['row'], i['id'])] == 1 for i in rw), [(i['row'], i['id']) for i in rw if covered[(i['row'], i['id'])] != 1]
    tot = collections.Counter()
    for c in caps: tot[c['mechanism']] += c['wins']
    res['capabilities_total'] = dict(tot)
    res['W_attempted'] = [sum(c['codex_attempted'] or 0 for c in caps if c['mechanism'] == 'W-STEP'), tot['W-STEP']]
    # "Codex had the data and tools to take the same step": explicit-step wins minus CoT+MIPROv2's (its prompt is tuned on
    # labelled data Codex does not have) minus the 2 of RARG's 10 read-and-rerank wins on which RARG's dense retrieval
    # scope did beat Codex's
    capd = {c['capability']: c for c in caps}
    bright_w = capd['Read-and-rerank over retrieved candidates']['wins']
    # The 2 are read off the paper's labels, whose read-and-rerank capability has 10 wins; on other labels the
    # count is not defined and is left empty.
    res['W_codex_had_means'] = ([tot['W-STEP'] - capd['Evidence standard tuned on labelled data']['wins'] - 2, tot['W-STEP']]
                                if bright_w == 10 else [None, tot['W-STEP']])
    res['R_by_row'] = dict(collections.Counter((i['row'], i['mech_c2']) for i in items if i['mech_c2'] in ('R-DATA', 'R-TOOL')).most_common())
    res['R_by_row'] = {f'{a}|{b}': v for (a, b), v in res['R_by_row'].items()}
    res['per_row'] = {row: dict(collections.Counter(i['mech_c2'] for i in items if i['row'] == row)) for row in rows_used(ib)}
    res['earthbench'] = [sum(1 for i in items if i['row'] == 'earthbench' and i['mech_c2'] == 'R-TOOL'),
                         sum(1 for i in items if i['row'] == 'earthbench')]
    res['elaip_W'] = sum(1 for i in items if i['row'] == 'elaipbench' and i['mech_c2'] == 'W-STEP')
    res['stark_W'] = [sum(1 for i in items if i['row'] == 'stark' and i['mech_c2'] == 'W-STEP'), sum(1 for i in items if i['row'] == 'stark')]
    res['direct_read'] = dict(
        direct_read=sum(1 for i in items if i['v2_source'] == 'earlier' and 'own read' in i['source']),
        two_annotators=sum(1 for i in items if i['v2_source'] != 'earlier'), total=len(items))
    return res, caps


def main():
    """Write wins_purpose_built_{ib20,ib19}.json and wins_purpose_built_capabilities_{ib20,ib19}.csv into the output
    folder; return (statistics, capability rows) of the 20-benchmark pool."""
    ret = None
    for ib in (True, False):
        tag = 'ib20' if ib else 'ib19'
        res, caps = run(ib)
        dump(res, STATS + f'wins_purpose_built_{tag}.json')
        with open(STATS + f'wins_purpose_built_capabilities_{tag}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(caps[0].keys())); w.writeheader(); [w.writerow(c) for c in caps]
        print(tag, json.dumps({k: res[k] for k in ('split', 'capabilities_total', 'W_attempted', 'W_codex_had_means', 'n_rows', 'earthbench', 'elaip_W', 'stark_W', 'direct_read', 'R_by_row')}))
        for c in caps: print('  ', c)
        if ib:
            ret = (res, caps)
    return ret
