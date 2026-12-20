#!/usr/bin/env python3
"""Statistics commands of the comparison system.

    python -m compare.stats.cli stats  [--records results/records.csv] [--benchmarks results/benchmarks.csv] [--unified] [--out rows.csv]
    python -m compare.stats.cli report [--rows results/rows.csv] [--format md|tex] [--out FILE]
    python -m compare.stats.cli cost   [--records results/records.csv] [--benchmarks results/benchmarks.csv] [--format csv|md] [--out FILE]

``stats`` turns per-instance records into one row per benchmark (scores, paired difference, 95%
interval, p, wins, verdict). By default each benchmark listed in ``benchmarks.csv`` is computed with
the method named there, which reproduces the paper's printed table; ``--unified`` applies one method
to every benchmark, and a benchmark that is not listed always gets the unified method.
``report`` prints the rows as the paper's results table, in Markdown or LaTeX.
``cost`` prints the cost ratio per benchmark and the cost by outcome from the ``cost_usd`` column.

The main command line mounts the three commands with ``add_commands(subparsers)``.
"""
import argparse
import collections
import csv
import sys

from compare import paths
from compare.stats import cost as costlib
from compare.stats import paired

ROW_COLUMNS = ['benchmark', 'name', 'group', 'agent_a', 'agent_b', 'name_a', 'name_b', 'n', 'n_clusters', 'mean_a', 'mean_b',
               'delta', 'ci_lo', 'ci_hi', 'p', 'wins_a', 'wins_b', 'verdict', 'method',
               'print_a', 'print_b', 'print_delta', 'print_ci_lo', 'print_ci_hi', 'print_p']
COST_COLUMNS = ['benchmark', 'name', 'row', 'rule', 'n', 'cost_a_usd', 'cost_b_usd', 'ratio', 'cell']
NONE = 'none'


# ------------------------------------------------------------------ reading
def read_benchmarks(path):
    """benchmarks.csv as an ordered dict slug -> row; an absent file gives an empty dict."""
    try:
        with open(path, newline='', encoding='utf-8') as f:
            return collections.OrderedDict((r['slug'], r) for r in csv.DictReader(f))
    except FileNotFoundError:
        return collections.OrderedDict()


def read_pairs(path, a='codex', b='purpose_built'):
    """records.csv -> (benchmark -> list of paired instances in canonical order, skipped).

    An instance is paired when both agents have a row with a score; other instances are counted in
    ``skipped`` (benchmark -> number). Each pair is a dict: instance, seq, cluster, stratum, a, b,
    cost_a, cost_b, name_a, name_b. Pairs are sorted by ``seq`` (file order where it is absent).
    """
    rec = collections.OrderedDict()
    with open(path, newline='', encoding='utf-8') as f:
        for k, r in enumerate(csv.DictReader(f)):
            side = 'a' if r['agent'] == a else ('b' if r['agent'] == b else None)
            if side is None or r.get('score', '') == '':
                continue
            e = rec.setdefault(r['benchmark'], collections.OrderedDict()).setdefault(
                r['instance'], dict(instance=r['instance'], seq=int(r['seq']) if r.get('seq', '') != '' else k,
                                    cluster=r.get('cluster', ''), stratum=r.get('stratum', '')))
            e[side] = float(r['score'])
            e['cost_' + side] = float(r['cost_usd']) if r.get('cost_usd', '') != '' else None
            e['name_' + side] = r.get('agent_name', '') or r['agent']
    pairs, skipped = collections.OrderedDict(), {}
    for bench, items in rec.items():
        both = [e for e in items.values() if 'a' in e and 'b' in e]
        if len(both) < len(items): skipped[bench] = len(items) - len(both)
        if both: pairs[bench] = sorted(both, key=lambda e: e['seq'])
    return pairs, skipped


def ordered(pairs, benchmarks):
    """Benchmarks in the order of benchmarks.csv, then the others in order of appearance."""
    return [s for s in benchmarks if s in pairs] + [s for s in pairs if s not in benchmarks]


# ------------------------------------------------------------------ stats
def compute_rows(pairs, benchmarks, unified=False, a='codex', b='purpose_built', resamples=20000, seed=20260923):
    """One output row per benchmark (dicts with ``ROW_COLUMNS``)."""
    out = []
    for bench in ordered(pairs, benchmarks):
        R = pairs[bench]; spec = benchmarks.get(bench, {})
        cd = [e['a'] for e in R]; cm = [e['b'] for e in R]
        cl = [e['cluster'] for e in R] if R[0]['cluster'] else None
        if unified or not spec.get('method'):
            r = paired.unified_row(cd, cm, cl, B=resamples, seed=seed)
        else:
            r = paired.paper_row(cd, cm, cl, [e['stratum'] for e in R], spec['method'])
        v = paired.verdict(r['p'], r['delta'])
        c = paired.cells(r)
        names_a = sorted({e['name_a'] for e in R}); names_b = sorted({e['name_b'] for e in R})
        r.update(benchmark=bench, name=spec.get('name', bench), group=spec.get('group', ''), agent_a=a, agent_b=b,
                 name_a='/'.join(names_a), name_b='/'.join(names_b), verdict={'a': a, 'b': b, 'none': NONE}[v],
                 print_a=c[1], print_b=c[2], print_delta=c[3], print_ci_lo=c[4], print_ci_hi=c[5], print_p=c[6])
        out.append(r)
    return out


def write_csv(rows, columns, out):
    f = open(out, 'w', newline='', encoding='utf-8') if out else sys.stdout
    try:
        w = csv.writer(f, lineterminator='\n'); w.writerow(columns)
        for r in rows:
            w.writerow([repr(r[c]) if isinstance(r.get(c), float) else ('' if r.get(c) is None else r[c]) for c in columns])
    finally:
        if out: f.close()


def cmd_stats(args):
    benchmarks = read_benchmarks(args.benchmarks)
    pairs, skipped = _records(args)
    if not pairs:
        sys.exit('no paired instances of %r and %r in %s' % (args.a, args.b, args.records))
    rows = compute_rows(pairs, benchmarks, args.unified, args.a, args.b, args.resamples, args.seed)
    write_csv(rows, ROW_COLUMNS, args.out)
    t = collections.Counter(r['verdict'] for r in rows)
    note = sys.stdout if args.out else sys.stderr
    print('%d benchmarks, %d paired instances; %s significantly better on %d, no significant difference on %d, %s significantly better on %d'
          % (len(rows), sum(r['n'] for r in rows), args.a, t[args.a], t[NONE], args.b, t[args.b]), file=note)
    for bench, k in skipped.items():
        print('note: %s: %d instances without a scored record of both agents were left out' % (bench, k), file=note)
    return 0


# ------------------------------------------------------------------ report
def read_rows(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ('mean_a', 'mean_b', 'delta', 'ci_lo', 'ci_hi', 'p'): r[k] = float(r[k])
        r['n'] = int(r['n'])
    return rows


def _labels(rows):
    na = {r['name_a'] for r in rows}; a = na.pop() if len(na) == 1 else rows[0]['agent_a']
    b = rows[0]['agent_b'].replace('_', '-').capitalize()
    return a, b


def _grouped(rows, benchmarks):
    """[(group title or '', [rows])] in order of first appearance."""
    out = collections.OrderedDict()
    for r in rows:
        title = benchmarks.get(r['benchmark'], {}).get('group_title', '') or r.get('group', '')
        out.setdefault(title, []).append(r)
    return list(out.items())


def report_md(rows, benchmarks):
    a, b = _labels(rows)
    L = ['| Benchmark | %s agent | n | %s | %s | Δ [95%% CI] | p |' % (b, a, b), '|---|---|---:|---:|---:|---|---:|']
    for title, rs in _grouped(rows, benchmarks):
        if title: L.append('| *%s* | | | | | | |' % title)
        for r in rs:
            c = paired.cells(r)
            cell = [r['name'], r['name_b'], c[0], c[1], c[2], '%s [%s, %s]' % (c[3], c[4], c[5]), c[6]]
            if r['verdict'] != NONE: cell = ['**%s**' % x for x in cell]
            L.append('| ' + ' | '.join(cell).replace('<', '&lt;') + ' |')
    L.append('')
    L.append('Δ is %s minus the %s agent in points, with its 95%% paired bootstrap interval; n is the number of '
             'instances compared. Bold rows differ at p < .05, and the sign of Δ shows which agent is better.' % (a, b.lower()))
    return '\n'.join(L) + '\n'


def report_tex(rows, benchmarks):
    a, b = _labels(rows)
    t = lambda s: s.replace('-', '$-$').replace('<', '$<$')
    esc = lambda s: s.replace('&', '\\&').replace('%', '\\%').replace('_', '\\_').replace('#', '\\#')
    L = ['\\begin{tabular}{@{}llrrrlr@{}}', '\\toprule',
         'Benchmark & %s agent & $n$ & %s & %s & $\\Delta$ [95\\%% CI] & $p$ \\\\' % (esc(b), esc(a), esc(b)), '\\midrule']
    for title, rs in _grouped(rows, benchmarks):
        if title: L.append('\\multicolumn{7}{@{}l}{\\textit{%s}} \\\\' % esc(title))
        for r in rs:
            c = paired.cells(r)
            cell = [esc(r['name']), esc(r['name_b']), c[0], c[1], c[2], '%s [%s, %s]' % (t(c[3]), t(c[4]), t(c[5])), t(c[6])]
            if r['verdict'] != NONE: cell = ['\\textbf{%s}' % x for x in cell]
            L.append(' & '.join(cell) + ' \\\\')
        L.append('\\addlinespace')
    L += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(L) + '\n'


def cmd_report(args):
    rows = read_rows(args.rows)
    text = (report_tex if args.format == 'tex' else report_md)(rows, read_benchmarks(args.benchmarks))
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f: f.write(text)
    else:
        sys.stdout.write(text)
    return 0


# ------------------------------------------------------------------ cost
def cost_tables(pairs, benchmarks):
    """(list of output rows with ``COST_COLUMNS``, the analysis dict of ``cost.analyze``)."""
    order = ordered(pairs, benchmarks)
    graded = {s for s in order if benchmarks.get(s, {}).get('score_type') == 'graded'}
    A = costlib.analyze(pairs, order, graded)
    name = lambda s: benchmarks.get(s, {}).get('name', s)
    out = []
    for s in order:
        if s not in A['rows']: continue
        t = A['rows'][s]
        rule = benchmarks.get(s, {}).get('cost_rule') or ('all_pairs' if s in graded else 'both_right')
        cr = costlib.cost_ratio(pairs[s], rule)
        out.append(dict(benchmark=s, name=name(s), row='cost_ratio', rule=rule, n=cr['n'], cost_a_usd=cr['cost_a'], cost_b_usd=cr['cost_b'],
                        ratio=cr['ratio'], cell='--' if cr['ratio'] is None else costlib.q(cr['ratio'])))
        out.append(dict(benchmark=s, name=name(s), row='whole_set', rule='', n=t['n'], cost_a_usd=t['total_a'], cost_b_usd=t['total_b'],
                        ratio=t['whole_set_ratio'], cell='--' if t['whole_set_ratio'] is None else costlib.q(t['whole_set_ratio'])))
        for k, g in t['groups'].items():
            out.append(dict(benchmark=s, name=name(s), row=k, rule='', n=g['n'], cost_a_usd=g['cost_a'], cost_b_usd=g['cost_b'], ratio=g['ratio'],
                            cell=costlib.cell(g)))
    for label, pool in (('POOLED_RIGHT_WRONG', A['pooled_right_wrong']), ('POOLED_GRADED', A['pooled_graded'])):
        for k, g in pool.items():
            if g['n']:
                out.append(dict(benchmark=label, name='Pooled', row=k, rule='', n=g['n'], cost_a_usd=g['cost_a'], cost_b_usd=g['cost_b'],
                                ratio=g['ratio'], cell=costlib.cell(g)))
    return out, A


def cost_md(pairs, benchmarks, a, b):
    rows, A = cost_tables(pairs, benchmarks)
    by = collections.OrderedDict()
    for r in rows: by.setdefault(r['benchmark'], {})[r['row']] = r
    L = ['Cost of %s divided by cost of %s (model cost in USD; ratio of sums).' % (b, a), '',
         '| Benchmark | Cost ratio | on | n | Whole set | n |', '|---|---:|---|---:|---:|---:|']
    for s, d in by.items():
        if 'cost_ratio' in d:
            L.append('| %s | %s | %s | %d | %s | %d |' % (d['cost_ratio']['name'], d['cost_ratio']['cell'], d['cost_ratio']['rule'], d['cost_ratio']['n'],
                                                         d['whole_set']['cell'], d['whole_set']['n']))
    for title, keys, pooled in (('Right-or-wrong scores', costlib.GB, 'POOLED_RIGHT_WRONG'), ('Graded scores', costlib.GC, 'POOLED_GRADED')):
        sel = [(s, d) for s, d in by.items() if keys[0] in d]
        if not sel: continue
        L += ['', '%s: ratio (instances) by outcome, A = %s, B = %s.' % (title, a, b), '',
              '| Benchmark | ' + ' | '.join(k[0].upper() + k[1:] for k in keys) + ' |', '|---|' + '---:|' * len(keys)]
        for s, d in sel:
            label = 'Pooled' if s == pooled else d[keys[0]]['name']
            L.append('| %s | ' % label + ' | '.join(d[k]['cell'] if k in d else '--' for k in keys) + ' |')
    return '\n'.join(L) + '\n'


def cmd_cost(args):
    benchmarks = read_benchmarks(args.benchmarks)
    pairs, _ = _records(args)
    if not pairs:
        sys.exit('no paired instances of %r and %r in %s' % (args.a, args.b, args.records))
    if args.format == 'md':
        text = cost_md(pairs, benchmarks, args.a, args.b)
        if args.out:
            with open(args.out, 'w', encoding='utf-8') as f: f.write(text)
        else:
            sys.stdout.write(text)
    else:
        write_csv(cost_tables(pairs, benchmarks)[0], COST_COLUMNS, args.out)
    return 0


# ------------------------------------------------------------------ command line
def add_commands(sub):
    """Add ``stats``, ``report`` and ``cost`` to an ``argparse`` sub-parser collection."""
    records = str(paths.RESULTS / 'records.csv'); bench = str(paths.RESULTS / 'benchmarks.csv')
    p = sub.add_parser('stats', help='per-instance records -> one row per benchmark with interval, p and verdict (CSV)')
    p.add_argument('--records', default=records, help='per-instance records (default: results/records.csv)')
    p.add_argument('--benchmarks', default=bench, help='benchmark table with the method per benchmark (default: results/benchmarks.csv)')
    p.add_argument('--a', default='codex', help='agent A, value of the agent column (default: codex)')
    p.add_argument('--b', default='purpose_built', help='agent B (default: purpose_built); differences are A minus B')
    p.add_argument('--unified', action='store_true', help='one method for every benchmark instead of the per-benchmark methods of the paper')
    p.add_argument('--resamples', type=int, default=20000, help='bootstrap resamples of the unified method (default: 20000)')
    p.add_argument('--seed', type=int, default=20260923, help='bootstrap seed of the unified method (default: 20260923)')
    p.add_argument('--out', help='output CSV (default: standard output)')
    p.set_defaults(func=cmd_stats)
    p = sub.add_parser('report', help='rows -> the results table as Markdown or LaTeX')
    p.add_argument('--rows', default=str(paths.RESULTS / 'rows.csv'), help='rows written by the stats command (default: results/rows.csv)')
    p.add_argument('--benchmarks', default=bench, help='benchmark table with the group titles (default: results/benchmarks.csv)')
    p.add_argument('--format', choices=('md', 'tex'), default='md')
    p.add_argument('--out', help='output file (default: standard output)')
    p.set_defaults(func=cmd_report)
    p = sub.add_parser('cost', help='cost ratio per benchmark and cost by outcome from the cost_usd column')
    p.add_argument('--records', default=records, help='per-instance records with a cost_usd column (default: results/records.csv)')
    p.add_argument('--benchmarks', default=bench, help='benchmark table with score type and cost rule (default: results/benchmarks.csv)')
    p.add_argument('--a', default='codex'); p.add_argument('--b', default='purpose_built', help='ratios are cost of B divided by cost of A')
    p.add_argument('--format', choices=('csv', 'md'), default='csv')
    p.add_argument('--out', help='output file (default: standard output)')
    p.set_defaults(func=cmd_cost)


def _records(args):
    try:
        return read_pairs(args.records, args.a, args.b)
    except FileNotFoundError:
        sys.exit('records file not found: %s (give its location with --records)' % args.records)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m compare.stats.cli', description='Paired statistics, results table and cost tables.')
    sub = ap.add_subparsers(dest='command', required=True)
    add_commands(sub)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
