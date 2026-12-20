#!/usr/bin/env python3
"""Unit tests of the tests, intervals, verdict rule, cost ratios and commands on tiny hand-made inputs.

Offline and fast; no records needed.

    PYTHONPATH=<repository> python3 -m unittest tests.stats.test_paired      (or pytest)
"""
import csv
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from compare.stats import cli, cost, paired  # noqa: E402


class Tests(unittest.TestCase):
    def test_mcnemar_exact(self):
        self.assertEqual(paired.mcnemar_p(0, 0), 1.0)
        self.assertEqual(paired.mcnemar_p(2, 0), 0.5)                    # 2 * (1/4)
        self.assertEqual(paired.mcnemar_p(5, 0), 0.0625)                 # 2 * (1/32)
        self.assertEqual(paired.mcnemar_p(0, 5), 0.0625)                 # symmetric
        self.assertEqual(paired.mcnemar_p(9, 3), 598 / 4096)             # 2 * (1 + 12 + 66 + 220) / 2^12
        self.assertEqual(paired.mcnemar_p(4, 4), 1.0)                    # capped at 1

    def test_signflip_exact_on_integer_differences(self):
        self.assertEqual(paired.signflip_exact_int([1, 1, 1]), 2 / 8)    # only +++ and --- reach |3|
        self.assertEqual(paired.signflip_exact_int([1, 0, 1, 1, 0]), 2 / 8)   # zeros carry no information
        self.assertEqual(paired.signflip_exact_int([1, -1]), 1.0)        # observed sum 0
        self.assertEqual(paired.signflip_exact_int([2, 1]), 2 / 4)       # sums -3, -1, 1, 3; |s| >= 3 twice
        self.assertEqual(paired.signflip_exact_int([1, 1, 1, 1, 1, 1]), 2 / 64)
        with self.assertRaises(AssertionError):
            paired.signflip_exact_int([0.5, 1])

    def test_signflip_over_clusters_exact(self):
        a = [1, 1, 1, 1, 1, 1, 1, 1]; b = [0] * 8
        p, g, hits = paired.signflip_cluster_exact(a, b, list('abcdefgh'))
        self.assertEqual((p, g, hits), (2 / 256, 8, 2))
        # the same eight instances in two clusters: only two of the four patterns are as extreme
        p, g, hits = paired.signflip_cluster_exact(a, b, list('aaaabbbb'))
        self.assertEqual((p, g, hits), (0.5, 2, 2))
        # clusters whose sums cancel
        self.assertEqual(paired.signflip_cluster_exact([1, 0], [0, 1], ['x', 'y'])[0], 1.0)

    def test_signflip_sampled(self):
        self.assertEqual(paired.sign_flip_p([0.3, 0.7], [0.3, 0.7]), 1.0)            # no difference at all
        p = paired.sign_flip_p([1.0] * 12, [0.0] * 12)
        self.assertEqual(p, paired.sign_flip_p([1.0] * 12, [0.0] * 12))              # fixed seed
        self.assertLess(p, 0.005)                                                    # exact value 2 / 4096
        self.assertGreaterEqual(p, 1 / 20001)
        one = paired.sign_flip_p([1.0] * 12, [0.0] * 12, clusters=['c'] * 12)        # one cluster: both signs are as extreme
        self.assertEqual(one, 1.0)

    def test_bootstrap(self):
        est, lo, hi, g = paired.boot_py([1.0, 1.0, 1.0], [0.5, 0.5, 0.5])
        self.assertEqual((est, lo, hi, g), (50.0, 50.0, 50.0, 3))                    # constant difference: degenerate interval
        # two clusters, one with difference 1 on both instances and one with 0: a resample is 0, 50 or 100
        cd = [1, 1, 0, 0]; cm = [0, 0, 0, 0]; cl = ['x', 'x', 'y', 'y']
        est, lo, hi, g = paired.boot_py(cd, cm, cl, B=2000)
        self.assertEqual((est, lo, hi, g), (50.0, 0.0, 100.0, 2))
        self.assertEqual(paired.boot_py(cd, cm, cl, B=2000), (est, lo, hi, g))       # fixed seed
        # the ratio estimator weights clusters by size
        est, lo, hi, g = paired.boot_py([1, 1, 1, 0], [0, 0, 0, 0], ['x', 'x', 'x', 'y'], B=2000)
        self.assertEqual((est, g), (75.0, 2))
        self.assertEqual((lo, hi), (0.0, 100.0))
        # without clusters every instance is its own cluster
        self.assertEqual(paired.boot_py(cd, cm, B=200)[3], 4)
        # bounds are order statistics of the resamples
        est, lo, hi, _ = paired.boot_py([1, 0, 1, 1, 0, 1, 1, 1], [0, 1, 0, 0, 0, 1, 0, 1])
        self.assertTrue(lo <= est <= hi)

    def test_wins_and_tolerance(self):
        self.assertEqual(paired.wins([1, 0, 1, 0], [0, 1, 1, 0]), (1, 1))
        self.assertEqual(paired.wins([0.5, 0.7], [0.5 + 3e-15, 0.2]), (1, 0))        # a difference below 1e-9 is a tie

    def test_verdict_rule(self):
        self.assertEqual(paired.verdict(0.049, 1.0), 'a')
        self.assertEqual(paired.verdict(0.049, -1.0), 'b')
        self.assertEqual(paired.verdict(0.05, 1.0), 'none')                          # strictly below .05
        self.assertEqual(paired.verdict(0.2, -30.0), 'none')
        self.assertEqual(paired.verdict(0.001, 0.0), 'none')

    def test_rounding_and_printing(self):
        self.assertEqual(str(paired.hu(0.25)), '0.3')                                # half up, not half to even
        self.assertEqual(str(paired.hu(0.35)), '0.4')
        self.assertEqual(str(paired.hu(2.675, 2)), '2.68')                           # on the shortest decimal form of the float
        self.assertEqual([paired.fmt_p(p) for p in (0.0004, 0.0026, 0.00949, 0.0192, 0.5, 0.996, 1.0)],
                         ['<.001', '.003', '.009', '.02', '.50', '1.00', '1.00'])
        self.assertEqual([paired.fmt_signed(v) for v in (0.04, -0.04, -0.05, 13.04, -7.68)], ['0.0', '0.0', '-0.1', '+13.0', '-7.7'])

    def test_paper_row(self):
        cd = [1, 1, 1, 1, 1, 0, 0, 1]; cm = [0, 0, 0, 0, 0, 1, 0, 1]
        r = paired.paper_row(cd, cm)
        self.assertEqual((r['n'], r['mean_a'], r['mean_b'], r['delta'], r['wins_a'], r['wins_b'], r['n_clusters']), (8, 75.0, 25.0, 50.0, 5, 1, 8))
        self.assertEqual(r['p'], paired.mcnemar_p(5, 1))
        self.assertEqual(paired.verdict(r['p'], r['delta']), 'none')                 # 5 against 1 is p = .22
        r = paired.paper_row([1, 0, -1, 1], [0, 0, 1, 0], method='bootstrap+signflip_exact')
        self.assertEqual(r['p'], paired.signflip_exact_int([1, 0, -2, 1]))
        r = paired.paper_row([0.9, 0.8, 0.2, 0.1], [0.1, 0.2, 0.1, 0.0], cl=['x', 'x', 'y', 'y'], method='bootstrap+signflip_cluster_exact')
        self.assertEqual((r['p'], r['n_clusters']), (0.5, 2))
        with self.assertRaises(ValueError):
            paired.paper_row(cd, cm, method='no such method')

    def test_stratified_macro_mean(self):
        strata = ['s', 's', 's', 't']; cd = [1.0, 1.0, 1.0, 0.0]; cm = [0.0, 0.0, 0.0, 0.0]
        r = paired.paper_row(cd, cm, strata=strata, method='stratified_bootstrap+signflip_mc')
        self.assertEqual((r['mean_a'], r['mean_b'], r['delta'], r['n_clusters']), (50.0, 0.0, 50.0, 2))   # macro mean, not 75
        self.assertEqual((r['ci_lo'], r['ci_hi']), (50.0, 50.0))                     # both strata are constant

    def test_unified_row_chooses_the_test(self):
        self.assertEqual(paired.unified_row([1, 0, 1], [0, 0, 1])['method'], 'bootstrap+mcnemar')
        self.assertEqual(paired.unified_row([1, 0, -1], [0, 0, 1])['method'], 'bootstrap+signflip_exact')
        self.assertEqual(paired.unified_row([0.5, 0.2], [0.1, 0.2])['method'], 'bootstrap+signflip_mc')
        self.assertEqual(paired.unified_row([0.5, 0.2], [0.1, 0.2], ['x', 'y'])['method'], 'bootstrap+signflip_cluster_exact')
        many = [str(i) for i in range(21)]
        self.assertEqual(paired.unified_row([0.5] * 21, [0.1] * 21, many, B=200)['method'], 'bootstrap+signflip_cluster_mc')
        r = paired.unified_row([1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0], B=500)
        self.assertEqual((r['p'], r['delta'], r['ci_lo'], r['ci_hi']), (2 / 64, 100.0, 100.0, 100.0))
        self.assertEqual(paired.verdict(r['p'], r['delta']), 'a')

    @unittest.skipIf(paired.np is None, 'numpy is not installed')
    def test_numpy_methods_run(self):
        cd = [0.9, 0.8, 0.7, 0.6]; cm = [0.1, 0.2, 0.3, 0.4]
        r = paired.paper_row(cd, cm, method='numpy_bootstrap+signflip_mc')
        self.assertEqual((r['p'], r['n_clusters']), (2 / 16, 4))                     # exact enumeration for 20 or fewer instances
        self.assertAlmostEqual(r['delta'], 50.0)
        r = paired.paper_row(cd, cm, cl=['x', 'x', 'y', 'y'], method='numpy_cluster_bootstrap+signflip_cluster_mc')
        self.assertEqual(r['n_clusters'], 2)
        self.assertAlmostEqual(r['p'], 0.5, delta=0.01)
        r = paired.paper_row([1, 1, 0, 1], [0, 1, 0, 0], cl=['x', 'x', 'y', 'y'], method='numpy_cluster_concat_bootstrap+mcnemar')
        self.assertEqual((r['n_clusters'], r['p']), (2, 0.5))
        self.assertEqual((r['ci_lo'], r['ci_hi']), (50.0, 50.0))                     # both clusters have a difference of 50 points

    def test_cost_groups_and_ratios(self):
        rows = [dict(a=1.0, b=1.0, cost_a=1.0, cost_b=2.0), dict(a=1.0, b=0.0, cost_a=1.0, cost_b=4.0),
                dict(a=0.0, b=0.0, cost_a=2.0, cost_b=1.0), dict(a=1.0, b=1.0, cost_a=None, cost_b=9.0)]
        self.assertEqual([cost.group(False, x) for x in rows[:3]], ['both right', 'only A right', 'both wrong'])
        self.assertEqual(cost.group(True, dict(a=0.5, b=0.5 + 1e-15)), 'equal scores')
        self.assertEqual(cost.group(False, dict(a=0.0, b=-1.0)), 'both wrong')       # a ternary score is right only at +1
        self.assertEqual(cost.cost_ratio(rows, 'both_right')['ratio'], 2.0)
        self.assertEqual(cost.cost_ratio(rows, 'all_pairs')['ratio'], 7.0 / 4.0)
        self.assertEqual(cost.cost_ratio(rows, 'both_half')['n'], 1)
        A = cost.analyze({'x': rows}, ['x'], set())
        t = A['rows']['x']
        self.assertEqual((t['n'], t['excluded_without_cost'], t['whole_set_ratio']), (3, 1, 7.0 / 4.0))
        self.assertEqual(t['groups']['only A right'], dict(n=1, cost_a=1.0, cost_b=4.0, ratio=4.0))
        self.assertIsNone(t['groups']['only B right']['ratio'])
        self.assertEqual(cost.cell(t['groups']['only A right']), '4.00 (1)')
        self.assertEqual(cost.cell(dict(n=1234, ratio=12.34)), '12.3 (1,234)')
        self.assertEqual(cost.cell(t['groups']['only B right']), '--')
        self.assertEqual(A['pooled_right_wrong']['both right']['ratio'], 2.0)

    def test_method_from_the_benchmark_table(self):
        pairs = {'toy': [dict(instance=str(i), seq=i, cluster='', stratum='', a=float(a), b=float(b), name_a='A', name_b='B')
                         for i, (a, b) in enumerate([(1, 0)] * 6 + [(0, 1)] + [(0, 0)] * 2)]}
        r = cli.compute_rows(pairs, {'toy': {'method': 'bootstrap+signflip_exact', 'name': 'Toy', 'group': 'g'}})[0]
        self.assertEqual((r['method'], r['name'], r['group']), ('bootstrap+signflip_exact', 'Toy', 'g'))
        self.assertEqual(r['p'], paired.signflip_exact_int([1] * 6 + [-1, 0, 0]))
        r = cli.compute_rows(pairs, {})[0]                                           # not listed: the unified method
        self.assertEqual((r['method'], r['p']), ('bootstrap+mcnemar', paired.mcnemar_p(6, 1)))
        self.assertEqual((r['wins_a'], r['wins_b'], r['verdict']), (6, 1, 'none'))   # 6 against 1 is p = .125

    def test_commands_on_a_small_file(self):
        lines = [['benchmark', 'agent', 'agent_name', 'instance', 'seq', 'cluster', 'stratum', 'score', 'status', 'cost_usd']]
        for i, (a, b) in enumerate([(1, 0)] * 6 + [(1, 1)] * 3 + [(0, 0)]):
            # written in reverse order: the seq column decides the order
            lines.append(['toy', 'codex', 'Codex', str(9 - i), 9 - i, '', '', float(a), 'scored', 0.5])
            lines.append(['toy', 'purpose_built', 'Special', str(9 - i), 9 - i, '', '', float(b), 'scored', 1.0])
        lines.append(['toy', 'codex', 'Codex', '10', 10, '', '', 1.0, 'scored', ''])          # no partner: left out
        lines.append(['toy', 'purpose_built', 'Special', '11', 11, '', '', '', 'timeout', ''])  # no score: left out
        with tempfile.TemporaryDirectory() as d:
            rec = os.path.join(d, 'records.csv'); rows = os.path.join(d, 'rows.csv'); none = os.path.join(d, 'absent.csv')
            with open(rec, 'w', newline='') as f:
                csv.writer(f).writerows(lines)
            pairs, skipped = cli.read_pairs(rec)
            self.assertEqual(skipped, {'toy': 1})
            self.assertEqual([e['seq'] for e in pairs['toy']], list(range(10)))
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(['stats', '--records', rec, '--benchmarks', none, '--out', rows, '--resamples', '500']), 0)
            self.assertIn('codex significantly better on 1', out.getvalue())
            r = cli.read_rows(rows)[0]
            self.assertEqual((r['benchmark'], r['n'], r['print_a'], r['print_b'], r['print_delta'], r['print_p'], r['verdict'], r['method']),
                             ('toy', 10, '90.0', '30.0', '+60.0', '.03', 'codex', 'bootstrap+mcnemar'))
            with redirect_stdout(io.StringIO()) as out:
                cli.main(['report', '--rows', rows, '--benchmarks', none])
            self.assertIn('| **toy** | **Special** | **10** | **90.0** | **30.0** |', out.getvalue())
            with redirect_stdout(io.StringIO()) as out:
                cli.main(['report', '--rows', rows, '--benchmarks', none, '--format', 'tex'])
            self.assertIn('\\textbf{toy} & \\textbf{Special} & \\textbf{10} & \\textbf{90.0} & \\textbf{30.0}', out.getvalue())
            with redirect_stdout(io.StringIO()) as out:
                cli.main(['cost', '--records', rec, '--benchmarks', none])
            got = {r['row']: r for r in csv.DictReader(io.StringIO(out.getvalue())) if r['benchmark'] == 'toy'}
            self.assertEqual((got['cost_ratio']['rule'], got['cost_ratio']['n'], got['cost_ratio']['cell']), ('both_right', '3', '2.00'))
            self.assertEqual(got['only A right']['cell'], '2.00 (6)')
            self.assertEqual(got['only B right']['cell'], '--')


if __name__ == '__main__':
    unittest.main()
