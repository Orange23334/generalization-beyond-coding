#!/usr/bin/env python3
"""The committed results table `results/rows.csv` holds the paper's printed table.

The expected values below are the printed cells of the paper's results table (20 benchmarks) and the
verdict counts 5 / 12 / 3. The test reads `results/rows.csv` and checks every printed cell against
them, and that each printed cell is the rounding of the unrounded value in the same row. No records are
needed; the statistics themselves are tested on synthetic inputs in `test_paired.py`.

    PYTHONPATH=<repository> python3 -m unittest tests.stats.test_rows_file      (or pytest)
"""
import collections
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from compare.stats import cli, paired  # noqa: E402

ROWS = os.path.join(REPO, 'results', 'rows.csv')

# benchmark: (purpose-built agent, n, Codex, purpose-built, difference, lower, upper, p, verdict, wins Codex/purpose-built)
EXPECTED = collections.OrderedDict([
    ('sstqa_zh', ('ASTRA', '191', '85.3', '77.5', '+7.9', '+1.2', '+15.9', '.003', 'codex', '19/4')),
    ('test_of_time', ('REMem-I', '280', '89.3', '82.5', '+6.8', '+2.9', '+11.0', '<.001', 'codex', '23/4')),
    ('mortarbench', ('CRIT', '90', '80.0', '73.3', '+6.7', '0.0', '+13.0', '.15', 'none', '9/3')),
    ('stark', ('ARK', '700', '72.9', '67.3', '+5.6', '+2.7', '+8.6', '<.001', 'codex', '68/29')),
    ('elaipbench', ('AgentSPEX', '403', '45.2', '45.7', '-0.5', '-5.1', '+4.0', '.91', 'none', '40/42')),
    ('frontierscience_research', ('FrontierAgent', '15', '73.3', '60.0', '+13.3', '0.0', '+33.3', '.50', 'none', '2/0')),
    ('biomni_eval1', ('S1-NexusAgent', '203', '86.2', '79.3', '+6.9', '+2.5', '+11.3', '.007', 'codex', '19/5')),
    ('crag', ('CacheRAG', '578', '68.2', '63.1', '+5.0', '+0.9', '+9.3', '.02', 'codex', '34/21')),
    ('industryor', ('ReLoop', '100', '75.0', '70.0', '+5.0', '-1.0', '+11.0', '.18', 'none', '7/2')),
    ('chembench', ('S1-NexusAgent', '330', '81.8', '80.0', '+1.8', '-1.2', '+4.8', '.31', 'none', '15/9')),
    ('multihiertt', ('MoCA', '261', '77.4', '75.9', '+1.5', '-1.5', '+4.6', '.45', 'none', '10/6')),
    ('scitab', ('CoT+MIPROv2', '306', '72.9', '71.9', '+1.0', '-2.3', '+4.2', '.70', 'none', '15/12')),
    ('matscibench', ('S1-NexusAgent', '244', '78.7', '78.7', '0.0', '-1.2', '+2.7', '1.00', 'none', '8/8')),
    ('financemath', ('MoCA', '200', '79.0', '79.0', '0.0', '-4.5', '+4.5', '1.00', 'none', '10/10')),
    ('gisa', ('SearchOS', '50', '60.8', '66.9', '-6.1', '-16.5', '+3.5', '.24', 'none', '22/15')),
    ('oolong', ('EnSI-RAG', '79', '74.6', '82.3', '-7.7', '-13.4', '-2.4', '.03', 'purpose_built', '7/17')),
    ('insightbench', ('DataSTORM', '25', '44.9', '55.3', '-10.3', '-14.5', '-4.6', '.004', 'purpose_built', '4/21')),
    ('bright', ('RARG', '106', '62.9', '60.8', '+2.1', '-1.6', '+5.8', '.27', 'none', '36/32')),
    ('medagentsbench', ('GSEM', '432', '47.9', '46.8', '+1.2', '-1.9', '+4.2', '.55', 'none', '25/20')),
    ('earthbench', ('Earth-Agent', '54', '61.1', '81.5', '-20.4', '-35.2', '-5.6', '.02', 'purpose_built', '4/15')),
])
VERDICTS = {'codex': 5, 'none': 12, 'purpose_built': 3}
PAIRS = 4647


def printed(r):
    return (r['name_b'], str(r['n']), r['print_a'], r['print_b'], r['print_delta'], r['print_ci_lo'], r['print_ci_hi'], r['print_p'],
            r['verdict'], '%s/%s' % (r['wins_a'], r['wins_b']))


class CommittedRows(unittest.TestCase):
    """results/rows.csv holds the paper's printed numbers (no records needed)."""

    def test_rows_file_equals_the_printed_table(self):
        import csv
        with open(ROWS, newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['benchmark'] for r in rows], list(EXPECTED))
        for r in rows:
            self.assertEqual(printed(r), EXPECTED[r['benchmark']], r['benchmark'])
        self.assertEqual(dict(collections.Counter(r['verdict'] for r in rows)), VERDICTS)
        self.assertEqual(sum(int(r['n']) for r in rows), PAIRS)

    def test_printed_cells_are_the_rounded_values(self):
        for r in cli.read_rows(ROWS):
            self.assertEqual(paired.cells(r)[1:], [r['print_a'], r['print_b'], r['print_delta'], r['print_ci_lo'], r['print_ci_hi'], r['print_p']])


if __name__ == '__main__':
    unittest.main()
