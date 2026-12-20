"""Shared definitions and loaders of the trace-label aggregation.

The aggregation reads four codes-only tables from one folder (`--labels` of `explain/aggregate.py`):

  failure_labels.csv            one row per failing agent-instance pair
  purpose_built_only_wins.csv   one row per instance that only the purpose-built agent solves
  codex_only_wins.csv           one row per instance that only the coding agent solves
  instances.csv                 one row per paired instance: failure flag of each agent and the winning side

`configure()` must be called before the stage modules (`failure_patterns`, `wins_purpose_built`, `wins_codex`) are
imported: they load the instance table when they are imported, as the scripts they come from did.

The statistics functions in the stage modules were written against working tables with other column names. They are
kept unchanged; `read_v2()` gives each released row the field names those functions read
(`row`, `id`, `arm`, ...), so the numerical code needs no change.
"""
import sys, os, json, csv, collections, random
from decimal import Decimal, ROUND_HALF_UP

sys.dont_write_bytecode = True

LABELS = None          # folder with the four tables (set by configure)
STATS = None           # output folder of the statistics (set by configure)
FIG = None             # output folder of the figures (set by configure; used by explain/plots)
INCLUDE_IB = True      # True = pool the 20 benchmarks; False = the 19 benchmarks without InsightBench
SENS = ''              # figures only: 'srcgold' draws the source-contradiction sensitivity variant of the heat map


def configure(labels, out, include_insightbench=True, figures=None, sens=''):
    """Set the input and output folders. Call this before importing a stage module or a plot module."""
    global LABELS, STATS, FIG, INCLUDE_IB, SENS
    LABELS = os.path.join(os.path.abspath(labels), '')
    STATS = os.path.join(os.path.abspath(out), '')
    INCLUDE_IB = bool(include_insightbench)
    SENS = sens
    os.makedirs(STATS, exist_ok=True)
    if figures is not None:
        FIG = os.path.join(os.path.abspath(figures), '')
        os.makedirs(FIG, exist_ok=True)


EPS = 1e-9                       # win / tie tolerance on continuous scores (one OOLONG pair differs by a floating-point residue)
CONT = {'bright', 'oolong', 'gisa', 'crag', 'insightbench'}   # continuous per-instance scores
ROWS20 = ['sstqa_zh', 'test_of_time', 'mortarbench', 'stark', 'elaipbench', 'bright', 'biomni_eval1', 'chembench',
          'crag', 'earthbench', 'frontierscience_research', 'industryor', 'matscibench', 'medagentsbench', 'multihiertt',
          'scitab', 'financemath', 'oolong', 'gisa', 'insightbench']
PB_NAME = {'sstqa_zh': 'ASTRA', 'test_of_time': 'REMem-I', 'mortarbench': 'CRIT', 'stark': 'ARK', 'elaipbench': 'AgentSPEX',
           'bright': 'RARG', 'biomni_eval1': 'S1-NexusAgent', 'chembench': 'S1-NexusAgent', 'crag': 'CacheRAG',
           'earthbench': 'Earth-Agent', 'frontierscience_research': 'FrontierAgent', 'industryor': 'ReLoop', 'matscibench': 'S1-NexusAgent',
           'medagentsbench': 'GSEM', 'multihiertt': 'MoCA', 'scitab': 'CoT+MIPROv2', 'financemath': 'MoCA*', 'oolong': 'EnSI-RAG',
           'gisa': 'SearchOS', 'insightbench': 'DataSTORM'}


def fails(row, v):
    """What counts as a failure (codebook, 'What counts as a failure'): binary score 0; CRAG truthfulness below 1;
    BRIGHT, OOLONG, GISA and InsightBench below 0.5. The failure flags of instances.csv were produced with this rule."""
    v = float(v)
    if row == 'crag' or row not in CONT:
        return v < 1
    return v < 0.5


def win(row, cdx, cmp):
    """Which side wins an instance: binary score, exactly one agent scores 1; continuous score, strictly higher by more
    than EPS. The `win` column of instances.csv was produced with this rule."""
    a, b = float(cdx), float(cmp)
    if row in CONT:
        if a > b + EPS: return 'codex_only'
        if b > a + EPS: return 'purpose_built_only'
        return 'tie'
    if a == 1 and b == 0: return 'codex_only'
    if a == 0 and b == 1: return 'purpose_built_only'
    return 'both_right' if a == 1 else 'both_wrong'


def hu(x, nd=2):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


# The information groups of the paper's results table (tab:l4l), benchmarks in the table's order.
GROUPS = [
    ('pipeline', 'Purpose-built agent converts or filters input that Codex reads in full',
     ['sstqa_zh', 'test_of_time', 'mortarbench', 'stark', 'elaipbench']),
    ('same', 'Both agents have the same information',
     ['frontierscience_research', 'biomni_eval1', 'crag', 'industryor', 'chembench', 'multihiertt', 'scitab', 'matscibench', 'financemath',
      'gisa', 'oolong', 'insightbench']),
    ('data', 'Purpose-built agent uses data or tools that Codex is not told about',
     ['bright', 'medagentsbench', 'earthbench']),
]
RES5 = {'earthbench', 'bright', 'medagentsbench'}   # the data-and-tools group


def use_ib():
    return INCLUDE_IB


# The pooled bootstraps resample benchmarks from this list, so its ORDER fixes the Monte Carlo draws. It is the order
# in which the paper's intervals were computed and is independent of the group assignment above.
ROW_ORDER_R2 = ['sstqa_zh', 'mortarbench', 'test_of_time', 'stark', 'elaipbench', 'frontierscience_research', 'industryor', 'matscibench',
                'medagentsbench', 'multihiertt', 'scitab', 'oolong', 'insightbench', 'financemath', 'gisa', 'crag', 'bright', 'chembench',
                'biomni_eval1', 'earthbench']
assert sorted(ROW_ORDER_R2) == sorted(r for _, _, rs in GROUPS for r in rs)


def rows_used(ib=None):
    ib = use_ib() if ib is None else ib
    return [r for r in ROW_ORDER_R2 if ib or r != 'insightbench']


def load_sets():
    """benchmark -> {instance: item} for the 20 instance sets, from instances.csv: the failure flag of each agent and
    the winning side of every paired instance."""
    out = {row: {} for row in ROWS20}
    with open(LABELS + 'instances.csv', newline='') as f:
        for r in csv.DictReader(f):
            out[r['benchmark']][r['instance']] = dict(row=r['benchmark'], id=r['instance'], cdx_fails=r['codex_fails'] == '1',
                                                      cmp_fails=r['purpose_built_fails'] == '1', win=r['win'])
    return out


def fail_outcome(o):
    """both_fail / codex_only_fail / purpose_built_only_fail / both_pass."""
    a, b = o['cdx_fails'], o['cmp_fails']
    return 'both_fail' if a and b else 'codex_only_fail' if a else 'purpose_built_only_fail' if b else 'both_pass'


FILES = {'failure': 'failure_labels.csv', 'rq4': 'purpose_built_only_wins.csv', 'rq5': 'codex_only_wins.csv'}
UNSPLIT = {'R-DATA': 'R-REACH', 'R-TOOL': 'R-REACH'}


def _adapt(kind, r):
    """One released row -> the record the statistics functions read.

    failure: `row`, `id`, `arm` (codex | purpose_built), `primary`, `_gold_source_contradiction` (bool).
    rq4 (purpose-built-only wins): `mech_c2` = the released code, `mech_c` = the code before the resource code is split
      into data and tool, `sub_c` = 'rdkit' when the row's `rdkit` flag is set (the only substring the rules test),
      `codex_attempted_c`, `v2_source` / `source` from `label_basis`.
    rq5 (Codex-only wins): `mech2` = the released code, `mechanism` = `code_detail`, `mech_conservative` = `code_strict`,
      `v2_source` / `b2_source` from `label_basis`.
    """
    o = dict(row=r['benchmark'], id=r['instance'])
    if kind == 'failure':
        o.update(arm=r['agent'], primary=r['primary'], secondary=r['secondary'] or None,
                 _gold_source_contradiction=(r['source_contradicts_key'] == '1') if r['source_contradicts_key'] != '' else None)
    elif kind == 'rq4':
        o.update(mech_c2=r['code'], mech_c=UNSPLIT.get(r['code'], r['code']), sub_c='rdkit' if r['rdkit'] == '1' else '',
                 codex_attempted_c='' if r['regrouped_to_explicit_step'] == '1' else r['codex_attempted_step'],
                 v2_source='two_annotators' if r['label_basis'] == 'two_annotators' else 'earlier',
                 source='own read' if r['label_basis'] == 'direct_read' else '', reason=r['reason'])
    else:
        o.update(mech2=r['code'], mechanism=r['code_detail'], mech_conservative=r['code_strict'],
                 v2_source='two_annotators' if r['label_basis'] == 'two_annotators' else 'earlier',
                 b2_source='hand' if r['label_basis'] == 'direct_read' else 'auto', reason=r['reason'], codex_used=r['codex_used'])
    return o


def read_v2(kind, ib=None):
    """kind in failure|rq4|rq5; benchmarks restricted to rows_used(ib). Rows keep the order of the file (the bootstraps
    of the win tables resample benchmarks in the order in which they first appear)."""
    rs = set(rows_used(ib))
    with open(LABELS + FILES[kind], newline='') as f:
        return [_adapt(kind, r) for r in csv.DictReader(f) if r['benchmark'] in rs]


def pct_hu(k, n, nd=0):
    return hu(100 * k / n, nd) if n else None


def dump(obj, path):
    json.dump(obj, open(path, 'w'), indent=1, ensure_ascii=False, default=float)
