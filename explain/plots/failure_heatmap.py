"""Failure heat map (appendix figure of the paper): every failure of Codex (panel a) and of the purpose-built agent
(panel b) by pattern and benchmark, under the five groups of the failure map.

Cells give the share of that agent's own failures on that benchmark, with disputable gold answers and failures caused by
the deployment excluded; cell labels and the disputed share are rounded half-up on the exact counts. The right-hand
columns give the number of the agent's own failures (n) and the share of its scored failures set aside as a disputable
gold answer or scorer (disputed).

The module draws when it is imported (`explain/figures.py` imports it after `common.configure`). It writes
s4_failure_heatmap.pdf and s4_failure_heatmap.png into the figure folder.
"""
import collections
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from ..aggregation import common
from . import style as F
IB = common.use_ib()
SENS = common.SENS  # 'srcgold' -> source-contradiction GOLD_ISSUE counted as KNOWLEDGE_REASONING
L = common.read_v2('failure', True)
if SENS == 'srcgold':
    for r in L:
        if r['primary'] == 'GOLD_ISSUE' and r.get('_gold_source_contradiction'): r['primary'] = 'KNOWLEDGE_REASONING'
FAMS = [('Retrieval failure', ['ACCESS_GAP', 'RETRIEVAL_MISS']), ('Processing loss', ['EVIDENCE_LOSS', 'SELECTION_ERROR']),
        ('Reasoning error', ['TASK_MISREAD', 'KNOWLEDGE_REASONING', 'COMPUTATION']), ('Early termination', ['BUDGET_STOP', 'TOOL_RUNTIME', 'ABSTAIN']),
        ('Format error', ['OUTPUT_FORMAT'])]
SET_ASIDE = ('GOLD_ISSUE', 'INFRA')  # disputable gold answers and failures caused by the deployment are not the agents' own
CODES = [c for _, cs in FAMS for c in cs]
SHORT = {'ACCESS_GAP': 'Not accessible', 'RETRIEVAL_MISS': 'Accessible, not found', 'EVIDENCE_LOSS': 'Lost in processing',
         'SELECTION_ERROR': 'Correct candidate dropped', 'TASK_MISREAD': 'Task misread', 'KNOWLEDGE_REASONING': 'Wrong conclusion',
         'COMPUTATION': 'Computation', 'BUDGET_STOP': 'Own step limit', 'TOOL_RUNTIME': 'Own tool error', 'ABSTAIN': 'Declined to answer',
         'OUTPUT_FORMAT': 'Answer format', 'INFRA': 'Our deployment', 'GOLD_ISSUE': 'Disputable gold'}
FAMSHORT = {'Retrieval failure': 'Retrieval\nfailure',
             'Processing loss': 'Processing\nloss', 'Reasoning error': 'Reasoning\nerror', 'Early termination': 'Early\ntermination', 'Format error': 'Format\nerror'}

# Rows: the three information groups of the paper's results table, benchmarks in the table's order (common.GROUPS).
_T1_ORDER = {g: [r for r in rs if IB or r != 'insightbench'] for g, _, rs in common.GROUPS}
REGIME = [('Loss', _T1_ORDER['pipeline']), ('Same', _T1_ORDER['same']), ('Reach', _T1_ORDER['data'])]
NAME = {'sstqa_zh': 'SSTQA (zh) / ASTRA', 'stark': 'STaRK-PrimeKG / ARK', 'test_of_time': 'Test of Time / REMem-I', 'mortarbench': 'MortarBench / CRIT',
        'elaipbench': 'ELAIPBench / AgentSPEX', 'crag': 'CRAG / CacheRAG', 'earthbench': 'EarthBench / Earth-Agent', 'chembench': 'ChemBench / S1',
        'biomni_eval1': 'Biomni-Eval1 / S1', 'bright': 'BRIGHT / RARG', 'multihiertt': 'MultiHiertt / MoCA*', 'industryor': 'IndustryOR / ReLoop',
        'scitab': 'SciTab / CoT+MIPROv2', 'financemath': 'FinanceMath / MoCA*', 'medagentsbench': 'MedAgentsBench / GSEM', 'matscibench': 'MatSciBench / S1',
        'oolong': 'OOLONG / EnSI-RAG', 'frontierscience_research': 'FrontierScience / FrontierAgent', 'gisa': 'GISA / SearchOS',
        'insightbench': 'InsightBench / DataSTORM'}
ROWS = [r for _, rs in REGIME for r in rs]
L = [r for r in L if r['row'] in ROWS]
def save(fig, name):
    tag = '_' + SENS if SENS else ''
    tag += '' if IB else '_ib19'
    for ext in ('pdf', 'png'): fig.savefig(common.FIG + name + tag + '.' + ext, dpi=300 if ext == 'png' else None)
lab = {(r['row'], str(r['id']), r['arm']): r['primary'] for r in L}
def counts(arm, sel=lambda r: True):
    c = collections.defaultdict(collections.Counter)
    for r in L:
        if r['arm'] == arm and sel(r): c[r['row']][r['primary']] += 1
    return c
CNT = {a: counts(a) for a in ('codex', 'purpose_built')}
def genuine(c): return {k: v for k, v in c.items() if k not in SET_ASIDE}
def heat_panel(ax, arm, cmap, title, cnt, show_gold=True):
    allc = collections.Counter(); [allc.update(cnt[r]) for r in ROWS]
    blocks = [('All benchmarks', allc)] + [(NAME[r], cnt[r]) for r in ROWS]
    ypos = []; y = 0
    for i in range(len(blocks)):
        if i == 1: y += 0.5
        if i > 1 and [g for g, rs in REGIME if ROWS[i - 2] in rs] != [g for g, rs in REGIME if ROWS[i - 1] in rs]: y += 0.35
        ypos.append(y); y += 1
    xpos = []; x = 0
    for fi, (f, cs) in enumerate(FAMS):
        if fi: x += 0.3
        for c in cs: xpos.append(x); x += 1
    for i, (name, c) in enumerate(blocks):
        g = genuine(c); n = sum(g.values()); yy = ypos[i]
        for j, xx in enumerate(xpos):
            k = g.get(CODES[j], 0); v = 100 * k / n if n else 0
            ax.add_patch(plt.Rectangle((xx - 0.48, yy - 0.46), 0.96, 0.92, facecolor=cmap(min(v, 60) / 60) if v > 0 else '#f5f4f0', edgecolor='white', linewidth=0.6))
            if v >= 0.5: ax.text(xx, yy, str((200 * k + n) // (2 * n)), ha='center', va='center', fontsize=5.8, color='white' if v >= 33 else F.INK)
        ax.text(xpos[-1] + 1.0, yy, f'{n}', ha='left', va='center', fontsize=5.9, color=F.INK2)
        if show_gold:
            tot = sum(c.values()); gp = 100 * c.get('GOLD_ISSUE', 0) / tot if tot else 0
            ax.text(xpos[-1] + 2.4, yy, '%d%%' % ((200 * c.get('GOLD_ISSUE', 0) + tot) // (2 * tot)) if tot else '', ha='left', va='center', fontsize=5.9, color=F.MUTED)
    ax.set_xlim(-0.6, xpos[-1] + (3.5 if show_gold else 1.9)); ax.set_ylim(ypos[-1] + 0.6, -2.0)
    ax.set_yticks(ypos); ax.set_yticklabels([b[0] for b in blocks], fontsize=6.3); ax.get_yticklabels()[0].set_fontweight('bold')
    ax.set_xticks(xpos); ax.set_xticklabels([SHORT[c] for c in CODES], fontsize=6.0, rotation=40, ha='right', rotation_mode='anchor')
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    x0 = 0
    for f, cs in FAMS:
        xs = xpos[x0:x0 + len(cs)]; x0 += len(cs)
        ax.text((xs[0] + xs[-1]) / 2, -0.72, FAMSHORT[f], ha='center', va='bottom', fontsize=6.2, color=F.INK, fontweight='bold', linespacing=1.0)
        ax.plot([xs[0] - 0.45, xs[-1] + 0.45], [-0.58, -0.58], color=F.AXIS, lw=0.6)
    ax.text(xpos[-1] + 1.0, -0.72, 'n', ha='left', va='bottom', fontsize=6.3, color=F.INK, fontweight='bold')
    if show_gold: ax.text(xpos[-1] + 2.4, -0.72, 'disputed', ha='left', va='bottom', fontsize=6.3, color=F.MUTED, fontweight='bold')
    ax.set_title(title, loc='left', fontsize=8, pad=4)

cmap_c = LinearSegmentedColormap.from_list('c', ['#e6eef7', '#7fa8cf', F.CODEX, '#0b3a66'])
cmap_s = LinearSegmentedColormap.from_list('s', ['#fbeee2', '#e3a878', F.SPEC, '#7a3f05'])
def heat_fig(cnts, name, ta, tb):
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 10.0))
    heat_panel(axes[0], 'codex', cmap_c, ta, cnts['codex']); heat_panel(axes[1], 'purpose_built', cmap_s, tb, cnts['purpose_built'])
    fig.subplots_adjust(hspace=0.40, left=0.24, right=0.98, top=0.965, bottom=0.085); save(fig, name); plt.close(fig)
heat_fig(CNT, 's4_failure_heatmap', 'a  Codex: pattern of its own failures (% per benchmark)',
         'b  Purpose-built agent: pattern of its own failures (% per benchmark)')
