"""Failure map (Figure 4 of the paper): what each agent's own failures are, by group and benchmark.

One heat map. Each failure group is a PAIR of adjacent columns, Codex (blue ramp) then the purpose-built agent (orange
ramp), so the two agents are compared cell to cell. Cell = share of that agent's own failures on the row that fall in
the group; disputable gold answers and failures caused by the deployment are left out of the shares. The first row
pools the counts over all benchmarks and is checked against the pooled group shares of `pattern_stats_*.json` (run
`explain/aggregate.py` first). The two grey n columns at the right are each agent's number of own failures on the row,
each followed by a neutral bar proportional to it (per-benchmark rows only), so a row resting on a handful of failures
shows next to no bar.

Printing rules:
  - every cell prints its share as a whole percent with the % sign; the n columns are bare integers;
  - each agent's five shares in a row are rounded by the largest-remainder method on the exact counts, so they sum to
    exactly 100%; ties in the remainder go to the larger count, then to the earlier group; a non-zero count is shown as
    at least 1% (`aggregation/rounding.py`);
  - colour follows the share through one mild power norm (gamma 0.7) shared by both ramps, so 5-25% shares still
    separate; both ramps share one lightness scale, so the same share is equally heavy in both colours;
  - the dark numbers inside the cells keep the ink #0b0b0b: with the lighter ink of the labels the worst contrast of a
    printed share would fall below this script's floor of 4.2; the switch from dark to white numbers is the whole
    percent that maximises the worst contrast over every printable share.

The module draws when it is imported (`explain/figures.py` imports it after `common.configure`). It writes
s4_failure_map.pdf, s4_failure_map.png and s4_failure_map_shares.json (every count and printed share) into the figure
folder.
"""
import collections
import json
import os

import numpy as np

from ..aggregation import common
from ..aggregation.rounding import shown_pct, lr_shares
from . import style as F  # noqa: E402  (sets rcParams: DejaVu Sans, pdf.fonttype 42)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# The paper's palette for this figure, set here only (the style module itself is unchanged)
OLD_CODEX, OLD_SPEC = F.CODEX, F.SPEC                    # '#1764ab', '#be650b': the endpoints the ramp anchors were tuned to
F.CODEX, F.SPEC = '#2563eb', '#ea580c'                   # Codex blue, purpose-built agent orange
F.INK, F.INK2 = '#1f2328', '#4b5259'                     # ink, secondary
CELL_INK = '#0b0b0b'                                     # dark share numbers inside the cells (see the module docstring)

IB = common.use_ib()
TAG = 'ib20' if IB else 'ib19'
OUT = common.FIG + 's4_failure_map' + ('' if IB else '_ib19')

# ---------------------------------------------------------------- data
FAM_OF = {'ACCESS_GAP': 0, 'RETRIEVAL_MISS': 0,
          'EVIDENCE_LOSS': 1, 'SELECTION_ERROR': 1,
          'TASK_MISREAD': 2, 'KNOWLEDGE_REASONING': 2, 'COMPUTATION': 2,
          'BUDGET_STOP': 3, 'TOOL_RUNTIME': 3, 'ABSTAIN': 3,
          'OUTPUT_FORMAT': 4}
SET_ASIDE = ('GOLD_ISSUE', 'INFRA')  # disputable gold answers and failures caused by the deployment are not the agents' own
FAM_KEYS = ['Retrieval failure', 'Processing loss', 'Reasoning error', 'Early termination', 'Format error']  # pattern_stats keys
FAM_HDR = ['Retrieval\nfailure', 'Processing\nloss', 'Reasoning\nerror', 'Early\ntermination', 'Format\nerror']
N_LEAD = 2  # the first two families (where the systems diverge) get a bold header

# Rows: the three information groups of the paper's results table, benchmarks in the table's order (common.GROUPS).
_T1_ORDER = {g: [r for r in rs if IB or r != 'insightbench'] for g, _, rs in common.GROUPS}
GROUPS = [
    ('Purpose-built agent converts or filters input that Codex reads in full', _T1_ORDER['pipeline']),
    ('Both agents have the same information', _T1_ORDER['same']),
    ('Purpose-built agent uses data or tools that Codex is not told about', _T1_ORDER['data']),
]
NAME = {'sstqa_zh': 'SSTQA (zh)', 'test_of_time': 'Test of Time', 'stark': 'STaRK-PrimeKG', 'mortarbench': 'MortarBench',
        'elaipbench': 'ELAIPBench', 'crag': 'CRAG', 'earthbench': 'EarthBench', 'bright': 'BRIGHT',
        'biomni_eval1': 'Biomni-Eval1', 'chembench': 'ChemBench', 'multihiertt': 'MultiHiertt', 'industryor': 'IndustryOR',
        'scitab': 'SciTab', 'financemath': 'FinanceMath', 'medagentsbench': 'MedAgentsBench', 'matscibench': 'MatSciBench',
        'oolong': 'OOLONG', 'frontierscience_research': 'FrontierScience', 'gisa': 'GISA', 'insightbench': 'InsightBench'}
ARMS = ('codex', 'purpose_built')
ROWS = [r for _, rs in GROUPS for r in rs]

labels = common.read_v2('failure', True)
labels = [r for r in labels if r['row'] in ROWS]
assert set(r['row'] for r in labels) == set(ROWS), 'row set differs from the benchmarks'
assert set(r['arm'] for r in labels) == set(ARMS)
assert set(r['primary'] for r in labels) <= set(FAM_OF) | set(SET_ASIDE)
cnt = {a: collections.defaultdict(lambda: np.zeros(5)) for a in ARMS}
for r in labels:
    if r['primary'] not in SET_ASIDE:
        cnt[r['arm']][r['row']][FAM_OF[r['primary']]] += 1
pooled = {a: sum((cnt[a][r] for r in ROWS), np.zeros(5)) for a in ARMS}

# the pooled row must reproduce the family shares reported in pattern_stats.json
ps = json.load(open(common.STATS + f'pattern_stats_{TAG}.json'))['families']
for a in ARMS:
    n = pooled[a].sum()
    for j, k in enumerate(FAM_KEYS):
        k_n, k_tot, k_pct = ps[a][k][:3]
        assert (pooled[a][j], n) == (k_n, k_tot), (a, k, pooled[a][j], n, k_n, k_tot)
        assert round(100 * pooled[a][j] / n, 1) == k_pct, (a, k)
_g = json.load(open(common.STATS + f'pattern_stats_{TAG}.json'))['gold']
assert int(pooled['codex'].sum()) == _g['codex']['genuine'] and int(pooled['purpose_built'].sum()) == _g['purpose_built']['genuine']


# ---------------------------------------------------------------- colour
def _lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def ok_lightness(color):
    r, g, b = _lin(to_rgb(color))
    lms = np.cbrt([0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
                   0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
                   0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b])
    return 0.2104542553 * lms[0] + 0.7936177850 * lms[1] - 0.0040720468 * lms[2]


def ok_lch(color):
    """sRGB -> OKLCh (L, C, hue in degrees)."""
    r, g, b = _lin(to_rgb(color))
    lms = np.cbrt([0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
                   0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
                   0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b])
    L = 0.2104542553 * lms[0] + 0.7936177850 * lms[1] - 0.0040720468 * lms[2]
    a = 1.9779984951 * lms[0] - 2.4285922050 * lms[1] + 0.4505937099 * lms[2]
    b_ = 0.0259040371 * lms[0] + 0.7827717662 * lms[1] - 0.8086757660 * lms[2]
    return float(L), float(np.hypot(a, b_)), float(np.degrees(np.arctan2(b_, a)) % 360)


def oklch_hex(L, C, h):
    """OKLCh -> sRGB hex; chroma is reduced until the colour is inside the sRGB gamut."""
    for c in np.linspace(C, 0, 60):
        a, b = c * np.cos(np.radians(h)), c * np.sin(np.radians(h))
        l_, m_, s_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, (L - 0.1055613458 * a - 0.0638541728 * b) ** 3, \
                     (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
        rgb = np.array([4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
                        -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
                        -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_])
        if rgb.min() >= -1e-4 and rgb.max() <= 1 + 1e-4:
            rgb = np.clip(rgb, 0, 1)
            srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
            return '#' + ''.join(f'{int(round(255 * v)):02x}' for v in srgb)
    raise ValueError


# Both ramps share one lightness scale: value v in (0, 100] -> OKLab L = L_HI - (L_HI - L_LO) * v / 100, so the same
# share is equally heavy in a Codex cell and in the purpose-built cell beside it.
L_HI, L_LO = 0.93, 0.35
OLD_RAMP_ANCHORS = {  # the anchors as tuned to the endpoints of the style module
    'codex': [oklch_hex(L_HI, 0.028, 250), oklch_hex(0.844, 0.055, 249), oklch_hex(0.702, 0.095, 250), OLD_CODEX,
              oklch_hex(L_LO, 0.09, 253)],
    'purpose_built': [oklch_hex(L_HI, 0.034, 66), '#edc39c', '#d98a45', OLD_SPEC, '#a8560a', oklch_hex(L_LO, 0.085, 52)],
}


def rederive(anchors, old_end, new_end):
    """The tuned anchors at the new endpoint's hue. Each intermediate anchor keeps its OKLab lightness (so its place on the
    shared lightness scale), takes the new endpoint's OKLCh hue, and has its chroma scaled by new/old endpoint chroma, so the
    ramp's chroma profile keeps its shape around the more saturated endpoint; oklch_hex reduces the chroma to the sRGB gamut
    where needed. The old endpoint is replaced by the new colour."""
    c_old, (_, c_new, h_new) = ok_lch(old_end)[1], ok_lch(new_end)
    return [new_end if c == old_end else oklch_hex(ok_lch(c)[0], ok_lch(c)[1] * c_new / c_old, h_new) for c in anchors]


RAMP_ANCHORS = {'codex': rederive(OLD_RAMP_ANCHORS['codex'], OLD_CODEX, F.CODEX),
                'purpose_built': rederive(OLD_RAMP_ANCHORS['purpose_built'], OLD_SPEC, F.SPEC)}


def ramp(anchors):
    pos = [min(1, max(0, (L_HI - ok_lightness(c)) / (L_HI - L_LO))) for c in anchors]
    pos[0], pos[-1] = 0.0, 1.0
    return LinearSegmentedColormap.from_list('r', list(zip(pos, anchors)))


CMAP = {a: ramp(RAMP_ANCHORS[a]) for a in ARMS}
GAMMA = 0.7  # one mild power norm on both ramps: spreads the 5-25% range, keeps the order (tone rises with the share)


def tone(share):
    """Share in % -> position on the ramp."""
    return (share / 100) ** GAMMA


for a in ARMS:  # sequential check: lightness falls monotonically with the value on both ramps
    Ls = [ok_lightness(CMAP[a](t)[:3]) for t in np.linspace(0, 1, 101)]
    assert all(np.diff(Ls) < 0), a
ZERO = '#f1f3f5'  # near-white neutral for a group with no failures (the palette's light panel)
assert ok_lightness(ZERO) > ok_lightness(CMAP['codex'](0.0)[:3]) - 0.02


def rel_lum(color):
    r, g, b = _lin(to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(fg, bg):
    hi, lo = sorted((rel_lum(fg), rel_lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# One white/ink switch point (in share %) for both ramps: the whole percent that maximises the worst contrast of the
# number that is actually printed, over every printable share (0-100) on both ramps.
def worst_contrast(t_white):   # every cell prints, so every share 0-100
    return min(contrast('white' if v >= t_white else CELL_INK, CMAP[a](tone(v))[:3] if v > 0 else to_rgb(ZERO))
               for a in ARMS for v in range(0, 101))


WHITE_FROM = max(range(30, 81), key=worst_contrast)
assert worst_contrast(WHITE_FROM) >= 4.2, worst_contrast(WHITE_FROM)

ANEC = 0  # an agent with fewer failures than this on a row would be drawn hollow, framed in the share's own ramp colour,
#           with the number in grey and the row label in grey; 0 = no cell is drawn hollow (the paper's figure)
assert contrast(F.INK2, ZERO) >= 4.5
N_BAR = '#d0d7de'  # neutral bars beside the n counts (the palette's hairline gray)
OUTLINE_PT = 0.9                # frame of an anecdotal cell
OUTLINE_IN = OUTLINE_PT / 72

# ---------------------------------------------------------------- layout (all in inches, y grows downward)
W = 5.5
FS_ROW, FS_HDR, FS_CELL, FS_N, FS_GRP, FS_KEY = 7.5, 7, 7, 7, 7, 7
P_ROW = 0.142        # row pitch
GAP = 0.010          # white gap between adjacent cells, also between the two cells of a pair (~2 px at 220 dpi)
FAM_GAP = 0.070      # extra space between two groups (the pair reads as one unit)
N_GAP = 0.06         # space between the last family and the n columns
BAND = 0.150         # height of the band that carries a group label
POOL_EXTRA = 0.050   # extra space that sets the pooled row apart
KEY_H = 0.032        # height of the thin colour keys above each column

fig = plt.figure(figsize=(W, 4.0), dpi=220)  # measure text at the PNG resolution (100 dpi under-measures)
R = fig.canvas.get_renderer()


def text_size(s, **kw):
    t = fig.text(0, 0, s, **kw)
    bb = t.get_window_extent(R)
    t.remove()
    return bb.width / fig.dpi, bb.height / fig.dpi


row_names = ['All benchmarks'] + [NAME[r] for r in ROWS]
label_w = max(text_size(s, fontsize=FS_ROW, fontweight='bold' if i == 0 else 'normal')[0]
              for i, s in enumerate(row_names))
hdr_h = max(text_size(s, fontsize=FS_HDR, fontweight='bold', linespacing=1.05)[1] for s in FAM_HDR)
NUM_W = text_size('0000', fontsize=FS_N)[0]                          # the count, right-aligned
N_BW = 0.12                                                          # bar length at the largest per-benchmark n
N_SEP = 0.03                                                         # count-to-bar space
n_w = NUM_W + N_SEP + N_BW + 0.04                                    # one n column (count, bar, spacing)

X_LAB = 0.04 + label_w + 0.07                                        # left edge of the first pair
P_COL = (W - X_LAB - 4 * FAM_GAP - N_GAP - 2 * n_w) / 10           # one cell column; ink ends 0.04 in from the right,
#                                                                     the same margin as on the left
X_FAM = [X_LAB + j * (2 * P_COL + FAM_GAP) for j in range(5)]        # left edge of each pair
X_N = X_FAM[4] + 2 * P_COL + N_GAP                                   # left edge of the Codex n column
X_COL = {a: [x + i * P_COL for x in X_FAM] for i, a in enumerate(ARMS)}
for j in range(5):  # every family header fits inside its pair
    assert text_size(FAM_HDR[j], fontsize=FS_HDR, fontweight='bold' if j < N_LEAD else 'normal')[0] < 2 * P_COL + FAM_GAP - 0.02, FAM_HDR[j]

Y_HDR_BOT = 0.03 + hdr_h                  # family headers sit on this line
Y_BASE = Y_HDR_BOT - text_size('g', fontsize=FS_HDR)[1] * 0.22  # common baseline of the (last) header lines
Y_KEY = Y_HDR_BOT + 0.035                 # top of the colour keys
y = Y_KEY + KEY_H + 0.030
layout = [('All benchmarks', None, y)]
y += P_ROW + POOL_EXTRA
group_y = []
for gname, rs in GROUPS:
    group_y.append((gname, y + 0.56 * BAND))
    y += BAND
    for r in rs:
        layout.append((NAME[r], r, y))
        y += P_ROW
H = y + 0.035  # bottom margin about equal to the top one
assert H <= 4.3, H

fig.set_size_inches(W, H)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis('off')

PRINT_ALL = True   # every cell prints its share
printed = []
SHARES = []


def share_str(p):
    """The one share format: a whole percent with the % sign."""
    return f'{int(p)}%'


# the widest share label ('100%') fits inside a cell with at least 0.02 in on each side
CELL_PAD = (P_COL - GAP - text_size(share_str(100), fontsize=FS_CELL)[0]) / 2
assert CELL_PAD >= 0.02, CELL_PAD

HUE = {'codex': F.CODEX, 'purpose_built': F.SPEC}
N_BH = 0.050                   # height of the n bars
N_MAX = max(cnt[a][r].sum() for a in ARMS for r in ROWS)

# ---------------------------------------------------------------- draw
for nm, r, yt in layout:
    pooled_row = r is None
    wt = 'bold' if pooled_row else 'normal'
    yc = yt + P_ROW / 2
    anec = {a: not pooled_row and cnt[a][r].sum() < ANEC for a in ARMS}
    ax.text(X_LAB - 0.07, yc, nm, ha='right', va='center', fontsize=FS_ROW, fontweight=wt,
            color=F.INK2 if any(anec.values()) else F.INK)
    for i, a in enumerate(ARMS):
        v = pooled[a] if pooled_row else cnt[a][r]
        n = int(v.sum())
        LR = lr_shares(v)
        SHARES.append(dict(row=r or 'all', name=nm, arm=a, n=n, counts=[int(x) for x in v], shares_lr=LR,
                           shares_half_up_c33=[shown_pct(x, n) for x in v], sum_half_up_c33=sum(shown_pct(x, n) for x in v),
                           anecdotal=bool(anec[a]), nonzero_count_printed_as_0=[j for j in range(5) if v[j] > 0 and LR[j] == 0]))
        for j in range(5):
            s = 100 * v[j] / n if n else 0.0
            x = X_COL[a][j]
            fc = CMAP[a](tone(s))[:3] if s > 0 else ZERO
            if anec[a] and s > 0:  # anecdotal: a hollow cell, framed in the share's own ramp colour
                ins = GAP / 2 + OUTLINE_IN / 2
                ax.add_patch(Rectangle((x + ins, yt + ins), P_COL - 2 * ins, P_ROW - 2 * ins, facecolor=ZERO,
                                       edgecolor=fc, linewidth=OUTLINE_PT, joinstyle='miter'))
            else:
                ax.add_patch(Rectangle((x + GAP / 2, yt + GAP / 2), P_COL - GAP, P_ROW - GAP,
                                       facecolor=fc, edgecolor='none', linewidth=0))
            shown = LR[j]   # largest-remainder rounding; every cell prints
            if True:
                t = ax.text(x + P_COL / 2, yc, share_str(shown), ha='center', va='center', fontsize=FS_CELL,
                            color=F.INK2 if anec[a] else 'white' if shown >= WHITE_FROM else CELL_INK)
                printed.append(('share', nm, a, j, t.get_text()))
        # n: the count, then (per-benchmark rows only) a neutral bar whose length is proportional to it, so a row
        # resting on a handful of failures shows next to no bar
        xr = X_N + i * n_w + NUM_W
        ax.text(xr, yc, f'{n}', ha='right', va='center', fontsize=FS_N, color=F.INK2)
        printed.append(('n', nm, a, None, f'{n}'))
        if not pooled_row:
            ax.add_patch(Rectangle((xr + N_SEP, yc - N_BH / 2), max(N_BW * n / N_MAX, 0.008), N_BH,
                                   facecolor=N_BAR, edgecolor='none', linewidth=0))

for gname, gy in group_y:
    ax.text(0.04, gy, gname, ha='left', va='center', fontsize=FS_GRP, color=F.INK2, style='italic')

# family headers (one per pair, bold for the two lead families) and a thin colour key above every column
for j, h in enumerate(FAM_HDR):
    ax.text(X_FAM[j] + P_COL, Y_BASE, h, ha='center', va='baseline', fontsize=FS_HDR, linespacing=1.05,
            color=F.INK if j < N_LEAD else F.INK2, fontweight='bold' if j < N_LEAD else 'normal')
    for a in ARMS:
        ax.add_patch(Rectangle((X_COL[a][j] + GAP / 2, Y_KEY), P_COL - GAP, KEY_H, facecolor=HUE[a], edgecolor='none'))
for i, a in enumerate(ARMS):
    ax.add_patch(Rectangle((X_N + i * n_w, Y_KEY), n_w - 0.04, KEY_H, facecolor=HUE[a], edgecolor='none'))
ax.text(X_N + n_w - 0.02, Y_BASE, 'n', ha='center', va='baseline', fontsize=FS_HDR, color=F.INK2, style='italic')

# key, explained once, in the empty corner above the row labels
sq = 0.075
key_rows = [('codex', 'Codex'), ('purpose_built', 'Purpose-built')]
lh = 0.125
for i, (a, t) in enumerate(key_rows):
    yk = Y_KEY + KEY_H / 2 - (len(key_rows) - 1 - i) * lh
    ax.add_patch(Rectangle((0.04, yk - sq / 2), sq, sq, facecolor=HUE[a], edgecolor='none'))
    ax.text(0.04 + sq + 0.05, yk, t, ha='left', va='center', fontsize=FS_KEY, color=F.INK)

import re as _re  # one format: every share is '<int>%', every count '<int>'
assert all(_re.fullmatch(r'[0-9]{1,3}%', t) for k, *_, t in printed if k == 'share')
assert all(_re.fullmatch(r'[0-9]+', t) for k, *_, t in printed if k == 'n')
assert all(sum(x['shares_lr']) == 100 for x in SHARES if x['n'])
json.dump(dict(script=os.path.basename(__file__), groups=[h.replace('\n', ' ') for h in FAM_HDR], white_from=WHITE_FROM, anecdotal_threshold=ANEC,
               anecdotal=sorted({x['name'] + ' (' + x['arm'] + ', n=' + str(x['n']) + ')' for x in SHARES if x['anecdotal']}),
               rows_whose_half_up_shares_did_not_sum_to_100=sorted({x['name'] + ' (' + x['arm'] + ': ' + str(x['sum_half_up_c33']) + ')'
                                                                     for x in SHARES if x['n'] and x['sum_half_up_c33'] != 100}),
               nonzero_counts_printed_as_0=[(x['name'], x['arm'], j) for x in SHARES for j in x['nonzero_count_printed_as_0']],
               rows=SHARES), open(OUT + '_shares.json', 'w'), indent=1)
fig.savefig(OUT + '.pdf')
fig.savefig(OUT + '.png', dpi=220)
print(f'shares printed {sum(k == "share" for k, *_ in printed)}, counts {sum(k == "n" for k, *_ in printed)}; '
      f'100% label padding {CELL_PAD:.3f} in per side')
print(f'wrote {OUT}.pdf/.png  size {W:.2f} x {H:.2f} in; cell {P_COL:.3f} in; white text from {WHITE_FROM}%; '
      f'right ink edge {X_N + 2 * n_w - 0.04:.3f} in')
for a in ARMS:
    print(a, int(pooled[a].sum()), [round(100 * x / pooled[a].sum(), 1) for x in pooled[a]])
for a in ARMS:  # the re-derived anchors (hex, OKLab L, chroma, hue) and the worst contrast of a printed share
    print('anchors', a, [(c, *[round(x, 3) for x in ok_lch(c)]) for c in RAMP_ANCHORS[a]])
print(f'worst contrast of a printed share {worst_contrast(WHITE_FROM):.3f} (floor 4.2)')
