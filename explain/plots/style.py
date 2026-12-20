"""Plot style shared by the figures of `explain/plots`: the two agent colours, the neutral inks and the Matplotlib
settings (DejaVu Sans, TrueType fonts in the PDF).

  CODEX  blue, the coding agent      SPEC  orange, the purpose-built agent
Everything else is ink or gray. Text never wears a series colour; identity comes from the mark.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

CODEX = '#1764ab'
SPEC = '#be650b'
CODEX_LT = '#7fa8cf'   # lighter step of the Codex hue (same-hue tint) for secondary segments
SPEC_LT = '#d9a577'    # lighter step of the purpose-built hue
INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'
SURF = '#fcfcfb'
GRAY = '#9a9891'
GRAY_LT = '#d6d4cc'
ND = '#b5b3ab'         # not-distinguishable marker

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 8.5,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.6,
    'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.titlesize': 9.5, 'axes.titleweight': 'bold',
    'legend.fontsize': 7.5, 'legend.frameon': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.dpi': 220, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})

