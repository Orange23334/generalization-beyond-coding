#!/usr/bin/env python3
"""Draw the two failure figures of the paper from the trace-label tables.

    python -m explain.figures --labels <folder with the label tables> [--stats <folder>] [--out <folder>] [--only map|heatmap]

  s4_failure_map       Figure 4: share of each agent's own failures per group, pooled and per benchmark
  s4_failure_heatmap   appendix heat map: the same by pattern

Run `python -m explain.aggregate` first with the same `--labels`: the failure map checks its pooled row against
`pattern_stats_ib20.json` in the statistics folder (`--stats`, default `$COMPARE_WORK/explain/stats`). Figures are
written to `--out` (default `$COMPARE_WORK/explain/figures`) as PDF and PNG. Matplotlib and NumPy are required.

The paper's files were drawn with Matplotlib 3.11.2 and passed through Ghostscript to subset the fonts
(`gs -q -o out.pdf -sDEVICE=pdfwrite -dSubsetFonts=true -dEmbedAllFonts=true -dCompatibilityLevel=1.5 in.pdf`).
Another Matplotlib version draws the same content with small differences in rendering.
"""
import argparse
import importlib
import os
import sys

if __package__ in (None, ''):          # run as a script: make the repository root importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = 'explain'

PLOTS = {'map': 'failure_map', 'heatmap': 'failure_heatmap'}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--labels', help='folder with the label tables (default: results/labels of the repository)')
    ap.add_argument('--stats', help='folder written by explain.aggregate (default: $COMPARE_WORK/explain/stats)')
    ap.add_argument('--out', help='output folder of the figures (default: $COMPARE_WORK/explain/figures)')
    ap.add_argument('--only', choices=sorted(PLOTS), help='draw one figure only')
    ap.add_argument('--without-insightbench', action='store_true', help='draw the 19 benchmarks without InsightBench')
    ap.add_argument('--srcgold', action='store_true',
                    help='heat map only: count disputable gold answers that rest on a source contradicting its key as reasoning errors')
    args = ap.parse_args(argv)
    if not (args.labels and args.stats and args.out):
        from compare import paths
        args.labels = args.labels or str(paths.RESULTS / 'labels')
        args.stats = args.stats or str(paths.WORK / 'explain' / 'stats')
        args.out = args.out or str(paths.WORK / 'explain' / 'figures')

    common = importlib.import_module('.aggregation.common', __package__)
    common.configure(args.labels, args.stats, include_insightbench=not args.without_insightbench, figures=args.out,
                     sens='srcgold' if args.srcgold else '')
    style = importlib.import_module('.plots.style', __package__)
    for key in ([args.only] if args.only else ['map', 'heatmap']):
        importlib.reload(style)        # the failure map sets its own palette on the style module; start each figure clean
        importlib.import_module('.plots.' + PLOTS[key], __package__)
    print('wrote', common.FIG)


if __name__ == '__main__':
    main()
