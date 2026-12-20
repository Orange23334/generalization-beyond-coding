#!/usr/bin/env python3
"""Turn the trace-label tables into the paper's numbers.

    python -m explain.aggregate --labels <folder with the four label tables> [--out <folder>]

No model is called and no trace is read: the input is the four codes-only tables described in explain/README.md
(failure_labels.csv, purpose_built_only_wins.csv, codex_only_wins.csv, instances.csv).

Output folder (default `$COMPARE_WORK/explain/stats`):
  pattern_stats_ib20.json, pattern_stats_ib20_srcgold.json   failure patterns and groups (Table "failure-pooled", Figure 4)
  rates_ib20.json                                            failures per 100 paired instances
  wins_purpose_built_ib20.json, wins_purpose_built_capabilities_ib20.csv   reasons of the purpose-built agents' wins
  wins_codex_ib20.json                                       reasons of the coding agent's wins
  failure_map.csv                                            the per-benchmark failure map with the figure's rounding
  paper_numbers.json                                         the counts and shares the paper prints, in one file
The `ib19` files are the same statistics without InsightBench.

The statistics are computed by the modules in `explain/aggregation/`, which hold the code that produced the paper's
numbers. This file only runs them and collects the printed numbers.
"""
import argparse
import collections
import csv
import importlib
import json
import os
import sys

if __package__ in (None, ''):          # run as a script: make the repository root importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = 'explain'

GROUP_NAMES = ['Retrieval failure', 'Processing loss', 'Reasoning error', 'Early termination', 'Format error']
PATTERN_NAMES = {'ACCESS_GAP': 'Not accessible', 'RETRIEVAL_MISS': 'Accessible but not found', 'EVIDENCE_LOSS': 'Lost in processing',
                 'SELECTION_ERROR': 'Correct candidate dropped', 'TASK_MISREAD': 'Task misread', 'KNOWLEDGE_REASONING': 'Wrong conclusion',
                 'COMPUTATION': 'Computation', 'BUDGET_STOP': 'Own step limit', 'TOOL_RUNTIME': 'Own tool error',
                 'ABSTAIN': 'Declined to answer', 'OUTPUT_FORMAT': 'Answer format'}
PIPELINE_REASONS = ('lost_between_stages', 'candidate_dropped', 'unsubmitted_branch', 'step_limit_or_tool_error')


def default_dirs():
    from compare import paths
    return str(paths.RESULTS / 'labels'), str(paths.WORK / 'explain' / 'stats')


def failure_map(common, rounding, ps):
    """The per-benchmark failure map: for every benchmark and agent the number of own failures, the count in each of the
    five groups and the whole-percent shares as Figure 4 prints them (largest-remainder rounding, each row sums to 100)."""
    rows = []
    order = [(None, 'All benchmarks')] + [(r, r) for _, _, rs in common.GROUPS for r in rs]
    for row, name in order:
        for arm in ('codex', 'purpose_built'):
            if row is None:
                counts = [ps['families'][arm][g][0] for g in GROUP_NAMES]
            else:
                counts = [ps['per_row'][row][arm]['families'][g] for g in GROUP_NAMES]
            rows.append(dict(benchmark=name, agent=arm, own_failures=sum(counts),
                             **{g + ' (n)': c for g, c in zip(GROUP_NAMES, counts)},
                             **{g + ' (%)': s for g, s in zip(GROUP_NAMES, rounding.lr_shares(counts))}))
    return rows


def paper_numbers(common, rounding, ps, rt, w4, w5):
    """Collect the numbers the paper prints from the statistics and from the `reason` columns of the two win tables."""
    hu = common.hu
    fail = common.read_v2('failure', True)
    pb = common.read_v2('rq4', True)
    cx = common.read_v2('rq5', True)
    out = collections.OrderedDict()
    out['instances'] = rt['_n_questions']
    out['failure_labels'] = dict(total=len(fail), codex=ps['gold']['codex']['scored_failures'],
                                 purpose_built=ps['gold']['purpose_built']['scored_failures'])
    out['set_aside'] = {a: dict(disputable_gold_or_scorer=ps['gold'][a]['gold'], deployment=ps['gold'][a]['infra'])
                        for a in ('codex', 'purpose_built')}
    out['own_failures'] = {a: ps['gold'][a]['genuine'] for a in ('codex', 'purpose_built')}
    out['group_counts'] = {a: {g: ps['families'][a][g][0] for g in GROUP_NAMES} for a in ('codex', 'purpose_built')}
    out['group_shares_figure4_first_row'] = {a: dict(zip(GROUP_NAMES, rounding.lr_shares([ps['families'][a][g][0] for g in GROUP_NAMES])))
                                             for a in ('codex', 'purpose_built')}
    out['group_difference_codex_minus_purpose_built'] = {g: [hu(x, 1) for x in ps['unrounded']['diff_family'][g]] for g in GROUP_NAMES[:3]}
    out['pattern_shares'] = {PATTERN_NAMES[c]: dict(codex=ps['per_arm']['codex'][c], purpose_built=ps['per_arm']['purpose_built'][c],
                                                    difference=ps['diff'][c]) for c in PATTERN_NAMES}
    out['rates_per_100_instances'] = {k: dict(codex=hu(rt['_unrounded'][k + '_C'], 1), purpose_built=hu(rt['_unrounded'][k + '_P'], 1),
                                              difference_purpose_built_minus_codex=[hu(x, 1) for x in rt['_unrounded_ci'][k]])
                                      for k in ('access', 'handling', 'reasoning', 'other')}
    out['shared_failures'] = {k: v for k, v in ps['shared'].items() if k != 'crosstab'}
    out['codex_failures_information_not_accessible'] = ps['codex_access_gap']

    r4 = collections.Counter(i['reason'] for i in pb)
    out['purpose_built_only_wins'] = dict(
        total=len(pb), data_or_tools=r4['data'] + r4['tool'], data=r4['data'], tool=r4['tool'], explicit_step=r4['explicit_step'],
        same_information=r4['same_information'],
        remaining=r4['format_or_scoring'] + r4['disputable_reference'] + r4['empty_answer'] + r4['deployment'],
        format_or_scoring=r4['format_or_scoring'], disputable_reference=r4['disputable_reference'], empty_answer=r4['empty_answer'],
        deployment=r4['deployment'])
    moved = sum(1 for i in pb if i['reason'] == 'explicit_step' and i['mech_c2'] != 'W-STEP')
    out['purpose_built_only_wins']['explicit_step_as_labelled'] = w4['capabilities_total'].get('W-STEP', 0)
    out['purpose_built_only_wins']['explicit_step_regrouped_from_format'] = moved
    had = w4['W_codex_had_means'][0]
    out['purpose_built_only_wins']['explicit_step_codex_had_data_and_tools'] = None if had is None else had + moved
    out['purpose_built_only_wins']['explicit_step_shown_in_codex_trace'] = w4['W_attempted'][0]
    out['purpose_built_only_wins']['data_or_tools_share_in_data_and_tools_group'] = \
        [sum(w4['split']['resource5'][m][0] for m in ('R-DATA', 'R-TOOL')), w4['split']['resource5']['R-DATA'][1]] + w4['resource5'].get('R-REACH', [])[2:5]
    out['purpose_built_only_wins']['data_or_tools_share_elsewhere'] = \
        [sum(w4['split']['text'][m][0] for m in ('R-DATA', 'R-TOOL')), w4['split']['text']['R-DATA'][1]]
    out['purpose_built_only_wins']['labels_from_direct_read'] = w4['direct_read']['direct_read'] + w4['direct_read']['two_annotators']

    r5 = collections.Counter(i['reason'] for i in cx)
    out['codex_only_wins'] = dict(total=len(cx), **{k: r5[k] for k in sorted(r5)})
    out['codex_only_wins']['lost_inside_pipeline'] = sum(r5[k] for k in PIPELINE_REASONS)
    out['codex_only_wins']['lost_inside_pipeline_share'] = w5['PIPELINE_all'][:5]
    out['codex_only_wins']['lost_inside_pipeline_share_strict'] = w5['PIPELINE_conservative'][:5]
    out['codex_only_wins']['codex_used_code_data_service_or_web'] = \
        sum(1 for i in cx if i['codex_used'] in ('compute', 'code_retrieval', 'web', 'data_access', 'web+code'))
    out['codex_only_wins']['own_data_access_or_computation_main_reason'] = sum(1 for i in cx if i['mechanism'] in ('C-COMPUTE', 'C-ACCESS'))
    out['codex_only_wins']['labels_from_direct_read'] = w5['direct_read']['direct_read'] + w5['direct_read']['two_annotators']
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--labels', help='folder with the four label tables (default: results/labels of the repository)')
    ap.add_argument('--out', help='output folder (default: $COMPARE_WORK/explain/stats)')
    args = ap.parse_args(argv)
    if not (args.labels and args.out):
        d_labels, d_out = default_dirs()
        args.labels, args.out = args.labels or d_labels, args.out or d_out

    common = importlib.import_module('.aggregation.common', __package__)
    common.configure(args.labels, args.out)            # before the stage modules are imported
    rounding = importlib.import_module('.aggregation.rounding', __package__)
    ps, rt = importlib.import_module('.aggregation.failure_patterns', __package__).main()
    w4, _caps = importlib.import_module('.aggregation.wins_purpose_built', __package__).main()
    w5 = importlib.import_module('.aggregation.wins_codex', __package__).main()

    fmap = failure_map(common, rounding, ps)
    with open(common.STATS + 'failure_map.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(fmap[0].keys())); w.writeheader(); w.writerows(fmap)
    numbers = paper_numbers(common, rounding, ps, rt, w4, w5)
    common.dump(numbers, common.STATS + 'paper_numbers.json')

    print('\n== numbers printed in the paper')
    print(json.dumps(numbers, indent=1))
    print('\nwrote', common.STATS)
    return numbers


if __name__ == '__main__':
    main()
