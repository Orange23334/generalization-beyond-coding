#!/usr/bin/env python3
"""Score SearchOS's GISA answers with the benchmark's official scorer.

    score.py --benchmark gisa --run <dir> [--run <dir> ...] --out <scores.jsonl> [--ids ids.json] [--tasks DIR]

No model, judge or API call: the official scorer (RUC-NLPIR/GISA eval_script/run_evaluation.py::SimpleEvaluator,
kept in the benchmark folder as `_official_gisa_eval.py`) is pure pandas. This is the scorer that also grades the
coding agent, and it is applied the same way as the benchmark's `evaluator.py::_score_one`: the gold table is
written to a temporary .csv file and the delivered text goes in unchanged.

Ids:      instance indices (the benchmark's own order = line number of SearchOS's datasets/GISA/gisa.jsonl). From
          --ids (a JSON list, or an object with "ids"), else from the `ids.json` that prepare.sh wrote into
          each run directory.
SearchOS: `<run>/out/<gisa id>/eval_result.json` marks a finished question. Delivered text: `reformatted.md`, else
          `raw_answer.md`; a question with neither scores 0. With several --run directories, the first one that
          holds a finished record of the question is used, so give them in the order of precedence.
Gold:     the emitted task's `tests/gold.json` (`gold_csv`, `gisa_id`, `answer_type`), the gold the coding agent
          is scored against (default location: $COMPARE_WORK/tasks/gisa/gisa-<index, 5 digits>/tests/gold.json).
Score:    the published metric of the question's answer type: table -> table_item_f1, set -> set_f1,
          list -> list_content_f1, item -> item_em. A graded value in [0, 1]; `correct` is null.

With --with-repo-scorer (and AGENT_DIR or --agent-dir), each line also carries the value of SearchOS's own
repository scorer (eval/scorers/gisa_official.py, LLM judge off, against the clone's gold copy) as a second
reading. The run itself leaves `metrics` in eval_result.json empty or stale: inside the sandbox the gold files are
empty stubs.
"""
import sys; sys.dont_write_bytecode = True
import argparse, importlib.util, json, os, tempfile
from pathlib import Path
os.environ.pop('GISA_LLM_JUDGE', None)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compare import paths  # noqa: E402

SLUG = 'gisa'
PRIMARY = {'table': 'table_item_f1', 'set': 'set_f1', 'list': 'list_content_f1', 'item': 'item_em'}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def score_official(off, pred, gold_csv, at, qid):
    """The same steps as the benchmark's evaluator.py::_score_one (gold written to a temp .csv, raw text in)."""
    ev = off.SimpleEvaluator()
    with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, encoding='utf-8') as fh:
        fh.write(gold_csv); p = fh.name
    try:
        return ev.evaluate_one(pred, p, at, qid=qid)
    finally:
        Path(p).unlink(missing_ok=True)


def score_sos_repo(sosg, agent_dir, pred, gid, at):
    ev = sosg.SimpleEvaluator(use_llm_judge=False); assert not ev.use_llm_judge
    return ev.evaluate_one(pred, f'{agent_dir}/datasets/GISA/answer/{gid}.csv', at, qid=gid)


def empty_metrics(at):
    return {PRIMARY[at]: 0.0, 'table_row_f1': 0.0, 'global_em': 0}


def run_dirs(given):
    """The run directories, in order of precedence. A directory without out/ stands for its sub-directories."""
    runs = []
    for r in given:
        r = r.rstrip('/')
        if os.path.isdir(f'{r}/out'):
            runs.append(r)
        else:
            subs = sorted(d for d in (os.path.join(r, x) for x in os.listdir(r)) if os.path.isdir(f'{d}/out'))
            if not subs:
                sys.exit(f'refusing: no out/ folder under {r}')
            runs.extend(subs)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchmark', required=True)
    ap.add_argument('--run', required=True, action='append')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ids', default=None)
    ap.add_argument('--tasks', default=None, help='folder of emitted GISA tasks (default: $COMPARE_WORK/tasks/gisa)')
    ap.add_argument('--evaluator-dir', default=None, help='folder holding _official_gisa_eval.py (default: benchmarks/gisa)')
    ap.add_argument('--with-repo-scorer', action='store_true')
    ap.add_argument('--agent-dir', default=os.environ.get('AGENT_DIR'))
    a = ap.parse_args()
    if a.benchmark != SLUG:
        sys.exit(f'refusing: this recipe scores {SLUG} only, got {a.benchmark!r}')
    TASKS = a.tasks or str(paths.TASKS / SLUG)
    OFF_PATH = os.path.join(a.evaluator_dir or str(paths.benchmark_dir(SLUG)), '_official_gisa_eval.py')
    off = load('offgisa', OFF_PATH)
    sosg = None
    if a.with_repo_scorer:
        if not a.agent_dir:
            sys.exit('refusing: --with-repo-scorer needs AGENT_DIR or --agent-dir')
        sosg = load('sosgisa', f'{a.agent_dir}/eval/scorers/gisa_official.py')
    runs = run_dirs(a.run)
    if a.ids:
        d = json.load(open(a.ids))
        ids = [int(x) for x in (d['ids'] if isinstance(d, dict) else d)]
    else:
        ids = []
        for r in runs:
            for h in json.load(open(f'{r}/ids.json'))['harbor_indices']:
                if h not in ids:
                    ids.append(int(h))
    ambiguous, missing = [], []
    with open(a.out, 'w', encoding='utf-8') as fh:
        for h in ids:
            g = json.load(open(f'{TASKS}/gisa-{h:05d}/tests/gold.json'))
            gid = int(g['gisa_id']); at = g['answer_type']; k = PRIMARY[at]
            have = [r for r in runs if os.path.exists(f'{r}/out/{gid}/eval_result.json')]
            if not have:
                missing.append(h)
                fh.write(json.dumps({'id': h, 'gisa_id': gid, 'answer_type': at, 'metric': k, 'score': None,
                                     'correct': None, 'answer': None, 'status': 'no_record'}) + '\n')
                continue
            if len(have) > 1 and len(a.run) == 1:
                ambiguous.append((h, [os.path.basename(r) for r in have]))
            run = have[0]
            p = f'{run}/out/{gid}'
            txt, ch = None, None
            for fn in ('reformatted.md', 'raw_answer.md'):
                if os.path.exists(f'{p}/{fn}') and open(f'{p}/{fn}', errors='replace').read().strip():
                    txt = open(f'{p}/{fn}', errors='replace').read(); ch = fn; break
            s_off = score_official(off, txt, g['gold_csv'], at, gid) if txt else empty_metrics(at)
            row = dict(id=h, gisa_id=gid, answer_type=at, metric=k,
                       score=float(s_off.get(k) or 0), correct=None, answer=txt, status='scored',
                       table_row_f1=(float(s_off.get('table_row_f1') or 0) if at == 'table' else None),
                       global_em=int(s_off.get('global_em') or 0),
                       source=os.path.basename(run), channel=ch)
            if sosg is not None:
                s_rep = score_sos_repo(sosg, a.agent_dir, txt, gid, at) if txt else empty_metrics(at)
                row['repo_scorer'] = float(s_rep.get(k) or 0)
                row['repo_scorer_table_row_f1'] = (float(s_rep.get('table_row_f1') or 0) if at == 'table' else None)
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')
    if ambiguous:
        sys.exit(f'refusing: questions with a record in more than one run under one --run folder: {ambiguous}; '
                 'pass --run once per run directory, in the order of precedence')
    if missing:
        print(f'WARNING: no finished record for instance(s) {missing}; their lines carry status no_record',
              file=sys.stderr)
    scored = [json.loads(l) for l in open(a.out, encoding='utf-8')]
    scored = [r for r in scored if r['status'] == 'scored']
    by = {}
    for r in scored:
        by.setdefault(r['metric'], []).append(r['score'])
    print(json.dumps({'n': len(scored), 'mean_per_format_x100': round(100 * sum(r['score'] for r in scored) / len(scored), 2) if scored else None,
                      'by_metric_x100': {k: [len(v), round(100 * sum(v) / len(v), 2)] for k, v in sorted(by.items())}}))
    return 1 if missing else 0


if __name__ == '__main__':
    sys.exit(main())
