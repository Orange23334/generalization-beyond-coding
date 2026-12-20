#!/usr/bin/env python3
"""The audit driver: runs the staged procedure in its fixed order.

The audit is a sequence of separately cached, separately version-stamped stage scripts. The driver
holds their ORDER and starts each one as its own process, so that a stage cannot be skipped by
accident and a change to one stage re-runs only that stage.

The 42 entries of STAGES belong to six public stages (README.md has the table):

  identity   which paper defines the benchmark, its names, scope, testability, official metrics
  collect    the citing papers, their full texts, and which of them name the benchmark
  extract    method, score, metric and deviations per paper, each with a quotation; mechanical gates
  verify     a separate model pass per row: attribution, method type
  code       the repository of each agent row, judged from its contents
  rank       metric mapping, the official leaderboard, the page payload and the page

The order inside STAGES is a dependency order, and breaking it destroys data without an error:

  * variant detection precedes the source check and extraction, because extraction has to ask
    about the variant and not about its parent;
  * extraction rebuilds every row from the paper, so a board-to-row link written before it is
    gone afterwards while the board it pointed at survives; `link` runs after everything that
    rebuilds rows;
  * naming rewrites `method`: run before extraction, the extractor puts the macro back; run after
    the repository stage, the repository verdict belongs to a string that no longer exists. Naming
    follows attribution, which is the stage that judges whether a name is a name;
  * metric grouping follows every stage that can still change a row's metric string.

Configuration comes from config.py (AUDIT_ROOT, OPENAI_BASE_URL, OPENAI_API_KEY, ...).

Usage:
  python run_audit.py --list                       # the six public stages and their entries
  python run_audit.py --tier T1                    # one tier, the full sequence
  python run_audit.py --tier T2,T3
  python run_audit.py --tier T1 --only extract,attribution
  python run_audit.py --tier T1 --stage identity,collect   # entries by public stage, same order
  python run_audit.py --benchmark OSWorld          # one benchmark through every stage
  python run_audit.py --tier T1 --estimate         # what it would cost, without running it
"""
import atexit, subprocess, sys, os, time, json, glob, re, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config   # noqa: E402

D = config.D                 # the data root: records, caches, logs, page payload
HERE = str(config.HERE)      # the folder of the stage scripts
PY = sys.executable
RECOVERY = False   # set from --recovery in main(); read by run()
ENV = {**os.environ, "HF_HOME": f"{D}/.hf_home", "TMPDIR": f"{D}/_ctmp",
       # so `python -c "import _only_benchmark"` resolves when the stage is run by absolute path
       "PYTHONPATH": os.pathsep.join(x for x in (HERE, os.environ.get("PYTHONPATH")) if x)}

# (name, script, args, note). Order is the dependency order and must not be reshuffled.
STAGES = [
    ("resolve",      "_audit_t1_v3.py", ["--stage", "resolve"],
     "scope and aggregator gate, then the defining paper of each benchmark (model-judged)"),
    ("variants",     "detect_variants.py", [],
     "is the entry a subset or track of a parent benchmark - MUST precede the source check AND "
     "extraction"),
    ("source_check", "check_source_record.py", [],
     "does the catalog entry describe the resolved paper? (a variant relationship is NOT an error)"),
    ("testability",  "patch_testability.py", [],
     "blockers read from the defining paper (human judging at scale / long-horizon simulation / "
     "proprietary access)"),
    ("extract",      "_audit_t1_v3.py", ["--stage", "extract"],
     "citation sweep, name pre-filter, variant-aware per-paper extraction, strong re-read, and the "
     "defining paper's whole results table"),
    ("boards",       "merge_leaderboards.py", ["--current", "--apply"],
     "find, judge and store the official leaderboard - systems with no paper appear only there"),
    ("attribution",  "verify_attribution.py", [],
     "second pass on EVERY row: does the number belong to this method, benchmark and metric"),
    ("names",        "resolve_self_named_methods.py", ["--apply"],
     "name the rows whose method field is a macro, 'Ours' or a description - after attribution, "
     "MUST precede repro_repo"),
    ("repro_repo",   "verify_repro_by_repo.py", ["--current"],
     "locate the method's repository and judge from the repository itself whether it implements "
     "the method"),
    # A repository is matched to a method by name, and names collide. A repository that stopped
    # years before the paper appeared cannot be that paper's code.
    ("predates",     "check_repo_predates_paper.py", ["--apply"],
     "withdraw a repository whose last commit predates the paper by years and whose own "
     "description is about something else - a name collision, not this method's code"),
    ("method_repro", "verify_method_repro.py", [],
     "method type and reproducibility level, each with a quotation that must occur in the paper"),
    # Every script that writes to the records is registered here. A script run by hand runs once,
    # and every record extracted afterwards lacks what it produces without any message.
    ("table_cells",  "backfill_table_cells.py", ["--apply"],
     "recover each table-sourced score's coordinates from the stored quotation (no model)"),
    ("column_fix",   "fix_wrong_column.py", ["--apply"],
     "correct scores read from the wrong column of the right table - AFTER table_cells"),
    ("score_cols",   "parse_score_columns.py", ["--apply"],
     "recover every column of a table row from the stored quotation and name the one that should "
     "lead; the extractor keeps one number per row and a row often carries several (no model)"),
    ("align",        "align_score_column.py", ["--apply"],
     "flag rows whose number disagrees with the benchmark's own column - AFTER table_cells"),
    ("mention_only", "refute_mention_only.py", ["--apply"],
     "refute rows whose paper names the benchmark only in related work or in commented-out "
     "source; the same test the pre-filter applies, applied to stored rows (no model)"),
    ("bind_table",   "bind_by_table.py", ["--apply"],
     "bind a score to its benchmark by its column, row group or caption: papers say what they "
     "evaluated on in prose and put the numbers in a table (no model)"),
    ("bind_judge",   "bind_by_judge.py", ["--apply"],
     "judge the bindings that neither co-location nor the table settles, and refuse any verdict "
     "whose stated reason does not name the benchmark"),
    ("baselines",    "classify_baseline_rows.py", ["--apply"],
     "split the defining paper's rows into what it compared against and what it built"),
    ("claims",       "extract_paper_claim.py", ["--apply"],
     "for a row on the paper's own ruler, what the paper says it wins at"),
    ("primary_metric", "primary_metric.py", ["--apply"],
     "the benchmark's OWN headline metrics and their direction, read from its defining paper; "
     "without it the metric would be a vote among citing papers"),
    ("set_size",     "extract_set_size.py", ["--apply"],
     "how many tasks the benchmark has, from its defining paper"),
    ("identity_web", "confirm_identity_by_web.py", ["--apply"],
     "web search for the defining paper of benchmarks the citation graph could not resolve"),
    ("model_dates",  "model_release_dates.py", ["--apply"],
     "release month of rows that are a plain model"),
    # `link` reads `_leaderboard_pages.json`, and this stage is the only producer of that file.
    ("boards_fetch", "fetch_leaderboards.py", ["--readmes"],
     "fetch each benchmark's official leaderboard page, including its repository README, which "
     "is a leaderboard when it carries one"),
    ("link",         "link_official_boards.py", ["--all", "--apply"],
     "tie board entries to paper rows both ways - MUST be after everything rebuilding rows"),
    ("freeze",       "freeze_benchmark_identity.py", [],
     "write the verified identity into the registry"),

    # Row-level validators, all mechanical, all before anything reads the rows.
    ("dir1",         "fix_metric_direction.py", ["--apply"],
     "metric direction per ROW, not per metric group (no model)"),
    ("bindmac",      "check_binding_macro.py", ["--apply"],
     "bindings that rest on a LaTeX macro are expanded before they are believed (no model)"),
    ("unnameable",   "refute_unnameable_rows.py", ["--apply"],
     "refuse rows that name no method - blank, or labelled only 'Ours' (no model)"),
    ("undefmacro",   "refute_undefined_macro_names.py", ["--apply"],
     "refuse rows whose method name is a macro the paper never defines (no model)"),
    ("relative",     "refute_relative_scores.py", ["--apply"],
     "refute rows whose score is how much a system IMPROVED rather than what it scored (no model)"),
    ("regate",       "regate_reviewed_scores.py", ["--apply"],
     "re-gate rows whose score was corrected by a per-row paper review"),
    ("notsolver",    "refute_not_a_solver.py", ["--apply"],
     "refuse rows whose own type judgment calls them a benchmark, dataset or harness rather than "
     "a solver (no model)"),
    ("unjudged",     "classify_unjudged_names.py", ["--apply"],
     "rows from official board tables have a name and a number and no sentence about them; type "
     "them by name where the name settles it (a frontier model, a classical algorithm), leave "
     "them empty where it does not (no model)"),
    # A row without `model_subtype` is an abstention, and a consumer that tests `!= "frontier"`
    # would read it as "not a plain model"; the stage therefore runs on every record.
    ("subtype",      "classify_model_subtype.py", ["--apply"],
     "what the `model` bucket holds - frontier / fine_tuned / steering / retrieval / "
     "task_specific / prompting; `model` only means 'no agent architecture'"),
    # Metric grouping runs AFTER every stage that can still change a row's metric string and
    # BEFORE anything renders: the tabs a reader sees are these groups. It is judged once per
    # benchmark, because whether two strings name the same measure cannot be answered with only
    # one of them in view.
    ("metric_group", "group_metrics.py", ["--apply"],
     "group each benchmark's metric strings by which name the SAME measure, against its own "
     "paper's metric table (one call per benchmark)"),
    ("sotaholder",   "mark_sota_holder.py",
     [D + "/_not_sota_checked.json", D + "/_sota_verdicts.json", "--apply"],
     "record whether each benchmark's top is held by an agent or a plain model (run_value reads "
     "it). Its two input files come from a separate review step that has no script in this "
     "folder, so the entry is left out of a run unless it is named in --only, and it then needs "
     "both files"),

    # `tier_by_run_value.py` reads the DERIVED audit_data.json, so the payload is built once
    # before it and once after; otherwise the tier would read the previous run's file.
    ("ui_pre",       "make_ui_data.py", ["--out=" + D + "/audit_data.json"],
     "build the page payload ONCE so the run-value tier has this run's rows to read"),
    ("run_value",    "tier_by_run_value.py", ["--apply", "--shortlist=RUN_VALUE_SHORTLIST.md"],
     "tier every benchmark by whether running the coding agent on it is worth it, and write the "
     "ranked shortlist"),

    ("ui",           "make_ui_data.py", ["--out=" + D + "/audit_data.json"],
     "build the review page's data -> audit_data.json"),
    ("page",         "build_page.py", [],
     "import that payload and build the static page -> site/index.html"),
]

# The six public stages. Every entry of STAGES belongs to one of them (`extract` to two: the
# citation sweep and the per-paper extraction are one program run). `--stage` selects by tag and
# keeps the order of STAGES.
PUBLIC_STAGES = [
    ("identity", "which paper defines the benchmark, its names, scope, testability, official "
                 "metrics"),
    ("collect",  "the citing papers, their full texts, and which of them name the benchmark"),
    ("extract",  "method, score, metric and deviations per paper, each with a quotation, then "
                 "the mechanical gates"),
    ("verify",   "a separate model pass per row: attribution to method, benchmark and metric; "
                 "method type"),
    ("code",     "the repository of each agent row, located and judged from its contents"),
    ("rank",     "metric mapping, the official leaderboard (kept apart), the page payload and "
                 "the page"),
]

# name -> (public stage tags, flags).
#   validator    corrects or refutes rows an earlier entry stored; a single-pass implementation
#                would apply the same test inside extraction, before a row is stored
#   decoration   adds a column to the review page; decides nothing about which rows are candidates
#   duplicate    a second run of another entry's program
#   off          not run unless named in --only
STAGE_TAGS = {
    "resolve":        (("identity",), ()),
    "variants":       (("identity",), ()),
    "source_check":   (("identity",), ()),
    "testability":    (("identity",), ()),
    "extract":        (("collect", "extract"), ()),
    "boards":         (("rank",), ()),
    "attribution":    (("verify",), ()),
    "names":          (("extract",), ()),
    "repro_repo":     (("code",), ()),
    "predates":       (("code",), ("validator",)),
    "method_repro":   (("verify",), ()),
    "table_cells":    (("extract",), ("validator",)),
    "column_fix":     (("extract",), ("validator",)),
    "score_cols":     (("extract",), ("validator",)),
    "align":          (("extract",), ("validator",)),
    "mention_only":   (("collect",), ("validator",)),
    "bind_table":     (("extract",), ("validator",)),
    "bind_judge":     (("extract",), ("validator",)),
    "baselines":      (("extract",), ("decoration",)),
    "claims":         (("rank",), ("decoration",)),
    "primary_metric": (("identity",), ()),
    "set_size":       (("identity",), ("decoration",)),
    "identity_web":   (("identity",), ()),
    "model_dates":    (("verify",), ("decoration",)),
    "boards_fetch":   (("rank",), ()),
    "link":           (("rank",), ()),
    "freeze":         (("identity",), ()),
    "dir1":           (("extract",), ("validator",)),
    "bindmac":        (("collect",), ("validator",)),
    "unnameable":     (("extract",), ("validator",)),
    "undefmacro":     (("extract",), ("validator",)),
    "relative":       (("extract",), ("validator",)),
    "regate":         (("extract",), ("validator",)),
    "notsolver":      (("extract",), ("validator",)),
    "unjudged":       (("extract",), ("validator",)),
    "subtype":        (("verify",), ("decoration",)),
    "metric_group":   (("rank",), ()),
    "sotaholder":     (("rank",), ("decoration", "off")),
    "ui_pre":         (("rank",), ("duplicate",)),
    "run_value":      (("rank",), ("decoration",)),
    "ui":             (("rank",), ()),
    "page":           (("rank",), ()),
}
assert [s[0] for s in STAGES] == list(STAGE_TAGS), "every stage entry needs its public-stage tag"

# Stages that take --tier. The rest sweep whatever the records already hold.
TIERED = {"resolve", "extract"}

# Measured on a finished sweep (139 records, 14,235 citing papers), and printed with every estimate so
# that a wrong constant can be spotted. The extraction call is made once per citing paper whose full
# text names the benchmark, not once per extracted row; the two rates are kept apart.
EXTRACT_CALLS_PER_CITER = 7352 / 14235      # a call per name-matched paper
EXTRACT_ROWS_PER_CITER = 3527 / 14235       # what those calls produce
# The context sent is ctx[:20000] characters plus the prompt, not 2,500 tokens.
CALL_IN, CALL_OUT = 5900, 1200
# Rows carrying a score, or extracted with low confidence, are re-read by the strong model: not from
# the defining paper, not already corrected by a table retry, and either confidence < 0.7 or a
# score. This term is larger than all judged stages after it combined.
STRONG_SHARE = 1500 / 3527
STRONG_IN, STRONG_OUT = 5900, 1500
PRICE_IN, PRICE_OUT = 0.75, 4.5          # gpt-5.4-mini, $/Mtok
PRICE_IN_S, PRICE_OUT_S = 2.5, 15.0      # gpt-5.4


def money(ti, to, strong=False):
    return ti / 1e6 * (PRICE_IN_S if strong else PRICE_IN) + \
           to / 1e6 * (PRICE_OUT_S if strong else PRICE_OUT)


def selected_records(tier=None, benchmark=None):
    wd = {}
    try:
        wd = {x["benchmark"]: x for x in json.load(open(f"{D}/_website_data.json"))}
    except Exception:
        pass
    out = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if d.get("flag") or d.get("out_of_scope"):
            continue
        if benchmark and benchmark.lower() not in d.get("benchmark", "").lower():
            continue
        if tier:
            t = str((wd.get(d.get("benchmark")) or {}).get("tier") or "")
            if not any(t.startswith(x) for x in tier.split(",")):
                continue
        out.append(d)
    return out


def estimate(recs, stages):
    """What this run will cost, from volumes the records already carry.

    Printed before anything is spent, so that the width of a run is seen before it starts.
    """
    names = {s[0] for s in stages}
    citers = sum((d.get("n_citers") or 0) for d in recs)
    rows = sum(len(d.get("leaderboard") or []) for d in recs)
    n = len(recs)
    parts = {}
    if "extract" in names:
        c = citers * EXTRACT_CALLS_PER_CITER
        parts["extract"] = money(c * CALL_IN, c * CALL_OUT)
        r = citers * EXTRACT_ROWS_PER_CITER
        parts["extract_strong"] = r * STRONG_SHARE * money(STRONG_IN, STRONG_OUT, strong=True)
    if "boards" in names:
        parts["boards"] = n * money(900, 200, strong=True) + n * 1.4 * money(1500, 250)
    if "attribution" in names:
        parts["attribution"] = rows * money(1200, 150)
    if "names" in names:
        parts["names"] = n * 1.7 * money(3000, 150)
    if "repro_repo" in names:
        parts["repro_repo"] = rows * 0.05 * money(4000, 300)
    if "method_repro" in names:
        parts["method_repro"] = rows * 0.3 * money(2500, 400)
    if "link" in names:
        parts["link"] = n * 6 * money(700, 120)
    # The later stages that call a model are priced as well, so the estimate covers the whole list.
    if "table_cells" in names:
        parts["table_cells"] = rows * 0.35 * money(2000, 400)
    if "column_fix" in names:
        parts["column_fix"] = 0.0          # mechanical: alias match against stored cells, no calls
    if "align" in names:
        parts["align"] = rows * 0.2 * money(900, 140)
    if "baselines" in names:
        parts["baselines"] = rows * 0.1 * money(1500, 200)
    if "claims" in names:
        parts["claims"] = rows * 0.09 * money(2600, 300)
    if "set_size" in names:
        parts["set_size"] = n * money(2500, 300)
    if "identity_web" in names:
        parts["identity_web"] = n * 0.25 * money(4000, 400, strong=True)
    if "model_dates" in names:
        parts["model_dates"] = rows * 0.30 / 20 * money(900, 700)   # batched 20 names per call
    parts["total"] = sum(parts.values())
    parts["_records"], parts["_citers"], parts["_rows"] = n, citers, rows
    parts["_extract_calls"] = round(citers * EXTRACT_CALLS_PER_CITER) if "extract" in names else 0
    return parts


# Every stage prints its own spend in one of these shapes; reading it back gives a running total.
# Anchored to the start of a line, and only on a line short enough to be a summary, so that JSON
# a stage writes to stdout is never mistaken for a cost line.
_COST_PATTERNS = (re.compile(r'^.{0,120}?cost=\$([\d.]+)', re.M),
                  re.compile(r'^.{0,120}?\| \$([\d.]+) \|', re.M),
                  re.compile(r'^===.{0,110}?\$([\d.]+)', re.M))


def run(name, script, args, tier=None, benchmark=None, capture=False):
    cmd = [PY, f"{HERE}/{script}"] + list(args)
    if tier and name in TIERED:
        cmd += ["--tier", tier]
    if benchmark and name in TIERED:
        cmd += [benchmark]
    elif benchmark or RECOVERY:
        # Only `resolve` and `extract` take a benchmark name. The other stages read
        # `_v3_audit/*.json` and have no such argument, so `_only_benchmark` filters that glob
        # inside the stage's interpreter: the other records are not read at all, instead of
        # being re-judged and written back.
        cmd = [PY, "-c",
               "import sys, runpy, _only_benchmark, _recovery_dir; "
               "sys.argv = [sys.argv[1]] + sys.argv[2:]; "
               "runpy.run_path(sys.argv[0], run_name='__main__')",
               f"{HERE}/{script}"] + list(args)
    env = dict(ENV)
    if benchmark: env["AUDIT_ONLY"] = benchmark
    if RECOVERY:  env["AUDIT_RECOVERY"] = "1"
    t0 = time.time()
    print(f"\n{'='*70}\n[stage] {name}  ->  {script} {' '.join(args)}"
          f"{('  [only ' + benchmark + ']') if benchmark else ''}\n{'='*70}", flush=True)
    if capture:
        # Streamed, not buffered: `subprocess.run(capture_output=True)` holds every line until the
        # stage exits, so a stage that runs for hours would show nothing for hours. Lines go to
        # the stage log as they arrive, and every 25th progress line to the console, so a tail of
        # the run log answers "is it moving" without waiting for the stage to end.
        os.makedirs(f"{D}/_run_logs", exist_ok=True)
        _lf = f"{D}/_run_logs/{time.strftime('%Y%m%d-%H%M')}-{name}.log"
        _buf, _n = [], 0
        with open(_lf, "w", buffering=1) as fh:
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                fh.write(line)
                _buf.append(line)
                if re.match(r"^\[\d+/\d+\]", line):
                    _n += 1
                    if _n % 25 == 0:
                        sys.stdout.write(line); sys.stdout.flush()
                else:
                    sys.stdout.write(line); sys.stdout.flush()
            proc.wait()
        out = "".join(_buf)
        print(f"[log] {len(out):,} chars in {_lf}", flush=True)

        class _P:
            pass
        p = _P(); p.returncode = proc.returncode; p.stdout = out; p.stderr = ""
    else:
        p = subprocess.run(cmd, env=env)
        out = ""
    cost = 0.0
    for pat in _COST_PATTERNS:
        m = pat.findall(out or "")
        if m:
            cost = max(float(x) for x in m)
            break
    print(f"[stage] {name} finished rc={p.returncode} in {time.time()-t0:.0f}s"
          + (f" | ${cost:.2f}" if cost else ""), flush=True)
    return p.returncode, cost, time.time() - t0


LOCK = f"{D}/_run_audit.lock"


def acquire(stages):
    """One pipeline at a time, or refuse to start.

    Two runs that write the same `_v3_audit/*.json` files corrupt them, and neither can notice
    the other, because nothing either writes conflicts until it does. The lock is therefore
    checked, not advisory.
    """
    if os.path.exists(LOCK):
        try:
            prev = json.load(open(LOCK))
        except Exception:
            prev = {}
        pid = prev.get("pid")
        # `os.kill(pid, 0)` raises ProcessLookupError when the pid is gone and PermissionError
        # when it exists but belongs to another uid. The permission error is the one case where
        # the process is KNOWN to be alive, so it must not be read as a stale lock.
        alive = False
        if pid:
            try:
                os.kill(int(pid), 0); alive = True
            except PermissionError:
                alive = True
                print(f"  pid {pid} exists but is owned by another user — treating as ALIVE")
            except ProcessLookupError:
                alive = False
            except Exception as e:
                alive = True
                print(f"  could not determine whether pid {pid} is alive ({type(e).__name__}); "
                      f"assuming it is, because clearing a live lock corrupts records")
        if alive:
            print(f"refusing to start: run_audit.py is already running as pid {pid}, "
                  f"started {prev.get('started')} on tier {prev.get('tier')}, "
                  f"stages {','.join(prev.get('stages') or [])}.\n"
                  f"Two pipelines writing the same records corrupt them. Wait for it, or kill it "
                  f"and delete {LOCK}.", file=sys.stderr)
            sys.exit(2)
        print(f"clearing a stale lock from pid {pid} (no such process)", flush=True)
    json.dump({"pid": os.getpid(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
               "tier": None, "stages": [s[0] for s in stages]}, open(LOCK, "w"))
    atexit.register(lambda: os.path.exists(LOCK) and os.remove(LOCK))


def main():
    
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="T1", help="which tier(s) to audit, e.g. T1 or T2,T3")
    ap.add_argument("--only", default=None, help="comma list of stage names to run")
    ap.add_argument("--skip", default=None, help="comma list of stage names to skip")
    ap.add_argument("--stage", default=None,
                    help="comma list of public stages (identity, collect, extract, verify, code, "
                         "rank): runs their entries in the original order, like --only")
    ap.add_argument("--benchmark", default=None, help="a single benchmark, for the tiered stages")
    ap.add_argument("--recovery", action="store_true",
                    help="run the stages against _v3_recovery/ instead of _v3_audit/ — judges the "
                         "rows a --only-dropped pass found without touching the live records")
    ap.add_argument("--estimate", action="store_true", help="price it without running it")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    global RECOVERY
    RECOVERY = bool(a.recovery)
    if RECOVERY:
        print(f"[recovery] stages read and write {D}/_v3_recovery — the live records are not "
              f"touched", flush=True)
    if a.list:
        print("the six public stages and their entries (the number is the position in the run order):")
        for tag, what in PUBLIC_STAGES:
            print(f"\n{tag}: {what}")
            for i, (n, s, ar, note) in enumerate(STAGES, 1):
                tags, flags = STAGE_TAGS[n]
                if tag in tags:
                    print(f"  {i:2} {n:14} {s:32} "
                          + (f"[{', '.join(flags)}] " if flags else "") + note)
        print("\nflags: validator = corrects rows an earlier entry stored; decoration = a page "
              "column only; duplicate = second run of another entry's program; off = runs only "
              "when named in --only")
        return
    if a.stage:
        unknown = [t for t in a.stage.split(",") if t not in dict(PUBLIC_STAGES)]
        if unknown:
            sys.exit(f"unknown public stage(s) {unknown}; choose from "
                     f"{[t for t, _ in PUBLIC_STAGES]}")
    todo = [s for s in STAGES if (not a.only or s[0] in a.only.split(","))
            and (not a.skip or s[0] not in a.skip.split(","))
            and (not a.stage or set(STAGE_TAGS[s[0]][0]) & set(a.stage.split(",")))
            and ("off" not in STAGE_TAGS[s[0]][1] or (a.only and s[0] in a.only.split(",")))]

    recs = selected_records(a.tier, a.benchmark)
    est = estimate(recs, todo)
    print(f"tier={a.tier} | {est['_records']} records | {est['_citers']} citing papers | "
          f"{est['_rows']} rows | {len(todo)} stage(s)")
    print(f"estimate ${est['total']:.2f}: " + " + ".join(
        f"{k} ${v:.2f}" for k, v in est.items() if not k.startswith("_") and k != "total"))
    print(f"  (basis: {EXTRACT_CALLS_PER_CITER:.3f} extraction calls and "
          f"{EXTRACT_ROWS_PER_CITER:.3f} extracted rows per citing paper, {CALL_IN}/{CALL_OUT} "
          f"tokens per call, {STRONG_SHARE:.0%} of rows re-read by the strong model -- all "
          f"measured on the finished e12 sweep of 139 records and 14,235 citing papers)")
    if a.estimate:
        print("\nestimate only; nothing was run.")
        return

    # A first run starts from an empty or missing data root; the lock, the logs and the stages'
    # temporary files need the folders to exist.
    os.makedirs(ENV["TMPDIR"], exist_ok=True)
    acquire(todo)
    print(f"running: {[s[0] for s in todo]}")
    spent, t0, log = 0.0, time.time(), []
    for i, (name, script, args, _) in enumerate(todo, 1):
        rc, cost, el = run(name, script, args, a.tier, a.benchmark, capture=True)
        spent += cost
        log.append({"stage": name, "rc": rc, "usd": cost, "seconds": round(el)})
        done = time.time() - t0
        # An estimate of $0.00 is not an estimate: it appears when the records the estimator reads
        # do not exist yet, which is a first run over new benchmarks. Say so instead of printing a
        # zero that reads as "this is free".
        _est = (f"~${est['total']:.2f} estimated" if est["total"] > 0.005 else
                "no estimate: these benchmarks have no record yet, so there is no citer count "
                "to price from")
        print(f"[progress] {i}/{len(todo)} stages | ${spent:.2f} spent of {_est}"
              f" | {done/60:.1f} min elapsed", flush=True)
        if rc != 0:
            print(f"\n[abort] stage {name} failed (rc={rc}); later stages depend on it.")
            json.dump(log, open(f"{D}/_last_run.json", "w"), indent=1)
            sys.exit(rc)
    json.dump({"tier": a.tier, "stages": log, "usd": round(spent, 3),
               "minutes": round((time.time() - t0) / 60, 1),
               "estimated_usd": round(est["total"], 3)},
              open(f"{D}/_last_run.json", "w"), indent=1)
    print(f"\n[done] all stages complete | ${spent:.2f} actual vs ${est['total']:.2f} estimated "
          f"| {(time.time()-t0)/60:.1f} min")
    print("The gap between estimate and actual is the thing to explain, not the total.")


if __name__ == "__main__":
    main()
