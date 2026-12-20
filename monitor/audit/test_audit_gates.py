#!/usr/bin/env python3
"""Regression tests for the gates. One test per defect class the gates exist to prevent.

Each test asserts the DEFECT, not the implementation: it is written so that reverting the fix makes
it fail, and refactoring around the fix does not.

Offline and fast by construction -- no network, no model calls, no corpus. A guard that is
expensive to run is a guard that stops being run.

    python test_audit_gates.py [--page <page template or built page>]

Without AUDIT_ROOT the data root is a temporary folder (the audit modules create their cache
folders when they are imported). With AUDIT_ROOT set to a real data root, the last test also checks
that the judged fields present in the records have a consumer; `--page` adds one page file to the
consumers it searches.
"""
import os, re, sys, glob, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if not os.environ.get("AUDIT_ROOT"):
    os.environ["AUDIT_ROOT"] = tempfile.mkdtemp(prefix="audit_gates_")
import config   # noqa: E402

PAGE = None      # set from --page in main(): a page file whose source counts as a consumer

FAILS = []


def check(case, cond, detail=""):
    if not cond:
        FAILS.append(f"{case}: {detail}")
    print(f"  {'ok  ' if cond else 'FAIL'} {case}" + (f"  -- {detail}" if not cond else ""))


# ----------------------------------------------------------------- quote and alias matching
def test_pure_helpers():
    from _audit_t1_v3 import quote_in, alias_hit, distinctive, _metric_named

    print("\nquote_in -- span fallback (every span length is tried in turn, so one stray")
    print("           character does not fail the whole check)")
    body = "we evaluate our system on the benchmark and report the decision weighted score of forty four point eight percent overall"
    q = "we evaluate our system on the benchmark and report the decision weighted score of forty four"
    check("quote_in: exact quote found", quote_in(q, body))
    check("quote_in: falls back to a shorter span when one character differs",
          quote_in("**" + q, body), "a markdown marker must not fail the whole quote")
    check("quote_in: unrelated text still rejected",
          not quote_in("this sentence appears nowhere in the source text at all", body))

    print("\nalias_hit -- a name inside a longer name is not that name (EB-ALFRED is not ALFRED)")
    check("alias_hit: exact name matches", alias_hit("we evaluate on ALFRED tasks", "ALFRED"))
    check("alias_hit: EB-ALFRED does not match ALFRED",
          not alias_hit("we evaluate on EB-ALFRED tasks", "ALFRED"),
          "a longer name containing ours must not count as ours")

    print("\ndistinctive -- genre words carry no identity (tau-bench must not normalise to 'bench')")
    check("distinctive: strips the genre suffix", distinctive("tau-bench") != "bench")
    check("distinctive: two unrelated *Bench names differ",
          distinctive("WorkstreamBench") != distinctive("tau-bench"))

    print("\n-- a metric quote must NAME the metric, not merely occur in the paper")
    check("metric quote naming nothing is rejected (BLADE: 'increasing performance')",
          _metric_named("average score", "increasing performance") is False)
    check("metric quote naming the metric is accepted",
          _metric_named("average score", r"\textbf{Average} & 8.09 & \textbf{8.73}") is True)
    check("abbreviation counts (Acc. for accuracy)",
          _metric_named("accuracy", "Acc. 85.2 on the test split") is True)
    check("full official name matches its own quote",
          _metric_named("decision-type weighted F1-score",
                        "We report the decision-type weighted F1-score") is True)
    check("a metric with nothing to look for is undecided, not failed",
          _metric_named("unspecified", "anything at all") is None)


# ----------------------------------------------------------------- the re-run decision
def test_rerun_decision():
    from _audit_t1_v3 import rerun_decision
    print("\nrerun_decision -- --force must rerun in the default stage mode")
    cur = {"provenance": {"extract_version": "e9"}}
    old = {"provenance": {"extract_version": "e7"}}

    r, _ = rerun_decision(cur, "all", True, "e9")
    check("--force reruns in the DEFAULT stage mode", r,
          "without this, --force prints `skip` and reruns nothing")
    r, _ = rerun_decision(cur, "extract", True, "e9")
    check("--force reruns in extract mode too", r)

    r, note = rerun_decision(old, "all", False, "e9")
    check("a stale record is NOT rebuilt silently in the default mode", not r,
          "auto-rebuilding would turn a default run into a full re-extraction")
    check("...but the skip line names the stale version", "stale e7" in note and "e9" in note,
          f"note was {note!r}")

    # rerun_decision rebuilds only on --force or for a resolved_only record; a stale version is only named in the note.
    r, _ = rerun_decision(old, "extract", False, "e9")
    check("staleness alone does not rebuild under --stage extract either", not r,
          "the driver's extract entry runs in this mode; rebuilding on staleness would "
          "re-extract every stale record on a default run")
    r, _ = rerun_decision({"stage": "resolved_only"}, "extract", False, "e9")
    check("a resolved_only record is input, not a result", r)


# ----------------------------------------------------------------- what survives a re-extraction
def test_record_level_fields_carry():
    """Fields other stages add to the RECORD, not to its rows, survive a re-extraction too.

    `carry_annotations` covers rows. Record-level additions are carried by an explicit list in the
    assembler, and a field missing from that list is destroyed by the next extraction -- for
    example `leaderboard_official`, the entries read from the official boards, the only channel
    that can see systems which post a score and never write a paper.
    """
    print("\n-- record-level fields added by other stages survive re-extraction")
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "_audit_t1_v3.py")).read()
    for f in ("leaderboard_official", "duplicate_of", "identity_provenance",
              "aliases_excluded", "subsets"):
        check(f"{f} is carried across a rebuild", f'_ex.get("{f}")' in src,
              "a stage's output must survive the stage that rebuilds the record")


def test_carry_annotations():
    from _audit_t1_v3 import carry_annotations
    print("\ncarry_annotations -- the judgments of later stages survive a rebuild of the rows")
    old = [{"paperId": "p1", "method": "MDAgents", "score": "0.82",
            "repro_repo_verdict": "R2", "attribution_ok": True, "changed_setting": True},
           {"paperId": "p2", "method": "Foo", "score": "0.50",
            "repro_repo_verdict": "R0", "attribution_ok": False}]
    new = [{"paperId": "p1", "method": "MDAgents", "score": "0.82"},
           {"paperId": "p2", "method": "Foo", "score": "0.71"},
           {"paperId": "p3", "method": "Bar", "score": "0.10"}]
    carry_annotations(new, old)

    check("method-level judgment survives a rebuild",
          new[0].get("repro_repo_verdict") == "R2",
          "the repo verdict decides whether a comparator can be re-run at all")
    check("score-level judgment survives when the number is unchanged",
          new[0].get("attribution_ok") is True)
    check("method-level judgment survives even when the number moved",
          new[1].get("repro_repo_verdict") == "R0",
          "the repo does not change because the paper was re-read")
    check("score-level judgment is DROPPED when the number moved",
          "attribution_ok" not in new[1],
          "an attribution verdict belongs to one number, not to the method")
    check("...and the drop is recorded rather than silent",
          new[1].get("attribution_stale_score_changed", {}).get("was") == "0.50")
    check("a genuinely new row inherits nothing",
          "repro_repo_verdict" not in new[2])
    check("a retired field is NOT resurrected (changed_setting, split into changed_protocol and trained_on_benchmark)",
          "changed_setting" not in new[0],
          "carrying it back would revive a field the schema deliberately split")

    print("\n  ...including rows whose NAME an enrichment stage rewrote")
    # Macro expansion turns `\name` into `OS-Symphony`; re-extraction emits `\name` again, so
    # a key built only from `method` misses and the row loses everything, not merely its name.
    old2 = [{"paperId": "p9", "method": "OS-Symphony", "method_raw": "\\name",
             "method_name_macro_expanded": True, "score": "79.4%",
             "repro_repo_verdict": "R2"}]
    new2 = [{"paperId": "p9", "method": "\\name", "score": "79.4%"}]
    carry_annotations(new2, old2)
    check("a macro-named row is matched by its pre-expansion name",
          new2[0].get("repro_repo_verdict") == "R2",
          "a key built only from `method` misses every macro-named row")
    check("...and the resolved name is restored",
          new2[0].get("method") == "OS-Symphony",
          "the expansion is mechanical and came from this paper's own source")


# ----------------------------------------------------------------- usable method names
def test_usable_name():
    from verify_repro_by_repo import usable_name
    print("\nusable_name -- no length threshold stands in for the question 'is this a name'")
    for n in ("ARR", "MTR", "RAO", "Agent S2", "OS-Symphony", "Word TF-IDF LR"):
        ok, why = usable_name(n, kind="name")
        check(f"real name usable: {n!r}", ok, f"rejected as {why}")

    check("no length rule survives: a long judged name is still usable",
          usable_name("Subgoal Graph Augmented Actor Critic Refinement", kind="name")[0],
          "a length gate rejects anything of five words or more")

    print("\n  the one mechanical fact stays in code")
    ok, why = usable_name(r"\methodname{}", kind="name")
    check("an unexpanded LaTeX macro is rejected even when judged a name",
          not ok and why == "latex_macro_unresolved")

    print("\n  the judged kinds do the rest")
    for kind, name in (("description", "a pipeline that leverages a Large Language Model"),
                       ("generic", "our multi-agent framework"),
                       ("model_only", "Claude 3.5 Sonnet"),
                       ("modified", "modified FILM")):
        check(f"{kind} is not lookupable", not usable_name(name, kind=kind)[0])

    print("\n  a missing judgment must not become a negative finding")
    check("no judgment available -> treated as usable, so we look rather than discard",
          usable_name("SomeUnjudgedName", kind=None)[0])


# ----------------------------------------------------------------- repository verdicts and their cache
def test_repo_verdict_keeps_its_inputs():
    """A repo verdict must record the two judgments it is derived from, not only the outcome.

    `is_official` -- is this the METHOD'S repository, as opposed to a complete implementation of
    something else -- settles the case of a method with no repository of its own that is matched
    to a similarly named project. A verdict that uses it without keeping it cannot be reviewed.
    """
    print("\n-- a repo verdict carries the answers it was derived from")
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "verify_repro_by_repo.py")).read()
    for f in ("is_official", "is_official_reason", "coverage", "quote_verified", "name_match"):
        check(f"repo verdict keeps {f}", f'"{f}":' in src)


def test_cache_contract():
    from verify_repro_by_repo import needs_judgment
    print("\nneeds_judgment -- the results file is a cache, not a transcript of the last run")
    prior = {"Known": {"repro": "R2"}, "Unresolved": {"repro": "unknown"}}
    check("an already-judged method is not re-judged", not needs_judgment("Known", prior))
    check("an unjudged method is judged", needs_judgment("New", prior))
    check("--force re-judges everything", needs_judgment("Known", prior, force=True))
    check("a verdict from an older rule version is re-judged",
          needs_judgment("Known", {"Known": {"repro": "R2", "rule_version": "rr2"}},
                         version="rr3"),
          "bumping the rule must invalidate this file as well as the model cache underneath, or a "
          "run that adds a new question re-judges nothing and reports success")
    check("a verdict from the current rule version is kept",
          not needs_judgment("Known", {"Known": {"repro": "R2", "rule_version": "rr3"}},
                             version="rr3"))
    check("--redo-unknown revisits only the unknowns",
          needs_judgment("Unresolved", prior, redo_unknown=True)
          and not needs_judgment("Known", prior, redo_unknown=True),
          "a new discovery channel can change `unknown` and nothing else")


# ----------------------------------------------------------------- the leaderboard reader
def test_leaderboard_reader():
    from read_leaderboard import _is_board, _rows_from_markdown
    print("\nread_leaderboard -- 'the biggest table on the page' can be a GitHub file listing")
    check("a repo file listing is not a leaderboard",
          not _is_board(["Name", "Name", "Last commit message", "Last commit date"]),
          "a repository page with no results table must yield no board")
    check("a real leaderboard header is kept",
          _is_board(["Model", "Institution", "Success rate", "Date"]))
    check("a header naming only the benchmark is still kept",
          _is_board(["", "OSWorld"]), "boards do head their score column oddly")

    md = ("| Strategy | Pass^1 |\n|---|---|\n| ReAct | 0.42 |\n"
          "| Act | 0.38 |\n| Plan | 0.51 |\n")
    cols, rows = _rows_from_markdown(md)
    check("markdown boards still parse", cols == ["Strategy", "Pass^1"] and len(rows) == 3,
          f"got {cols} / {len(rows)} rows")


# ----------------------------------------------------------------- rejection reasons reach the record
def test_rejection_reasons_are_persisted():
    print("\n-- every 'why did this quote fail' flag is written to the record")
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "_audit_t1_v3.py")).read()
    # The record assembler is an explicit allowlist, so a flag added elsewhere is silently absent.
    for f in ("changed_protocol_quote_unsupportive", "full_set_quote_unsupportive",
              "trained_on_benchmark_quote_unsupportive", "metric_quote_unsupportive"):
        check(f"{f} reaches the record", f'"{f}": r.get("{f}")' in src,
              "computed but not persisted reads as an unexplained `false`")


# ----------------------------------------------------------------- prompt schema and output allowlist
def test_every_prompt_field_reaches_the_record():
    """The row schema and the output allowlist must not drift apart.

    A field that is in the prompt, and answered by the model every time, never reaches disk when
    the record assembler's allowlist does not name it (`setting_note`, the field that carries how
    a number was sampled, and `method_type_reason` are examples). This asserts the whole mapping
    instead of a list of fields.
    """
    import re
    print("\n-- every field the model is asked for must reach the record")
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "_audit_t1_v3.py")).read()
    i = src.index('"method_name"')
    j = src.index('"confidence": number}}', i)
    schema = [m.group(1) for m in
              re.finditer(r'^\s*"([a-z_]+)"\s*:', src[i:j], re.M)]
    k = src.index('    lb = [{"method":')
    allow = src[k:src.index('"comparison_type":', k) + 200]
    # Fields the record deliberately renames on the way out.
    rename = {"method_name": "method", "absolute_score": "score",
              "evaluated_full_set": "full_set", "reproducible_harness": "repro"}
    # `quote` and `score` belong to the score_settings sub-objects, not to the row.
    #
    # `repro_evidence` is a DELIBERATE exception, and the reason has to be written down or the
    # next reader will "fix" it. The extractor is asked for it, but `verify_method_repro.py` owns
    # that field and fills it from a quote it verified; carrying the extractor's paper-read answer
    # would put the weaker value in the row, and `carry_annotations` only fills fields that are
    # ABSENT, so the evidence-backed one would then never be restored after a re-extraction. The
    # rule is "every field the model is asked for reaches the record OR a named stage owns it" --
    # not "every field is written here".
    # `roles` belongs to the benchmark_binding_evidence sub-objects, like `quote` in
    # score_settings -- sub-object fields travel inside their array, not as row fields.
    ignore = {"quote", "score", "repro_evidence", "roles"}
    missing = [f for f in dict.fromkeys(schema)
               if f not in ignore
               and f'r.get("{f}")' not in allow
               and f'"{rename.get(f, f)}"' not in allow]
    check("no prompt field is dropped on the way to disk", not missing,
          f"asked for but never written: {missing}")

    # The gates' own intermediate results are evidence too. `benchmark_binding_verified: false`
    # cannot be reviewed without the three checks it is derived from, and those were computed and
    # dropped -- the same defect one level below the prompt, which the check above cannot see
    # because these fields are not in any schema.
    for f in ("binding_quote_in_source", "binding_quote_names_benchmark", "binding_colocated",
              "binding_chain_verified", "binding_established_by"):
        check(f"gate input {f} reaches the record", f'"{f}": r.get("{f}")' in src,
              "a verdict without its inputs cannot be reviewed")


def test_output_budget_matches_schema():
    """The output cap has to grow when the schema does.

    When a per-row evidence array is added and the cap stays where it was, the JSON truncates
    mid-array and a benchmark loses most of its rows in a run that reports success.
    """
    import re
    print("\n-- the extraction output cap must fit the row schema")
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "_audit_t1_v3.py")).read()
    caps = [int(m) for m in re.findall(r'^EXTRACT_MAXTOK = (\d+)', src, re.M)]
    check("the cap is a named constant, so the cache key can include it", bool(caps),
          "a cap outside the cache key means raising it serves the old truncated answers back")
    check("the cap is part of the extraction cache key",
          "EXTRACT_MAXTOK," in src.replace(" ", "").replace("\n", ""),
          "with the cap outside the key, the old truncated answer is served from the cache")
    for c in caps:
        check(f"cap {c} fits a multi-row answer under the current schema", c >= 6000,
              "a row carries benchmark_binding_evidence; a cap of 2600 truncates mid-array")


def test_allowlisted_fields_still_carry():
    """A field in BOTH the output allowlist and the carry list must survive a rebuild.

    The allowlist writes each of its keys unconditionally, `None` included, so a carry gated on
    `f not in r` can never fire for an allowlisted field. Each change is correct alone and the
    two cancel, which a test of either one alone cannot see.
    """
    import _audit_t1_v3 as A
    src = open(f"{os.path.dirname(os.path.abspath(__file__))}/_audit_t1_v3.py").read()
    code = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith("#"))
    check("the carry tests the VALUE, not the presence of the key",
          "f not in r" not in code,
          "an allowlisted field always has its key, so `f not in r` silently disables its carry")
    for f in A._CARRY_SCORE + A._CARRY_METHOD:
        if f'"{f}": r.get(' not in src:
            continue                       # not allowlisted; nothing to cancel
        old = {"paperId": "p1", "method": "M", "score": "1.0", f: "carried"}
        new = [{"_paperId": "p1", "method": "M", "score": "1.0", f: None}]
        A.carry_annotations(new, [old])
        check(f"allowlisted field `{f}` survives a rebuild", new[0].get(f) == "carried",
              "the field is emitted as None by the allowlist and the carry did not overwrite it")


def test_stage_stamps_are_not_an_enumerated_list():
    """Every `*_version` on the old record must be carried, not a hand-written subset."""
    src = open(f"{os.path.dirname(os.path.abspath(__file__))}/_audit_t1_v3.py").read()
    check("stage version stamps are carried by pattern, not by a fixed tuple",
          '_k.endswith("_version")' in src,
          "a hardcoded list drops every stage added after it was written, and the loss looks "
          "exactly like the stage never having run")


def test_pipeline_stage_order():
    """The orchestrator's stage list must exist, and its hard dependencies must hold.

    These orderings are not style. Each one, violated, destroys data with no error: a link written
    before the extraction that rebuilds its rows; a name resolved before the attribution that
    decides a name is needed; a repository looked up under a string the naming stage then
    replaces; a board fetched with no rows to attach it to.
    """
    import importlib.util, os
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("run_audit", f"{here}/run_audit.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    order = [s[0] for s in m.STAGES]
    for name, script, _a, _n in m.STAGES:
        check(f"stage `{name}` points at a script that exists",
              os.path.exists(f"{here}/{script}"), f"{script} is not next to run_audit.py")
    def before(a, b):
        return a in order and b in order and order.index(a) < order.index(b)
    for a, b, why in (
            ("extract", "boards", "a board has nothing to attach to before the rows exist"),
            ("extract", "link", "extraction rebuilds rows; a link written first is destroyed"),
            ("boards", "link", "there is nothing to link before the board is fetched"),
            ("attribution", "names",
             "attribution is what judges whether the method field is a name"),
            ("names", "repro_repo",
             "a renamed row must be looked up under the new name, not the string it replaced"),
            ("extract", "attribution", "a row must exist before its attribution can be checked")):
        check(f"`{a}` runs before `{b}`", before(a, b), why)
    check("the repository stage is in the pipeline at all",
          "repro_repo" in order,
          "a stage outside the list is run by hand, and nothing checks how wide it runs")


def test_judged_fields_have_a_consumer():
    """Every judgment stored on a record must be read by something that shows or uses it.

    A judgment with no consumer is invisible from either end: the producing stage looks correct,
    the consumer looks correct, and only the pair is wrong (`full_set` and `changed_protocol`
    computed and never rendered; `legitimacy` stored and not consulted by `is_comparator`). So the
    pair is what gets checked.
    """
    import glob as _g, json
    from collections import Counter
    root = config.D
    here = os.path.dirname(os.path.abspath(__file__))
    consumers = ""
    for p in [f"{here}/render_leaderboard.py", f"{here}/make_ui_data.py"] + ([PAGE] if PAGE else []):
        if os.path.exists(p):
            consumers += open(p).read()
    if not consumers:
        return
    seen = Counter()
    for f in _g.glob(f"{root}/_v3_audit/*.json")[:120]:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12":
            continue
        for r in (d.get("leaderboard") or [])[:30]:
            for k, v in r.items():
                if v not in (None, [], {}, "", False):
                    seen[k] += 1
    # Every script that WRITES to the audit records must be a stage: a script run once by hand
    # leaves every record extracted afterwards without what it produces, and nothing says so.
    _root = here
    _pipe = open(f"{_root}/run_audit.py").read()
    _writers = []
    for _f in sorted(glob.glob(f"{_root}/*.py")):
        _b = os.path.basename(_f)
        if _b.startswith(("test_", "_")) or _b in ("run_audit.py", "build.py"):
            continue
        _src = open(_f, errors="ignore").read()
        # A writer opens a record for writing. Readers and one-off analyses do not.
        if "_v3_audit" in _src and re.search(r"""open\([^)]*,\s*['"]w['"]""", _src):
            _writers.append(_b)
    # Not every writer is a stage. A tool that repairs one past defect, or that discovers
    # candidates before the pipeline starts, is correctly run by hand -- but "correctly by hand"
    # and "forgotten" look identical from outside. So each writer is declared, with why, and a
    # new one fails this gate until somebody decides which it is.
    _NOT_A_STAGE = {
        # discovery: run before the pipeline, over the literature rather than over the records
        "find_missing_benchmarks.py": "finds benchmarks the watchlist lacks; pre-pipeline",
        "find_variants.py": "finds name-family siblings; pre-pipeline",
        "classify_missing.py": "sorts discovered names into benchmark/duplicate/other; pre-pipeline",
        "select_candidates.py": "judges which discovered benchmarks are worth auditing; pre-pipeline",
        # identity adjudication: a human-in-the-loop track with its own apply step
        "adjudicate_duplicates.py": "decides which records are one benchmark under two names",
        "adjudicate_identity.py": "independent adjudication of identity decisions",
        "apply_identity.py": "writes adjudicated identity into the records",
        "repair_identity.py": "incremental identity repair driven by adjudication output",
        "apply_filter.py": "marks out-of-scope benchmarks; a scope decision, not an extraction",
        # remediation for a specific past defect, not something a fresh record needs
        "backfill_rejected_quotes.py": "recovers quotes behind rejections made before quotes were kept",
        "refresh_stale_fulltext_rows.py": "re-reads rows whose source full text was truncated",
        "expand_binding_quotes.py": "superseded by `_expand_macros` inside extract",
        "expand_method_names.py": "superseded by `_expand_macros` inside extract",
        "recover_absolute.py": "recovers scores for rows extracted before the retry path existed",
        # support: fetched on demand by the stage that needs it
        "fetch_bibliographies.py": "fetches bibliographies for citations the key alone cannot settle",
        "fetch_leaderboards.py": "superseded by the `boards` stage",
        # analysis and export, reading the records rather than deciding them
        "export_final.py": "exports deliverables",
        "align_metrics.py": "superseded by `metric_key` aliases in render_leaderboard",
        "revalidate_evidence.py": "recomputes mechanical flags with current code; free, run on demand",
        # these three write to the records and no driver entry starts them: they are run by hand (README.md)
        "add_benchmarks.py": "intake: appends new entries to the watchlist; pre-pipeline",
        "verify_method_type.py": "per-row method typing with its own --estimate and --apply; run by hand",
        "resolve_method_macros.py": "macro expansion used by the macro validators; its own entry point is run by hand",
    }
    _missing = [b for b in _writers if f'"{b}"' not in _pipe and b not in _NOT_A_STAGE]
    check("every script that writes to the records is a stage or is declared not to be",
          not _missing,
          f"undeclared: {', '.join(_missing)} -- wire it into run_audit.py or say in _NOT_A_STAGE "
          f"why it is run by hand, because forgotten and deliberate look the same from here")

    # Fields that decide whether a row can be used or compared. A new one joins this list when a
    # stage starts writing it; that is the moment it needs a reader, not months later.
    DECIDES = ("full_set", "changed_protocol", "comparison_type", "defining_paper_baseline",
               "from_defining_paper", "row_group_mismatch", "on_benchmark_axis",
               "score_column_corrected", "column_disagreement", "paper_defined_metrics",
               # What the strong model changed when it re-read a row the mini model had already
               # read. It costs about what the whole first sweep costs, and until it is shown,
               # nobody can check a single one of its overrides.
               "strong_pass",
               # A board that 404s and a board nobody has ever looked for are the same absence in
               # the record unless the failure is kept and shown.
               "board_fetch_failed")
    for k in DECIDES:
        if seen.get(k, 0) < 5:
            continue
        check(f"`{k}` is read by a consumer",
              f'"{k}"' in consumers or f"'{k}'" in consumers or f".{k}" in consumers,
              f"{seen[k]} rows carry it and nothing shows or uses it -- a judgment with no "
              f"consumer is the same as no judgment")


# ----------------------------------------------------------------- results stated late in a paper
def test_late_result_reaches_the_context():
    """The name windows must not be only the first mentions, joined in order and cut at the cap: a
    paper that names the benchmark dozens of times and states its test result mid-paper would never
    show the extractor the number."""
    from _audit_t1_v3 import snippets
    print("\nsnippets -- a result stated at the 31st mention still reaches the context")
    filler = "".join(f"Paragraph {i}. Here we discuss HybridQA questions in general terms. " + "lorem " * 300 + "\n"
                     for i in range(30))
    text = ("\\begin{document}\n" + filler +
            "Our system achieves 59.0\\% EM and 68.4\\% F1 on the held-out test set of HybridQA.\n\\end{document}")
    # The percent signs are escaped as in LaTeX source; an unescaped % would start a comment.
    ctx = snippets(text, ["HybridQA"])
    check("late result window kept under the cut", "59.0\\% EM and 68.4\\% F1" in ctx,
          "the window holding the result was cut")


def test_headline_from_settings_is_gated():
    """A row whose extraction lists per-setting numbers and no overall figure is not dropped as
    "no number": the strong model picks the overall result. The headline it writes must consist of
    the chosen settings' own numbers (a digit inside a metric name, F1, is not one), and then passes
    the same score gate as any number."""
    import _audit_t1_v3 as A
    print("\nheadline from settings -- the composed headline is checked number by number")
    q = "Ours & 59.3 & 68.3 & 59.0 & 68.4"
    st = [{"setting": "dev, EM", "score": "59.3", "quote": q}, {"setting": "test, EM", "score": "59.0", "quote": q},
          {"setting": "test, F1", "score": "68.4", "quote": q}]
    src = "Table 3: results on HybridQA (dev EM, F1, test EM, F1). " + q + " \\\\"
    saved = (A.llm, A.cache_get, A.cache_put)
    try:
        A.cache_get, A.cache_put = (lambda k: None), (lambda k, v: None)
        A.llm = lambda *a, **k: '{"indices": [1, 2], "headline": "59.0 EM / 68.4 F1", "why": "test split"}'
        r = A._headline_from_settings({"method_name": "Ours"}, "HybridQA", ["HybridQA"], st, src)
        check("test EM and F1 taken together", r.get("absolute_score") == "59.0 EM / 68.4 F1"
              and r.get("score_verified") is True, f"got {r.get('absolute_score')!r}")
        A.llm = lambda *a, **k: '{"indices": [1], "headline": "61.0 EM", "why": "x"}'
        r = A._headline_from_settings({"method_name": "Ours"}, "HybridQA", ["HybridQA"], st, src)
        check("a number the settings do not hold is refused", not r.get("absolute_score"),
              f"got {r.get('absolute_score')!r}")
        A.llm = lambda *a, **k: '{"indices": [], "headline": null, "why": "backbones"}'
        r = A._headline_from_settings({"method_name": "Ours"}, "HybridQA", ["HybridQA"], st, src)
        check("no choice keeps the row without a headline", not r.get("absolute_score"))
    finally:
        A.llm, A.cache_get, A.cache_put = saved


# ----------------------------------------------------------------- text the paper never typesets
def test_unprinted_source_is_not_read():
    """Only what LaTeX typesets is the paper. A chart in a file the main file never includes, joined after the
    main file, sits right after \\end{document} and would become a result row. Unused files and text after
    \\end{document} must both be gone; included files, by any spelling, must stay."""
    import io, tarfile
    import fulltext_lib as F
    print("\nfulltext -- unused files and text after \\end{document} are dropped, included files kept")
    body = "We test on HybridQA and report results below. " * 60
    files = {
        "main.tex": ("\\documentclass{article}\n\\begin{document}\n" + body + "\n\\input{sections/results}\n"
                     "\\input sections/extra\n\\input{sections/hidden}\n\\appendix\n\\input{Appendix}\n% \\input{figures/ood}\n% \\end{document} in a comment\n"
                     "Still printed.\n\\end{document}\nLeftover after the end: 55.5\n"),
        "sections/results.tex": "\\begin{table}Ours & 12.2 \\\\ \\caption{Results on HybridQA}\\end{table}\n",
        "sections/extra.tex": "An extra section with 33.3 in it.\n",
        "figures/ood.tex": "% unused chart\n\\addplot coordinates {(HybridQA,77.8) (HiTab,10.4)};\n",
        # a template's sample document sorts before the real main file, and the main file
        # writes \\input{Appendix} for appendix.tex
        "aaa_example_paper.tex": "\\documentclass{article}\n\\begin{document}\nTemplate sample.\n\\end{document}\n",
        "appendix.tex": "Appendix table: Ours & 44.4 on HybridQA.\n",
        # a rebuttal letter with its own document, a backup copy named like a live file,
        # and the two block forms LaTeX does not typeset
        "rebuttal.tex": "\\documentclass{article}\n\\begin{document}\nWe now report 66.6 for the reviewers.\n\\end{document}\n",
        "sections/backup/results.tex": "\\begin{table}Ours & 77.7 \\\\ \\caption{Old results on HybridQA}\\end{table}\n",
        "sections/hidden.tex": "Shown 11.1.\n\\iffalse\nHidden 22.2 \\ifx\\a\\b nested \\fi still hidden 23.3\n\\fi\n"
                               "\\begin{comment}\nCommented 24.4\n\\end{comment}\nShown again 25.5.\n",
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, text in files.items():
            data = text.encode(); ti = tarfile.TarInfo(name); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    saved = F._http
    try:
        F._http = lambda url, timeout=90: io.BytesIO(buf.getvalue())
        txt = F._latex("0000.00000") or ""
    finally:
        F._http = saved
    check("a file the document never includes is dropped", "77.8" not in txt, "the unused chart is still read")
    check("text after \\end{document} is dropped", "55.5" not in txt, "the main file's tail is still read")
    check("a file included with braces is kept", "Ours & 12.2" in txt, "sections/results was lost")
    check("a file included without braces is kept", "33.3" in txt, "sections/extra was lost")
    check("a commented \\end{document} does not cut", "Still printed." in txt, "text before the real end was cut")
    check("a second document sorted first does not displace the main file",
          "Ours & 12.2" in txt and "Still printed." in txt, "the main file was dropped")
    check("an inclusion command matches the file name regardless of case", "44.4" in txt, "appendix.tex was lost")
    check("a rebuttal letter with its own document is not the paper", "66.6" not in txt, "the rebuttal was read")
    check("a backup copy named like an included file is not read", "77.7" not in txt, "the backup copy was read")
    check("\\iffalse blocks and comment environments are dropped", "22.2" not in txt and "23.3" not in txt
          and "24.4" not in txt and "11.1" in txt and "25.5" in txt, "an untypeset block was read, or a typeset line lost")


def test_commented_tables_are_not_evidence():
    """A table the authors commented out is not part of the paper; the table retry harvested it anyway."""
    from _audit_t1_v3 import extract_evidence
    print("\nextract_evidence -- a commented-out table is not harvested")
    body = ("\\begin{table}Ours & 12.2 \\\\ \\caption{Results on HybridQA}\\end{table}\n"
            "% \\begin{table}Ours & 99.9 \\\\ \\caption{Old results on HybridQA}\\end{table}\n")
    ev = extract_evidence(body, ["HybridQA"], "Ours")
    check("the live table is harvested", "12.2" in ev, "the live table was lost")
    check("the commented-out table is not", "99.9" not in ev, "a commented-out table reached the retry")


def main():
    global PAGE
    if "--page" in sys.argv:
        PAGE = sys.argv[sys.argv.index("--page") + 1]
    print(__doc__.split("\n")[0])
    for t in (test_pure_helpers, test_rerun_decision, test_record_level_fields_carry,
              test_carry_annotations,
              test_usable_name, test_repo_verdict_keeps_its_inputs, test_cache_contract, test_leaderboard_reader,
              test_rejection_reasons_are_persisted,
              test_every_prompt_field_reaches_the_record,
              test_output_budget_matches_schema,
              test_allowlisted_fields_still_carry,
              test_stage_stamps_are_not_an_enumerated_list,
              test_pipeline_stage_order,
              test_judged_fields_have_a_consumer,
              test_late_result_reaches_the_context,
              test_headline_from_settings_is_gated,
              test_unprinted_source_is_not_read,
              test_commented_tables_are_not_evidence):
        t()
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED:")
        for f in FAILS:
            print(f"   {f}")
        sys.exit(1)
    print("all gates hold")


if __name__ == "__main__":
    main()
