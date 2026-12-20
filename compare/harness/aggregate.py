#!/usr/bin/env python3
"""Turn a Harbor job into the benchmark-level numbers the paper reports.

Harbor gives one reward per trial and a mean over them. That is not what most of these benchmarks
are scored on. SciTab's headline is 3-class accuracy over the whole set, with macro-F1 beside it,
and neither can be recovered from an average of per-instance rewards; STaRK is per-domain hit@1 and
MRR. The per-trial reward is the INPUT to those, not the answer.

Every benchmark's evaluator ships the function that closes that gap: `aggregate()` beside the
`evaluate()` the verifier calls. This script reads a Harbor job directory, recovers each trial's
per-instance record, groups by benchmark, and hands the group to that benchmark's own `aggregate()`.
On trials whose task allowed the network it also scans the agent's record for the gold answer's
wording and for requests to a place that publishes the answer key.

    python -m compare.harness.aggregate $COMPARE_WORK/jobs/<job>
    python -m compare.harness.aggregate $COMPARE_WORK/jobs/<job> --json out.json
"""
import argparse, glob, importlib.util, json, os, re, sys
from collections import defaultdict
from collections.abc import Mapping

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from compare import paths  # noqa: E402


class _NoRecords(Exception):
    """Raised to skip the headline when the records aggregate() needs were never written."""


def load_evaluator(slug, task_dir=None, prefer_spec=False):
    """The benchmark's own evaluator module.

    From the TASK first. Every task vendors `tests/evaluator.py` so that it is self-contained, and a
    job can be aggregated on a machine that has only the job and its tasks. The benchmark folder of
    this repository is the second place.
    """
    spec_dir = str(paths.benchmark_dir(slug))
    task = ((f"{task_dir}/tests/evaluator.py", f"{task_dir}/tests"),) if task_dir else ()
    shipped = ((f"{spec_dir}/evaluator.py", spec_dir),)
    # A task vendors the evaluator it was emitted with, which is what makes it
    # self-contained and is the right default. But that copy is a SNAPSHOT: fix a
    # scorer in the benchmark folder and every already-emitted task keeps the old one,
    # so a finished job re-aggregates to the number the old scorer produced. --prefer-spec
    # re-reports such a job against the current scorer without re-running anything.
    order = shipped + task if prefer_spec else task + shipped
    for path, base in order:
        if path and os.path.exists(path):
            break
    else:
        # Not found is not the same fact as "this benchmark has no aggregate()".
        # Record where the evaluator was looked for so the caller can say which it is.
        load_evaluator.searched = [p for p, _ in order]
        load_evaluator.import_error = None
        return None
    load_evaluator.searched = None
    spec = importlib.util.spec_from_file_location(f"_eval_{slug}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, base)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        # Distinct from "not found": a missing dependency of the evaluator is a fact about this
        # machine, not about the benchmark, and is reported as such.
        print(f"  ! {slug}: evaluator would not import ({type(e).__name__}: {e})",
              file=sys.stderr)
        load_evaluator.searched = None
        load_evaluator.import_error = f"{path} ({type(e).__name__}: {e})"
        return None
    finally:
        sys.path.pop(0)
    return mod


def null_floor(slug, task_dir=None):
    """What a solver that reads nothing scores on this benchmark.

    The null solver's score is recorded in the benchmark's `generator_summary.json`. It is not
    near zero everywhere: scorers that award credit for a constant answer give it 0.27 on OOLONG
    and 0.37 accuracy on SciTab, so a run has to be read against it.

    Resolved the way `load_evaluator` resolves: the task first when it carries one, then the
    benchmark folder.
    """
    for path in ((f"{task_dir}/tests/generator_summary.json",) if task_dir else ()) + (
            str(paths.benchmark_dir(slug) / "generator_summary.json"),):
        if os.path.exists(path):
            try:
                ns = (json.load(open(path)) or {}).get("null_solver")
            except Exception:
                return None
            return ns if isinstance(ns, Mapping) else None
    return None


_SCOREISH = ("score", "accuracy", "macro_f1", "mean", "ndcg", "recall", "hit", "f1", "pass",
             "reward", "rate", "mrr")


def headline_numbers(headline):
    """Every number the benchmark's aggregate() reported, and every one it withheld.

    The headline is not printed as a truncated JSON string: the leading fields of most headlines
    are constants (the metric's name, the scorer's provenance), so a cut would land before the
    numbers that matter.

    When a subset has no instances the evaluator correctly reports `null` rather than a fabricated
    zero. None is printed here as loudly as any number, so that an empty subset cannot read as a
    result.
    """
    if not isinstance(headline, Mapping):
        return [], []
    out, missing = [], []

    def take(k, v):
        # Numbers and explicit Nones only. `scorer_source` matches "score" as a substring and is a
        # provenance URL, so a name test alone would put a commit hash in the score list.
        if not any(t in k.lower() for t in _SCOREISH):
            return
        if isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            out.append((k, v))
        elif v is None:
            missing.append((k, v))
        elif (isinstance(v, (list, tuple)) and len(v) == 2
              and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)):
            out.append((k, f"[{v[0]}, {v[1]}]"))     # a confidence interval
    for k, v in headline.items():
        if k != "metrics":
            take(k, v)
    m = headline.get("metrics")
    if isinstance(m, Mapping):
        for k, v in m.items():
            if isinstance(v, Mapping):      # per-subset dicts, e.g. medagentsbench
                for k2, v2 in v.items():
                    take(f"{k}.{k2}", v2)
            else:
                take(k, v)
    return out, missing


def floor_breaches(headline, mean_reward, ns):
    """Metrics where the run did not clear the do-nothing baseline.

    Compares like with like: `per_metric` is keyed by metric name and each entry is
    [measured_on_materialized, expected_on_published]. The published figure is the
    one to clear, since that is the set being scored.
    """
    if not isinstance(ns, Mapping):
        return []
    out = []
    hm = (headline or {}).get("metrics") if isinstance(headline, Mapping) else None
    per = ns.get("per_metric")
    if isinstance(hm, Mapping) and isinstance(per, Mapping):
        for name, pair in per.items():
            got = hm.get(name)
            want = (pair[1] if isinstance(pair, (list, tuple)) and len(pair) > 1
                    else pair if isinstance(pair, (int, float)) else None)
            if isinstance(got, (int, float)) and isinstance(want, (int, float)) and got <= want:
                out.append((name, got, want))
    if not out and isinstance(mean_reward, (int, float)):
        want = ns.get("expected_on_published_task", ns.get("mean_score"))
        if isinstance(want, (int, float)) and mean_reward <= want:
            out.append(("mean_reward", mean_reward, want))
    return out


# On a run allowed to reach the web, scan what the agent actually did for the gold answer's own
# words. Only DISTINCTIVE free-form golds: an option letter or a short number legitimately appears
# in the prompt, so matching those yields false positives and nothing else.
_META_KEYS = {"split", "category", "level", "alias", "repo_commit", "source_url", "game_index",
              "row_index", "official_row", "evaluator", "canonical_id", "metric", "task",
              "instance_id", "instance_index", "domain", "query_id"}


def gold_strings(gold):
    out = []
    for k, v in (gold or {}).items():
        if k in _META_KEYS:
            continue
        if isinstance(v, str):
            sv = v.strip()
            if len(sv) >= 8 and not sv.isdigit():
                out.append(sv)
    return out


def web_scan(tdir, task_dir):
    """(hits, scanned) -- gold wording found in the agent's own record of what it did.

    A finding is not proof the agent looked the answer up; it is the fact that the answer's words
    are in its transcript, which is the thing a reader has to be told. The scan runs only where the
    task allowed the network, because everywhere else the question cannot arise.
    """
    if not task_dir or not os.path.exists(f"{task_dir}/task.toml"):
        return None, False
    toml_txt = open(f"{task_dir}/task.toml", errors="ignore").read()
    agent_net = re.search(r"\[agent\][^\[]*network_mode\s*=\s*\"([^\"]+)\"", toml_txt, re.S)
    env_net = re.search(r"\[environment\][^\[]*network_mode\s*=\s*\"([^\"]+)\"", toml_txt, re.S)
    mode = (agent_net or env_net).group(1) if (agent_net or env_net) else "public"
    if mode != "public":
        return None, False
    try:
        gold = json.load(open(f"{task_dir}/tests/gold.json"))
    except Exception:
        return None, False
    blob = []
    for pat in ("agent/trajectory.json", "agent/*.txt", "agent/sessions/**/*.jsonl"):
        for f in glob.glob(f"{tdir}/{pat}", recursive=True):
            try:
                blob.append(open(f, errors="ignore").read())
            except Exception:
                pass
    if not blob:
        return None, False
    text = "\n".join(blob)
    return [g for g in gold_strings(gold) if g in text][:3], True


# The gold-wording scan above answers "are the answer's words in the transcript". It cannot answer
# the other question: did the agent go and FETCH the answer key. Several benchmarks publish their
# answers in the same public dataset repository the questions come from, and nothing in a scorer
# can detect an agent that downloads them.
#
# A hit here is not proof either: an agent may open a dataset page and learn nothing from it. It is
# the fact a reader must be handed before believing the number. Absence of a hit IS informative: it
# is what lets a run with open web access be trusted at all.
GOLD_SOURCE_PATTERNS = [
    (r"huggingface\.co", "huggingface.co"),
    (r"hf\.co/datasets", "hf.co/datasets"),
    (r"\bdatasets\.load_dataset\b", "datasets.load_dataset()"),
    (r"\bhf_hub_download\b", "hf_hub_download()"),
    (r"\bsnapshot_download\b", "snapshot_download()"),
]


def gold_source_scan(tdir, task_dir, extra_patterns=()):
    """(hits, scanned) -- did the agent reach for a place that publishes this benchmark's answers.

    Runs only on network-open tasks, for the same reason web_scan does: closed containers cannot
    reach anything, so a hit would be meaningless and a miss would prove nothing.
    """
    if not task_dir or not os.path.exists(f"{task_dir}/task.toml"):
        return None, False
    toml_txt = open(f"{task_dir}/task.toml", errors="ignore").read()
    agent_net = re.search(r"\[agent\][^\[]*network_mode\s*=\s*\"([^\"]+)\"", toml_txt, re.S)
    env_net = re.search(r"\[environment\][^\[]*network_mode\s*=\s*\"([^\"]+)\"", toml_txt, re.S)
    mode = (agent_net or env_net).group(1) if (agent_net or env_net) else "public"
    if mode != "public":
        return None, False
    blob = []
    for pat in ("agent/trajectory.json", "agent/*.txt", "agent/sessions/**/*.jsonl"):
        for f in glob.glob(f"{tdir}/{pat}", recursive=True):
            try:
                blob.append(open(f, errors="ignore").read())
            except Exception:
                pass
    if not blob:
        return None, False
    text = "\n".join(blob)
    hits = []
    for rx, label in list(GOLD_SOURCE_PATTERNS) + list(extra_patterns):
        n = len(re.findall(rx, text, re.I))
        if n:
            hits.append({"pattern": label, "occurrences": n})
    return hits, True


_REASON_FIELDS = ("rationale", "reasoning", "explanation")


def final_message_answer(tdir, task_dir):
    """The answer of the agent's final message, as the evaluator's `final_kwargs`, or None.

    The paper's rule for every result: each answer is read from the answer file, or else from the
    agent's final message. The message is taken as the answer object when it is a JSON object, and
    otherwise as the value of the task's answer field: the first field of the answer-file shape
    that the prompt states, leaving out the free-text reasoning fields."""
    from compare import coding_agents
    ad = coding_agents.detect(tdir)
    if ad is None:
        return None
    msg = ad.read_trial(tdir).get("final_message")
    if not isinstance(msg, str) or not msg.strip():
        return None
    try:
        obj = json.loads(msg)
    except ValueError:
        obj = None
    if isinstance(obj, dict) and obj:
        return obj
    fields = []
    try:
        m = re.search(r"as a single JSON object:\n\n    (\{.*\})\n",
                      open(f"{task_dir}/instruction.md", encoding="utf-8").read())
        fields = [k for k in json.loads(m.group(1)) if k not in _REASON_FIELDS] if m else []
    except (OSError, ValueError, TypeError):
        fields = []
    return {(fields[0] if fields else "answer"): msg}


def rescore_from_final_message(slug, tdir, task_dir, instance):
    """(reward, record) of the final message's answer, scored by the task's evaluator; None when the
    trial has no final message or the evaluator cannot score it here."""
    fk = final_message_answer(tdir, task_dir)
    if fk is None or not task_dir or not os.path.exists(f"{task_dir}/tests/gold.json"):
        return None
    ev = load_evaluator(slug, task_dir)
    if ev is None:
        return None
    try:
        gold = json.load(open(f"{task_dir}/tests/gold.json", encoding="utf-8"))
        record = ev.evaluate(None, fk, gold, instance_index=instance)
        v = record.get("score")
        reward = float(v) if isinstance(v, (int, float, bool)) else 0.0
    except Exception as e:                              # noqa: BLE001
        print(f"  ! {slug}: the final message of {os.path.basename(tdir)} could not be scored here "
              f"({type(e).__name__}: {str(e)[:90]}); the answer-file score stands", file=sys.stderr)
        return None
    return reward, record


def trials(job_dir):
    """Every trial in a job, and every trial that could not be read.

    The dropped list is the point. If the trial count were taken after the unreadable trials are
    skipped, a trial that vanished would leave the numerator and the denominator together, and the
    summary could never say anything but "N/N trials finished and were scored".
    """
    out, dropped, unresolved = [], [], set()
    for name in sorted(os.listdir(job_dir)):
        tdir = f"{job_dir}/{name}"
        if not os.path.isdir(tdir):
            continue
        if not os.path.exists(f"{tdir}/result.json"):
            dropped.append((name, "no result.json")); continue
        try:
            res = json.load(open(f"{tdir}/result.json"))
        except Exception as e:
            dropped.append((name, f"result.json unreadable: {type(e).__name__}")); continue
        rewards = ((res.get("verifier_result") or {}).get("rewards")) or {}
        reward = rewards.get("reward")
        # `tests/meta.json` is written by the converter and is the only place the trial says which
        # benchmark and which instance it is. The task NAME is not a substitute: two benchmarks
        # can produce the same slug and a renamed task would silently regroup.
        meta = {}
        for cand in (f"{tdir}/verifier/meta.json", f"{tdir}/artifacts/logs/meta.json"):
            if os.path.exists(cand):
                try: meta = json.load(open(cand)); break
                except Exception: pass
        if not meta:
            m = re.match(r"(.+?)-(\d{5})__", name) or re.match(r"(.+?)-(\d{5})$", name)
            if m:
                meta = {"benchmark": m.group(1), "instance": int(m.group(2))}
        if not meta.get("benchmark"):
            dropped.append((name, "no benchmark: neither meta.json nor the task name gave one"))
            continue
        # The evaluator's whole return, written by `check.py` into a collected directory. Reading
        # a `detail=` line out of stdout instead would hand `aggregate()` a string where it wants
        # the label pairs and per-domain fields that produce the headline metric.
        # `record_ok` separates "the evaluator wrote nothing here" from "it wrote an empty record".
        # Without it an absent detail.json would give `record = {}`, `setdefault` would refill
        # exactly the two fields the evaluator never reads, `aggregate()` would return normally,
        # and the headline would be pinned regardless of performance.
        record, detail, record_ok = {}, None, False
        answer_file = None
        dp = f"{tdir}/verifier/detail.json"
        if os.path.exists(dp):
            try:
                d = json.load(open(dp))
                answer_file = d.get("answer")
                record = d.get("evaluator_record") or {}
                record_ok = bool(record)
                detail = record.get("detail")
                if meta.get("benchmark") is None:
                    meta["benchmark"] = d.get("benchmark")
            except Exception as e:
                record_note = f"detail.json unreadable: {type(e).__name__}"
                dropped.append((name, record_note + " (trial still counted; its record is not)"))
        if detail is None and os.path.exists(f"{tdir}/verifier/test-stdout.txt"):
            m = re.search(r"detail=(.*)$", open(f"{tdir}/verifier/test-stdout.txt",
                                                errors="ignore").read(), re.M)
            detail = m.group(1).strip().strip("'\"") if m else None
        # Harbor stores the task path as it was typed, often RELATIVE. When it cannot be resolved,
        # web_scan finds no gold.json and the answer-leak line would simply not appear. Try the
        # plausible roots and say when none of them resolved.
        task_dir = ((res.get("config") or {}).get("task") or {}).get("path")
        if task_dir and not os.path.isabs(task_dir):
            jd = os.path.dirname(os.path.abspath(job_dir.rstrip("/")))
            roots = [os.path.join(jd, ".."), jd, os.path.abspath(job_dir.rstrip("/")),
                     os.environ.get("HARBOR_TASKS_ROOT") or "", os.getcwd(), str(paths.WORK)]
            found = None
            for r in roots:
                if not r:
                    continue
                cand = os.path.normpath(os.path.join(r, task_dir))
                if os.path.exists(f"{cand}/task.toml"):
                    found = cand; break
            task_dir = found or os.path.normpath(os.path.join(jd, "..", task_dir))
            if not found:
                unresolved.add(task_dir)
        # Answer file, else final message: a trial whose verifier found no answer in the answer file
        # is scored on the answer of the agent's final message.
        answer_source = "answer_file"
        if record_ok and not answer_file:
            redo = rescore_from_final_message(meta["benchmark"], tdir, task_dir, meta.get("instance"))
            if redo is not None:
                reward, record = redo
                detail = record.get("detail") if isinstance(record, Mapping) else None
                answer_source = "final_message"
        hits, scanned = web_scan(tdir, task_dir)
        src_hits, src_scanned = gold_source_scan(tdir, task_dir)
        out.append({"benchmark": meta["benchmark"], "instance": meta.get("instance"),
                    "reward": reward, "detail": detail, "record": record, "trial": name,
                    "gold_in_transcript": hits, "web_scanned": scanned, "task_dir": task_dir,
                    "gold_source_reached": src_hits, "gold_source_scanned": src_scanned,
                    "record_ok": record_ok, "answer_source": answer_source,
                    "status": "error" if reward is None else "ok"})
    trials.dropped = dropped
    trials.unresolved = unresolved
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    ap.add_argument("--json", dest="out_json", default=None)
    ap.add_argument("--prefer-spec", action="store_true",
                    help="score with the shipped spec's evaluator instead of the copy vendored into "
                         "the task. Use when a scorer was fixed after the job ran -- it re-reports "
                         "recorded trials and never re-runs the agent.")
    a = ap.parse_args()

    rows = trials(a.job_dir)
    dropped, unresolved = getattr(trials, "dropped", []), getattr(trials, "unresolved", set())
    # The denominator comes from the PLAN, not from what survived reading.
    planned = None
    for f, pick in ((f"{a.job_dir.rstrip('/')}/lock.json", lambda d: len(d.get("trials") or []) or None),
                    (f"{a.job_dir.rstrip('/')}/result.json", lambda d: d.get("n_total_trials"))):
        if planned is None and os.path.exists(f):
            try: planned = pick(json.load(open(f)))
            except Exception: pass
    if not rows:
        print(f"no trials found under {a.job_dir}", file=sys.stderr)
        return 1

    by = defaultdict(list)
    for r in rows:
        by[r["benchmark"]].append(r)

    report = {}
    for slug, rs in sorted(by.items()):
        scored = [r for r in rs if isinstance(r["reward"], (int, float))]
        mean = sum(r["reward"] for r in scored) / len(scored) if scored else None
        entry = {"n_trials": len(rs), "n_scored": len(scored),
                 "answers_from_final_message": sum(1 for r in rs if r.get("answer_source") == "final_message"),
                 "mean_reward": round(mean, 4) if mean is not None else None,
                 "errors": [r["trial"] for r in rs if r["status"] == "error"][:5],
                 "web_scanned": sum(1 for r in rs if r.get("web_scanned")),
                 "gold_source_scanned": sum(1 for r in rs if r.get("gold_source_scanned")),
                 "gold_source_reached": [{"trial": r["trial"], "found": r["gold_source_reached"]}
                                         for r in rs if r.get("gold_source_reached")],
                 "gold_in_transcript": [{"trial": r["trial"], "found": r["gold_in_transcript"]}
                                        for r in rs if r.get("gold_in_transcript")]}

        # The benchmark's own aggregate, when it has one. `aggregate()` takes the per-instance
        # records the evaluator produced; a Harbor trial keeps the reward but not that record, so
        # what can be reconstructed here is the score and the detail line. Where aggregate() needs
        # more than that, say so rather than printing a mean and calling it the metric.
        ev = load_evaluator(slug, next((r.get("task_dir") for r in rs if r.get("task_dir")), None),
                            prefer_spec=a.prefer_spec)
        agg = getattr(ev, "aggregate", None) if ev else None
        if ev is None:
            where = getattr(load_evaluator, "searched", None) or []
            broke = getattr(load_evaluator, "import_error", None)
            entry["headline"] = None
            if broke:
                entry["headline_note"] = (
                    f"THE EVALUATOR WAS FOUND AND WOULD NOT IMPORT on this machine: {broke}. "
                    f"This says nothing about the benchmark -- install the dependency and "
                    f"re-run aggregate. The mean below is a mean of rewards, not the metric.")
            else:
                entry["headline_note"] = (
                    "NO EVALUATOR FOUND, so whether this benchmark has an aggregate() is UNKNOWN. "
                    "Looked in: " + (", ".join(where) or "(nowhere -- no task dir and no spec)") +
                    ". The mean below is a mean of rewards, not the benchmark's metric.")
        elif agg is None:
            entry["headline"] = None
            entry["headline_note"] = ("this benchmark's evaluator was loaded and defines no "
                                      "aggregate(); the mean of per-instance rewards is all there is")
        else:
            try:
                # The evaluator's own records, as it produced them, with the fields the
                # aggregate needs. `score`/`instance_index` are filled only where absent.
                # `setdefault` on an EMPTY record refills exactly the two fields the evaluator
                # never reads, so aggregate() returns normally over rows carrying no labels and the
                # headline is pinned regardless of performance. A record that was never written is
                # not a record.
                recs, blank = [], 0
                for r in scored:
                    rec = dict(r["record"] or {})
                    if not rec:
                        blank += 1
                    rec.setdefault("score", r["reward"])
                    rec.setdefault("instance_index", r["instance"])
                    recs.append(rec)
                if blank:
                    entry["headline"] = None
                    entry["headline_note"] = (
                        f"NOT COMPUTED: {blank} of {len(scored)} scored trial(s) carry no evaluator "
                        f"record, so aggregate() would run over rows with no labels. The mean below "
                        f"is a mean of rewards.")
                    raise _NoRecords()
                entry["headline"] = agg(recs)
                entry["headline_note"] = "computed by the benchmark's own aggregate()"
            except _NoRecords:
                pass          # the note was already written, and it is not an aggregate() failure
            except Exception as e:
                entry["headline"] = None
                entry["headline_note"] = (
                    f"aggregate() failed on these records ({type(e).__name__}: {str(e)[:90]}). "
                    f"The mean below is NOT this benchmark's metric.")
        ns = null_floor(slug, next((r.get("task_dir") for r in rs if r.get("task_dir")), None))
        if ns:
            entry["null_floor"] = {k: ns.get(k) for k in
                                   ("strategy", "expected_on_published_task", "per_metric")
                                   if ns.get(k) is not None}
            entry["below_null_floor"] = [
                {"metric": m, "scored": got, "floor": want}
                for m, got, want in floor_breaches(entry.get("headline"), entry.get("mean_reward"), ns)]
        else:
            entry["null_floor"] = None
            entry["below_null_floor"] = None
        report[slug] = entry

    # A verdict, before the numbers. "Did this run work" is a different question from "what did it
    # score", and a reader who only has the second one cannot tell a model that failed the task from
    # a harness that failed the model: a broken task conversion produces a plausible score, not an
    # error.
    n_all = len(rows)
    n_scored = sum(1 for r in rows if isinstance(r["reward"], (int, float)))
    n_err = n_all - n_scored
    n_answered = sum(1 for r in rows if (r.get("record") or {}).get("score") is not None
                     or isinstance(r["reward"], (int, float)))
    print("=" * 72)
    missing = (planned - n_all) if isinstance(planned, int) else 0
    if dropped or missing > 0 or unresolved:
        print()
        for name, why in dropped:
            print(f"  !! NOT IN ANY NUMBER BELOW: {name} — {why}")
        if missing > 0:
            print(f"  !! {missing} planned trial(s) produced no directory at all "
                  f"({planned} planned, {n_all} read)")
        for td in sorted(unresolved):
            print(f"  !! answer-leak scan DID NOT RUN: no task.toml found for {td}. "
                  f"Contamination is UNCHECKED for those trials, not absent.")
    no_rec = [r["trial"] for r in rows if not r.get("record_ok")]
    if no_rec:
        print(f"  !! {len(no_rec)} trial(s) carry no evaluator record, so any headline below was "
              f"computed from score alone — not from the labels the metric needs.")
    if n_err == 0 and n_all and not dropped and missing <= 0:
        print(f"RUN OK — {n_all}/{n_all} trials finished and were scored.")
    elif n_err == 0 and n_all:
        print(f"RUN INCOMPLETE — {n_all} trial(s) scored, but see the !! lines above.")
        print("         Scores below are the agent's performance, not the harness's.")
    else:
        print(f"RUN INCOMPLETE — {n_err} of {n_all} trials produced no score.")
        print("         Those are harness or environment failures, NOT the agent being wrong.")
        print("         Look at jobs/<ts>/<trial>/exception.txt and .../verifier/test-stdout.txt.")
    print("=" * 72 + "\n")

    for slug, e in report.items():
        print(f"{slug:28} {e['n_scored']:>4}/{e['n_trials']:<4} scored   "
              f"mean {e['mean_reward'] if e['mean_reward'] is not None else '-'}")
        if e.get("answers_from_final_message"):
            print(f"{'':28} {e['answers_from_final_message']} answer(s) read from the final message "
                  f"(no answer in the answer file)")
        if e.get("headline") is not None:
            nums, absent = headline_numbers(e["headline"])
            metric = ((e["headline"].get("metrics") or {}).get("official_metric")
                      if isinstance(e["headline"], Mapping) else None)
            print(f"{'':28} headline{f' ({metric})' if metric else ''}:")
            for k, v in nums:
                print(f"{'':30} {k:<28} {v}")
            for k, _ in absent:
                print(f"{'':30} {k:<28} NONE — the evaluator reported no value for this. "
                      f"It is not a zero.")
            if not nums and not absent:
                print(f"{'':30} aggregate() returned no numeric field: "
                      f"{json.dumps(e['headline'], ensure_ascii=False)[:200]}")
        else:
            print(f"{'':28} {e['headline_note']}")
        if e.get("below_null_floor"):
            for b in e["below_null_floor"]:
                print(f"{'':28} !! {b['metric']} {b['scored']:.4f} does NOT clear the do-nothing "
                      f"baseline {b['floor']:.4f} — this is not evidence of solving anything")
        elif e.get("null_floor") is None:
            print(f"{'':28} null floor UNKNOWN: no null_solver recorded, so a score near chance "
                  f"cannot be told from a score above it")
        if e["errors"]:
            print(f"{'':28} errored trials: {', '.join(e['errors'])}")
        if e["gold_in_transcript"]:
            print(f"{'':28} !! gold wording appears in {len(e['gold_in_transcript'])} "
                  f"web-enabled transcript(s): "
                  f"{', '.join(x['trial'] for x in e['gold_in_transcript'][:3])}")
        elif e["web_scanned"]:
            print(f"{'':28} {e['web_scanned']} web-enabled trial(s) scanned, nothing found")
        # The other half: not "are the answer's words here" but "did it go where the answers live".
        if e.get("gold_source_reached"):
            print(f"{'':28} !! reached a source that publishes this benchmark's answers, in "
                  f"{len(e['gold_source_reached'])} trial(s): "
                  f"{', '.join(x['trial'] for x in e['gold_source_reached'][:3])}")
            for x in e["gold_source_reached"][:3]:
                print(f"{'':31} {x['trial']}: "
                      f"{', '.join(h['pattern'] + ' x' + str(h['occurrences']) for h in (x['found'] or []))}")
            print(f"{'':28}    a hit is not proof the answer was used, but the number cannot be "
                  f"reported without saying this happened")
        elif e.get("gold_source_scanned"):
            print(f"{'':28} {e['gold_source_scanned']} web-enabled trial(s) checked for reaching the "
                  f"answer key's own host, none did")

    if a.out_json:
        json.dump(report, open(a.out_json, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {a.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
