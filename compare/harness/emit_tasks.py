#!/usr/bin/env python3
"""Emit Harbor task directories from a materialized benchmark.

A benchmark instance is materialized as a set of typed variables, a task signature that names the
output fields, and a gold record (see materialize.py). Harbor's model is a container, a prompt,
and a file the verifier reads. This script translates one to the other, per instance, so that a
coding agent and a purpose-built agent can be run on the SAME instance and scored by the same
scorer.

The gold answer goes to `tests/`, which Harbor copies into the container only AFTER the agent
phase: a probe run from the agent phase reports `/tests: No such file or directory`.

    python -m compare.harness.emit_tasks scitab --n 20

Reads   benchmarks/<slug>/                      (run policy, scorer, generator summary)
        $COMPARE_WORK/instances/<slug>/_cmp/    (materialized instances)
Writes  $COMPARE_WORK/tasks/<slug>/<slug>-<index>/   (or --out)
"""
import argparse, ast, csv, glob, io, json, os, re, shutil, subprocess, sys

try:
    from compare import paths
except ImportError:      # run as a script: put the repository root on the import path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from compare import paths


def load_vars(instdir):
    """The instance's variables, as the generator wrote them.

    Each variable is taken from the binding NAMED AFTER IT. Taking "the first name that is not a
    dunder" instead returns `annotations` for every file that opens with
    `from __future__ import annotations`, which is most of them.
    """
    out, dropped = {}, []

    # variable_configs.json is the generator's OWN declaration of every variable and the file it
    # lives in. It is preferred over inferring from file names, because the file-name rule assumes
    # one variable per .py. A generator that puts every variable in a single module (inputs.py,
    # instance_variables.py) has no binding named after the file; the fallback below would then
    # return the module's LAST assignment and drop the rest, leaving a prompt without its
    # question. Reading the declaration handles both layouts.
    cfg_path = f"{instdir}/variable_configs.json"
    if os.path.isfile(cfg_path):
        try:
            cfg = json.load(open(cfg_path))
        except Exception as e:
            cfg = None
            dropped.append(("variable_configs.json", f"{type(e).__name__}: {e}"))
        if cfg:
            by_file = {}
            for c in cfg:
                if isinstance(c, dict) and c.get("name") and c.get("var_file"):
                    by_file.setdefault(c["var_file"], []).append(c["name"])
            for var_file, names in by_file.items():
                path = f"{instdir}/{var_file}"
                if not os.path.isfile(path):
                    dropped.extend((n, f"var_file {var_file} not on disk") for n in names)
                    continue
                ns = {"__file__": path, "__name__": var_file[:-3] if var_file.endswith(".py") else var_file,
                      "__builtins__": __builtins__}
                try:
                    exec(open(path).read(), ns)
                except Exception as e:
                    dropped.extend((n, f"{type(e).__name__}: {e}") for n in names)
                    continue
                for n in names:
                    if n in ns:
                        out[n] = ns[n]
                    else:
                        dropped.append((n, f"declared in variable_configs.json but not defined in {var_file}"))
            if out:
                for name, why in dropped:
                    print(f"  -- VARIABLE DROPPED: {name} ({why})", file=sys.stderr)
                load_vars.dropped = dropped
                return out

    # No declaration on disk: fall back to one-variable-per-file inference.
    for fn in sorted(os.listdir(instdir)):
        if not fn.endswith(".py"):
            continue
        name = fn[:-3]
        # A bare `exec(src, {})` gives the module no `__file__` and no `__name__`, and generators
        # stage their data with `Path(__file__).parent`. Without them the exec raises, the
        # variable is dropped, and `instruction()` builds the prompt from whatever survived: it
        # iterates the keys that ARE in `v`, so a missing question raises nothing and leaves no
        # placeholder.
        path = f"{instdir}/{fn}"
        ns = {"__file__": path, "__name__": name, "__builtins__": __builtins__}
        try:
            exec(open(path).read(), ns)
        except Exception as e:
            dropped.append((name, f"{type(e).__name__}: {e}"))
            continue
        if name in ns:
            out[name] = ns[name]
        else:
            # Fall back to the LAST plain binding: a module assigns its value after its imports.
            # Functions and modules are excluded, because with `__file__` supplied the last
            # binding of a module may be a staging helper, which would be rendered into the
            # prompt as `<function ... at 0x...>`.
            vals = [(k, v) for k, v in ns.items()
                    if not k.startswith("__") and not isinstance(v, type(os))
                    and not callable(v)]
            if vals:
                out[name] = vals[-1][1]
            else:
                dropped.append((name, "module defines no value under its own name"))
    for name, why in dropped:
        print(f"  -- VARIABLE DROPPED: {name} ({why})", file=sys.stderr)
    load_vars.dropped = dropped
    return out


# The order sections appear in when a benchmark does not say otherwise. It suits a short passage
# under a question, which is most of them.
DEFAULT_PROMPT_ORDER = ("claim", "question", "query", "table_caption", "table_markdown",
                        "context", "passage", "options", "label_options")


# Sentences that tell the agent what the network is. They are generated from `web_mode`, never
# written by hand in a generator. A hand-written sentence goes stale when the policy changes: the
# container is opened and the prompt still says there is no network, and an opened container the
# agent is not told about behaves like a closed one. Generating the sentence from the same field
# that sets `network_mode` and the agent's web-search switch keeps the three from drifting apart.
NETWORK_SENTENCE = {
    "none": "There is no network access in this container, so do not try to install, download or "
            "look anything up; work from what you are given.",
    "corpus_retrieval":
        "There is no network access in this container. Everything needed is staged with the task, "
        "so read it from disk rather than trying to fetch anything.",
    "open_web": "You have live network access and may search the web and fetch pages. Use it where "
                "it helps; it is part of this task, not a workaround.",
}


# Any hand-written network assertion already sitting in a generator's `instructions` string. It is
# STRIPPED AT EMIT TIME rather than deleted from the generators, because the string is baked into
# each materialized instance: stripping here makes the generated sentence the single source for
# instances materialized earlier and later alike, with no re-materialization.
# A sentence often asserts BOTH facts at once ("no data files are staged in this container and
# there is no network"), so removing it would drop a true statement about staging along with the
# stale one about the network. The emitter knows both facts for certain: it copies the staged data
# itself and it reads web_mode. So both sentences are generated, and the hand-written one goes.
# The leading `[^.\n]*` runs from the start of the line, so when the sentence opens a list item it
# swallows the "- " marker with it and would leave a line that starts with a bare space. The
# marker is captured separately and put back; when the sentence was the whole item, the marker
# goes too, or an empty "- " line would remain.
_HANDWRITTEN_NET = re.compile(
    r"(?P<bullet>^[ \t]*(?:[-*+]|\d+[.)])[ \t]+)?"
    r"[^.\n]*\b(?:no network|NO network|no internet|network access|not connected to the "
    r"internet)\b[^.\n]*\.\s*", re.M)


def _strip_net_match(m):
    bullet = m.group("bullet")
    at_line_start = m.start() == 0 or m.string[m.start() - 1] == "\n"
    if not bullet:
        # A sentence that opened its line leaves nothing to separate from; a separator there
        # becomes a leading space on the line that follows ("There is no network access and
        # nothing to install. Everything needed..." -> " Everything needed...").
        return "" if at_line_start else " "
    whole_item = m.group(0).endswith("\n") or m.end() == len(m.string)
    return "" if whole_item else bullet


def strip_handwritten_network(text):
    """(text without any network assertion, how many were removed)."""
    out, n = _HANDWRITTEN_NET.subn(_strip_net_match, text)
    return re.sub(r"[ \t]{2,}", " ", out).strip(), n


def staging_sentence(staged):
    """What the prompt says about staged files, from whether any were actually staged."""
    if staged:
        return ("The data for this task is staged under `data/` in your workspace; read it from "
                "there.")
    return "No data files are staged in this container; the prompt is everything you are given."


def network_sentence(web_mode, tool_hosts=None):
    """What the prompt tells the agent about the network, from the policy that enforces it."""
    if tool_hosts:
        hosts = ", ".join(tool_hosts)
        return ("Network access in this container is restricted to a fixed list of services and "
                f"nothing else: {hosts}. General web search and page fetching are not available. "
                "Reach those services if they help; anything else will fail.")
    return NETWORK_SENTENCE.get(web_mode, NETWORK_SENTENCE["none"])


def instruction(v, sig, order=None, net_sentence=None, stage_sentence=None,
                answer_format_note=None):
    """The prompt. Every variable of the instance has to appear here as text, because a container
    has no argument list.

    `order` overrides DEFAULT_PROMPT_ORDER, from the run policy's `prompt_order`. SECTION ORDER IS
    PART OF THE TASK, not formatting. The default puts the question first, which is right for a
    short passage but wrong for a benchmark whose text refers to its own layout: OOLONG's
    questions are phrased "In the above data, ..." and each context ends "Recall: the preceding
    lines contain ...", both written by the benchmark's authors on the assumption that the
    context precedes the question. Rendered the default way those words point at nothing. Keys
    not named in the order follow it in dict order.
    """
    parts = []
    if v.get("instructions"):
        body = str(v["instructions"]).strip()
        if net_sentence:
            body, dropped = strip_handwritten_network(body)
            if dropped:
                print(f"  [web] dropped {dropped} hand-written network sentence(s); the policy's "
                      f"own sentence is used instead", file=sys.stderr)
        parts.append(body)
    tail = " ".join(x for x in (stage_sentence, net_sentence) if x)
    if tail:
        parts.append(tail)
    order = [k for k in (order or DEFAULT_PROMPT_ORDER) if k in v]
    for k in order + [k for k in v if k not in order and
                      k not in ("instructions", "answer_format", "instance_id", "instance")]:
        val = v[k]
        if isinstance(val, dict):
            body = "\n".join(f"  {a}: {b}" for a, b in val.items())
        elif isinstance(val, (list, tuple)):
            body = "\n".join(f"  - {x}" for x in val)
        else:
            body = str(val)
        if not str(body).strip():
            continue
        parts.append(f"## {k.replace('_', ' ').title()}\n\n{body}")
    fields = sorted(k for k in (sig or {}).get("output_names", ["answer"]))
    shape = ", ".join(f'"{f}": "..."' for f in fields)
    # `answer_format_note` is the POLICY's answer-format rule, distinct from the instance's own
    # `answer_format` variable. It exists for a reference system whose own prompt states a
    # convention the materialized instance does not. It is declared in the run policy, for the
    # same reason the network sentence is generated here: the instance text is already baked in.
    # A note must be quoted from the configuration that produced the reference number, at its
    # pinned commit, not from another configuration of the same paper.
    fmt = " ".join(x for x in (v.get("answer_format"), answer_format_note) if x)
    parts.append("## What to produce\n\nWrite your answer to `/workspace/answer.json` as a single "
                 f"JSON object:\n\n    {{{shape}}}\n\n"
                 + (f"Answer format: {fmt}\n" if fmt else ""))
    return "\n\n".join(parts) + "\n"



# Variables that partition a benchmark into arms rather than varying within one. A
# prefix that lands inside one of these emits a set that cannot be compared to
# anything, and the count still matches, so nothing downstream notices.
_ARM_KEYS = ("condition", "split", "domain", "subset", "arm", "label_condition")


def _instance_arms(cmp_dir, idxs):
    """{arm variable: {value: count}} over the given instances, cheaply."""
    import re as _re
    out = {}
    for i in idxs:
        f = f"{cmp_dir}/variables/instance_{i}/instance_result.json"
        try:
            blob = open(f, encoding="utf-8").read()
        except OSError:
            continue
        for k in _ARM_KEYS:
            m = _re.search(rf'"{k}"\s*:\s*"([^"]+)"', blob)
            if m:
                out.setdefault(k, {}).setdefault(m.group(1), 0)
                out[k][m.group(1)] += 1
    return out


def _warn_if_prefix_splits_an_arm(cmp_dir, every, idxs, pol):
    """Refuse a prefix that drops an entire arm of a stratified benchmark.

    OOLONG materializes its questions under two label conditions, one block after the other, and
    the reference number compares only to the second block. A prefix `--n` that ends inside the
    first block emits zero comparable instances, while a count check still sees the expected
    number of tasks.
    """
    if len(idxs) >= len(every):
        return
    full, part = _instance_arms(cmp_dir, every), _instance_arms(cmp_dir, idxs)
    for k, values in full.items():
        if len(values) < 2:
            continue
        got = part.get(k, {})
        missing = sorted(set(values) - set(got))
        if missing:
            print(f"\n  !! REFUSING TO EMIT A SLICE: instances are stratified by {k!r} into "
                  f"{sorted(values)}, and the first {len(idxs)} cover only {sorted(got)}.")
            print(f"     The {len(idxs)} tasks would carry no {k}={missing[0]!r} instance at all, "
                  f"and nothing downstream would say so -- the count still matches.")
            print(f"     Emit all {len(every)} (run_policy.emit_n), or name the arm you want with "
                  f"--only.")
            raise SystemExit(2)


def local_modules(bdir, roots=("evaluator.py", "dataset_adapter.py")):
    """Every .py in the benchmark dir that the evaluator needs, followed transitively.

    A fixed list ("evaluator.py", "dataset_adapter.py") leaves behind exactly the modules that
    make the grading faithful: the scorers taken from the benchmark's own repository
    (`_official_*.py`). In the container the import then fails and the evaluator reports a
    preflight failure, so a task whose ORACLE submits the gold answer scores 0.0. The imports are
    resolved instead of listed.
    """
    seen, out = set(), []
    queue = [r for r in roots if os.path.exists(f"{bdir}/{r}")]
    while queue:
        fn = queue.pop(0)
        if fn in seen:
            continue
        seen.add(fn)
        out.append(fn)
        try:
            tree = ast.parse(open(f"{bdir}/{fn}", encoding="utf-8").read())
        except Exception:
            continue
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.module:          # from .x import y
                    names.add(node.module.split(".")[0])
                elif node.level == 0 and node.module:
                    names.add(node.module.split(".")[0])
        for n in names:
            cand = f"{n}.py"
            if cand not in seen and os.path.exists(f"{bdir}/{cand}"):
                queue.append(cand)
        # A module loaded by PATH rather than by import is invisible to the walk above, e.g.
        #     path = Path(__file__).resolve().parent / "_official_grader.py"
        #     spec = importlib.util.spec_from_file_location("_official", path)
        # where the file name only ever appears as a string constant. Any string literal that
        # names a .py file sitting next to the evaluator is treated as a dependency: the file is
        # there and the code says its name.
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                v = node.value.strip()
                if v.endswith(".py") and "/" not in v and v not in seen \
                        and os.path.exists(f"{bdir}/{v}"):
                    queue.append(v)
    return out


def register_in_manifest(out_dir, made):
    """Record the tasks just written in the sibling dataset.toml, via `harbor add`.

    The manifest stage of run_stages.py resolves each task by NAME: a task that was never added
    is reported `skipped`, not missing, so the stage passes while checking nothing. Registering
    at emit time keeps every emitted task inside the check that verifies what is on disk.

    `harbor add <path>` recomputes the digest, so re-adding an existing task also refreshes a
    stale entry. Failure here is reported and does not fail the emit: the tasks on disk are
    correct either way, and a missing `harbor` binary should not stop somebody building them.
    """
    if not made:
        return
    manifest = os.path.join(os.path.dirname(os.path.abspath(out_dir)), "dataset.toml")
    if not os.path.isfile(manifest):
        print(f"  no dataset.toml beside {out_dir}; nothing to register", file=sys.stderr)
        return
    harbor = os.environ.get("HARBOR") or shutil.which("harbor")
    if not harbor:
        print("  harbor not on PATH and $HARBOR unset -- dataset.toml NOT updated. The manifest "
              "stage will report these tasks as skipped rather than checking them.", file=sys.stderr)
        return
    paths = sorted(glob.glob(os.path.join(out_dir, "*", "")))
    r = subprocess.run([harbor, "add", *paths, "--to", manifest],
                       capture_output=True, text=True)
    if r.returncode:
        print(f"  harbor add failed ({r.returncode}); dataset.toml NOT updated:\n"
              f"  {(r.stderr or r.stdout).strip()[:300]}", file=sys.stderr)
    else:
        print(f"  registered {len(paths)} task(s) in {manifest}")


def oracle_answer(outs, gold):
    """What a perfect answer looks like, in the output fields this task actually declares.

    The oracle exists to prove the TASK is scorable: if it does not reach 1.0 the task is broken,
    not the agent. That only works when the oracle speaks the task's own vocabulary: the output
    field is `ranked_ids` on STaRK while the gold stores `answer_ids`. Writing `{"answer": ...}`
    for every benchmark would score such tasks 0.0 and make working tasks look broken.

    Returns None when no mapping is derivable; the task then ships a stub that says so.
    """
    if not outs:
        return None

    def _unwrap(v):
        """A gold stored as a stringified one-element list is that element.

        OOLONG stores `answer` as the literal text "['human being']", and its own scorer parses the
        gold with ast.literal_eval(...)[0] before comparing. Handing the agent's side the raw
        string makes the oracle submit "['human being']" against a gold of 'human being', which
        scores 0.0 and reads as a broken task; the unwrapped form scores 1.0 on the same instance.
        """
        if not isinstance(v, str):
            return v
        t = v.strip()
        if not (t.startswith("[") and t.endswith("]")):
            return v
        try:
            lit = ast.literal_eval(t)
        except Exception:
            return v
        if isinstance(lit, (list, tuple)) and len(lit) == 1 and isinstance(lit[0], (str, int, float)):
            return lit[0]
        return v

    out = {}
    for name in outs:
        if name in ("answer", "final_answer", "prediction") \
                and gold.get("task_name") == "patient_gene_detection":
            # Biomni-Eval1 dispatches its scorer on task_name and this branch parses the answer
            # as JSON -- `user_dict.get("causal_gene")`, intersected with the gold -- while the
            # gold itself is stored as a BARE gene id. This has to be tested before the generic
            # `name in gold` below, which would otherwise hand the bare id straight back and
            # score 0. Its sibling `rare_disease_diagnosis` needs NO such wrapping: its gold is
            # already a JSON object carrying OMIM_ID, and wrapping it again would break it.
            genes = [x.strip() for x in str(gold.get("answer", "")).split(",") if x.strip()]
            out[name] = json.dumps({"causal_gene": genes})
        elif name in gold:
            out[name] = _unwrap(gold[name])
        elif name in ("diagnoses", "answers", "labels") and "answer" in gold:
            # A list-valued output field over a gold that stores the accepted answers.
            v = gold["answer"]
            out[name] = v if isinstance(v, list) else [v]
        elif name == "ranked_ids" and ("answer_ids" in gold or "gold_ids" in gold):
            # Ranking: the gold ids first, then the rest of the pool in the order given.
            # `gold_ids` is BRIGHT's spelling of the same thing.
            key = "answer_ids" if "answer_ids" in gold else "gold_ids"
            ids = list(gold[key])
            rest = [c for c in (gold.get("candidate_ids") or []) if c not in ids]
            top = gold.get("top_k")
            out[name] = (ids + rest)[:top] if isinstance(top, int) and top > 0 else ids + rest
        elif name in ("final_answer", "answer", "prediction") and "answer" in gold:
            # A scalar output field over a gold that stores the answer under a different name.
            out[name] = _unwrap(gold["answer"])
        elif name in ("final_answer", "answer", "prediction") and "label" in gold:
            # `label` is the table-QA spelling of the same scalar: SSTQA's gold is
            # {id, table_id, label} and stores the answer string under `label`. Without this the
            # benchmark ships the declining stub and its task validity is never proven.
            out[name] = _unwrap(gold["label"])
        elif name in ("objective", "optimal_value") and "ground_truth" in gold:
            # The scored numeric field. IndustryOR's gold stores it as `ground_truth`.
            out[name] = gold["ground_truth"]
        elif name in ("math_model", "python_code"):
            # Companion fields the task asks for but the evaluator does not score -- IndustryOR
            # collects a model and a program alongside the objective and grades only the objective.
            # A placeholder is right here; the oracle exists to prove the task is SCORABLE.
            # `solution`, `generated_code` and `python_solution` are deliberately NOT in this list:
            # those ARE the scored field on FrontierScience and FinanceMath, and a placeholder
            # would submit "oracle" as the answer and score 0 on a working task.
            out[name] = "oracle"
        elif name in ("answer", "final_answer", "prediction") and isinstance(gold.get("expected"), dict) \
                and gold.get("kind") == "multiple_choice":
            # ChemBench's gold is {letter: 0|1} and the scored answer is the letters whose score
            # is 1, comma-separated -- the surface upstream's own prompt asks for ("respond with
            # the letter(s) of the correct answer(s), separate multiple answers with a comma").
            out[name] = ", ".join(k for k, v in gold["expected"].items() if v == 1)
        elif name in ("answer", "final_answer", "prediction") and "expected" in gold \
                and gold.get("kind") == "numeric":
            out[name] = str(gold["expected"])
        elif name in ("answer", "final_answer", "prediction") and "gold_csv" in gold:
            # A gold stored as a CSV table, scored after being parsed back out of the agent's
            # TSV. GISA's shape. Two things have to be right or the oracle misreports the task:
            # the conversion has to be CSV-aware (cells legitimately contain commas), and
            # item/set/list need a header row that `table` must NOT have -- GISA reads its gold
            # for those three with header=None but always parses the PREDICTION with an inferred
            # header, so a headerless answer silently loses its first row and the gold fed back
            # verbatim scores 0.
            reader = csv.reader(io.StringIO(str(gold["gold_csv"]).lstrip("\ufeff")))
            rows_ = [r for r in reader if any(str(c).strip() for c in r)]
            if not rows_:
                return None
            body = "\n".join("\t".join(str(c) for c in r) for r in rows_)
            if str(gold.get("answer_type", "table")).lower() != "table":
                width = len(rows_[0])
                body = "\t".join(f"col{i + 1}" for i in range(width)) + "\n" + body
            out[name] = body
        elif name in ("rationale", "explanation", "reasoning"):
            out[name] = "oracle"
        else:
            return None
    return out


TEST_SH = "#!/bin/bash\nmkdir -p /logs/verifier\npython3 /tests/check.py\nexit 0\n"

# The benchmark's OWN evaluator decides the score. Reimplementing exact-match here would score
# SciTab (3-class accuracy and macro-F1 over the label set) and STaRK (hit@k and MRR over a ranking) as string
# equality, which is not those benchmarks. `evaluate()` is vendored into the task so the container
# needs nothing else.
#
# The text of CHECK_PY, comments included, is written into every task and is part of the task
# digest.
CHECK_PY = '''import json, pathlib, sys, traceback

sys.path.insert(0, "/tests")
import evaluator  # noqa: E402


def _plain(x):
    try:
        json.dumps(x); return x
    except TypeError:
        return repr(x)


def main():
    gold = json.loads(pathlib.Path("/tests/gold.json").read_text())
    idx = json.loads(pathlib.Path("/tests/meta.json").read_text())["instance"]
    p = pathlib.Path("/workspace/answer.json")
    final_kwargs = {}
    if p.exists():
        try:
            final_kwargs = json.loads(p.read_text())
        except Exception:
            final_kwargs = {}

    reward, detail, record = 0.0, None, None
    try:
        record = evaluator.evaluate("/workspace", final_kwargs, gold, instance_index=idx)
        v = record.get("score")
        reward = float(v) if isinstance(v, (int, float, bool)) else 0.0
        detail = record.get("detail")
    except Exception:
        record = {"error": traceback.format_exc()[-800:]}
        traceback.print_exc()

    out = pathlib.Path("/logs/verifier")
    out.mkdir(parents=True, exist_ok=True)
    # Harbor parses EVERY key of reward.json as a reward and requires a number, so ONLY the score
    # goes there.
    (out / "reward.json").write_text(json.dumps({"reward": reward}))
    # Everything else the evaluator produced, kept whole and structured. Not every metric is a mean
    # of per-instance rewards -- SciTab reports a 3-class macro-F1 over label pairs beside accuracy
    # and STaRK reports hit@k per domain -- and `aggregate()` needs these records, not the numbers
    # they were reduced to. `/logs` is collected off the container, so writing here is all it takes.
    (out / "detail.json").write_text(json.dumps({
        "benchmark": json.loads(pathlib.Path("/tests/meta.json").read_text())["benchmark"],
        "instance": idx,
        "reward": reward,
        "answer": _plain(final_kwargs),
        "evaluator_record": {k: _plain(v) for k, v in (record or {}).items()},
    }, ensure_ascii=False, indent=1))
    print(f"answer={final_kwargs!r}")
    print(f"reward={reward} detail={detail!r}")

    # UNGRADED IS NOT ZERO. An evaluator that cannot reach its judge -- or otherwise reports that it
    # did not grade this row -- has produced no measurement, and writing a well-formed 0.0 for it is
    # the most expensive failure in this pipeline: it is indistinguishable from a model that got the
    # answer wrong. A correct answer whose judge is unreachable reads `reward=0.0`, which is exactly
    # what a broken benchmark and a capable-but-wrong agent both look like.
    #
    # An evaluator signals this by returning a headline metric of None (as opposed to 0). When it
    # does, the verifier prints UNGRADED and exits non-zero. test.sh still exits 0 and reward.json
    # already holds 0.0, so Harbor itself records no error: the row is told apart from a wrong
    # answer by the UNGRADED line in test-stdout.txt and by the evaluator's record in detail.json.
    if isinstance(record, dict):
        m = record.get("metrics")
        headline = (m or {}).get("headline_metric") if isinstance(m, dict) else None
        if isinstance(m, dict) and headline and headline in m and m[headline] is None:
            print(f"UNGRADED: evaluator reported {headline}=None -- no measurement was made. "
                  f"This is not a score of 0.", file=sys.stderr)
            sys.exit(3)
        if record.get("error"):
            sys.exit(4)


# An evaluator is free to use multiprocessing, and the "spawn" start method re-imports __main__
# in the child process to rebuild the target function. __main__ inside this container is THIS
# file. Without the guard below, the child re-runs the entire verifier: it re-scores and races
# the parent to write /logs/verifier/reward.json, so whichever finishes last decides the score --
# and when the evaluator spawns during that re-run, the recursion is refused by Python and
# reward.json is never written at all, which surfaces as RewardFileNotFoundError.
if __name__ == "__main__":
    main()
'''

# The evaluator runs in this image, so whatever IT imports has to be here; the list is read off
# the evaluator's own source rather than guessed. A package missing in the verifier is
# indistinguishable, from the outside, from a wrong answer: an LLM-judge evaluator without the
# `openai` package scores a correct oracle 0.0.
# The agent's dependencies are deliberately NOT inferred here; an image carrying those would tie
# the task to one agent.
_STDLIB = {"json", "os", "re", "sys", "math", "typing", "pathlib", "collections", "itertools",
           "functools", "dataclasses", "statistics", "difflib", "string", "unicodedata", "csv",
           "io", "ast", "abc", "warnings", "hashlib", "random", "time", "datetime", "textwrap",
           "subprocess", "shutil", "glob", "copy", "enum", "traceback", "logging", "decimal",
           "argparse", "shlex", "tempfile", "threading", "concurrent", "urllib", "http",
           "fractions", "operator", "contextlib", "inspect", "types", "uuid", "base64", "zipfile",
           # `importlib` is stdlib, but an obsolete backport package of that name EXISTS on PyPI,
           # so a missing entry here does not fail the build: it silently installs the backport
           # into the image.
           "importlib", "sqlite3", "pickle", "gzip", "bz2", "lzma", "struct", "socket", "ssl",
           "signal", "platform", "getpass", "secrets", "heapq", "bisect", "array", "weakref",
           "numbers", "cmath", "unittest", "doctest", "pprint", "keyword", "token", "tokenize"}
_PKG_ALIAS = {"sklearn": "scikit-learn", "yaml": "PyYAML", "PIL": "Pillow", "bs4": "beautifulsoup4",
              "Levenshtein": "python-Levenshtein", "dateutil": "python-dateutil",
              # `pip install pytrec_eval` builds trec_eval from C sources, and the task image is
              # a slim Python image with no gcc, so the BUILD fails and the trial never starts.
              # The -terrier fork publishes prebuilt wheels and imports under the same name.
              "pytrec_eval": "pytrec-eval-terrier"}


def evaluator_deps(path):
    """Third-party modules the evaluator imports, as pip names."""
    import ast as _ast
    try:
        tree = _ast.parse(open(path).read())
    except Exception:
        return []
    mods = set()
    for n in _ast.walk(tree):
        if isinstance(n, _ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, _ast.ImportFrom) and n.level == 0 and n.module:
            mods.add(n.module.split(".")[0])
    local = {"evaluator", "dataset_adapter", "__future__"}
    # Module names that must never reach the pip line because no distribution of that name can be
    # installed. Putting one in the Dockerfile makes the image BUILD fail, which kills every trial
    # before the agent starts. An evaluator that wants such a module must reach it lazily and
    # degrade to a preflight failure when it is absent. No evaluator in this repository needs one.
    never_pip = set()
    return sorted(_PKG_ALIAS.get(m, m)
                  for m in mods - _STDLIB - local - never_pip
                  if not any(os.path.exists(f"{os.path.dirname(path)}/{m}{x}")
                             for x in (".py", "/__init__.py")))


# `data` reaches the agent ONLY through the COPY line of the Dockerfile. Harbor uploads
# environment/ as a directory only when the task has no build spec:
# should_upload_environment_dir() returns False the moment environment/Dockerfile exists, so with
# a Dockerfile present the directory is build context and nothing enters the image uncopied. A
# staged corpus without this line leaves /workspace empty while the instruction tells the agent to
# read data/<file>, and the oracle and nop gates still pass: the oracle writes the gold answer
# without opening the corpus. check_delivery.py tests the delivery itself.
#
# The base image is pinned by digest, not by tag. `python:3.12-slim` moves, and nothing in a
# finished job records which image it ran on. With the base pinned the image is a function of the
# Dockerfile and the build context, the Dockerfile lives in the task, and the task is digested in
# dataset.toml, which the manifest stage verifies.
#
# The pip layer still resolves at build time, so this does not make the image bit-identical
# forever; check_delivery.py records what was actually installed. To move to a newer base:
#     docker pull python:3.12-slim && \
#       docker inspect python:3.12-slim --format '{{index .RepoDigests 0}}'
# and change the line below deliberately, re-emitting every task so the digests move with it.
BASE_IMAGE = "python@sha256:7a8b475003c4fe15a2cd4e55e5cfc2f3560bdc9333d624f24cdd6d4340fd7a17"

# `environment_apt` exists because a Python wheel is not always self-contained: rasterio needs
# libexpat1, for example. Such a gap fails at IMPORT time inside the container while every build
# stays green, so the failure surfaces as a well-formed 0.0. Declared per benchmark in
# generator_summary.json.
DOCKERFILE = """FROM {base}
WORKDIR /workspace
{apt}{deps}{copy_data}"""

APT_LAYER = ("RUN apt-get update && apt-get install -y --no-install-recommends {pkgs} \\\n"
             "    && rm -rf /var/lib/apt/lists/*\n")

TASK_TOML = '''# Refer to https://harborframework.com/docs/task-format for more details.
schema_version = "1.0"

[task]
name = "{org}/{name}"
version = "1.0.0"
description = "{desc}"

[metadata]
benchmark = "{slug}"
instance = {idx}

[verifier]
timeout_sec = {verifier_timeout}
network_mode = "{verifier_net}"
{verifier_extra}
[agent]
timeout_sec = 900.0
network_mode = "{network}"
{agent_hosts}

[environment]
build_timeout_sec = 600.0
network_mode = "public"
cpus = 1
memory_mb = 2048
'''


def absent_scorer_modules(bdir):
    """Scorer modules that evaluator.py needs and the benchmark folder does not have, as file names.

    Two ways of needing one are recognised, the same two that local_modules() follows: an import
    of a module whose name starts with an underscore (evaluator_deps() reports it as a pip name
    because the file is not there), and a string constant naming such a file in a module that is
    vendored (a scorer loaded by path). Names with two leading underscores are not scorer files.
    """
    absent = [d + ".py" for d in evaluator_deps(f"{bdir}/evaluator.py") if d.startswith("_")]
    for dep in local_modules(bdir):
        try:
            tree = ast.parse(open(f"{bdir}/{dep}", encoding="utf-8").read())
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                v = node.value.strip()
                if v.startswith("_") and not v.startswith("__") and v.endswith(".py") \
                        and "/" not in v and v not in absent and not os.path.exists(f"{bdir}/{v}"):
                    absent.append(v)
    return absent


def policy_path(slug, bdir):
    """Where this benchmark's run_policy.json is read from: the benchmark folder.

    A policy decides what gets run, over what set, against whose number, so there is exactly one
    copy of it and it is under version control.
    """
    return f"{bdir}/run_policy.json"



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    # Default None, not a number: run_policy.emit_n says how many instances this
    # benchmark needs, and a hardcoded default silently emits a slice of anything
    # bigger. eval_n is NOT that number -- it records what the reference system evaluated.
    ap.add_argument("--n", type=int, default=None,
                    help="instances to emit (default: run_policy.emit_n, else 20)")
    ap.add_argument("--out", default=None,
                    help="output folder (default: $COMPARE_WORK/tasks/<slug>)")
    # The organization prefix of the task name. It is part of task.toml and therefore of the task
    # digest; the default is the prefix of the tasks behind the paper's numbers.
    ap.add_argument("--org", default="stanford")
    ap.add_argument("--network", default=None,
                    choices=["public", "no-network", "allowlist"],
                    help="override the task's network_mode; default matches the baseline")
    ap.add_argument("--no-manifest", action="store_true",
                    help="do not register the emitted tasks in the sibling dataset.toml")
    ap.add_argument("--only", default=None,
                    help="comma-separated instance indices; overrides --n")
    # A DECLARED VARIANT, not a way around the policy file. The prompt sentence, `network_mode` and
    # the agent's web-search switch all come from ONE field (see NETWORK_SENTENCE above), and that
    # must stay true for a variant too: a run that opens the container without telling the agent
    # is a closed run. So the override replaces the field itself and is echoed on stdout, rather
    # than being patched into the instruction text afterwards. It serves an open-web variant of a
    # benchmark whose official setting is closed: the policy keeps the official value and the
    # variant is a separate, labelled emission.
    ap.add_argument("--web-mode", default=None,
                    choices=["none", "corpus_retrieval", "open_web"],
                    help="override run_policy.web_mode for THIS emission only (declared variant)")
    # A CORPUS THAT ARRIVES BY MOUNT, NOT BY COPY. The staging sentence is generated from whether
    # `environment/data/` exists, which is right for data the emitter copies and WRONG for a corpus
    # bind-mounted at run time: the agent would be told nothing is staged while the corpus sits at
    # a path it never learns. Pair this with `run_stages.py --mount-ro <host>:<this path>`.
    ap.add_argument("--corpus-mount", default=None, metavar="CONTAINER_PATH",
                    help="tell the agent a read-only corpus is mounted at CONTAINER_PATH "
                         "(paired with run_stages.py --mount-ro)")
    # TWO FORMS OF THE PROMPT. v2 strips hand-written network sentences from the instance's
    # `instructions` and adds the generated staging + network paragraph after them. v1 writes the
    # `instructions` as the generator wrote them and adds no paragraph, so what the prompt says
    # about staged files and the network is whatever the generator says. Nothing else differs
    # between the two: sections, answer block, task.toml and image are the same.
    ap.add_argument("--prompt-form", default="v2", choices=["v1", "v2"],
                    help="v2 (default): strip hand-written network sentences and add the generated "
                         "staging + network paragraph; v1: neither")
    a = ap.parse_args()
    if a.prompt_form == "v1" and a.corpus_mount:
        ap.error("--corpus-mount adds its sentence to the generated paragraph, which "
                 "--prompt-form v1 does not write")
    if a.out is None:
        a.out = str(paths.TASKS / a.slug)

    bdir = str(paths.benchmark_dir(a.slug))
    cmp_dir = str(paths.INSTANCES / a.slug / "_cmp")
    pol = json.load(open(policy_path(a.slug, bdir)))
    # A scorer file that is not in the benchmark folder (the folder's README says which files the
    # repository does not include, and where they come from) cannot be vendored into the task, and
    # the import scan below would take its module name for a PyPI package. Such a name starts with
    # an underscore, which no installable distribution does, so the image could never build.
    # Refuse before writing anything, instead of emitting tasks that cannot be built or graded.
    if not os.path.exists(f"{bdir}/evaluator.py"):
        raise SystemExit(f"[emit] {bdir}/evaluator.py does not exist, so the tasks would have no "
                         f"scorer. See the README of benchmarks/{a.slug}.")
    absent = absent_scorer_modules(bdir)
    if absent:
        raise SystemExit(f"[emit] the scorer needs {', '.join(absent)}, which is not in {bdir}. "
                         f"Put the scorer file(s) there first; see the README of benchmarks/{a.slug}.")
    # `web_mode` is the benchmark's own rule about what the agent may reach. Harbor takes it at
    # the task level.
    #
    # The translation is NOT the obvious one. `no-network` cuts the agent's model too: the model
    # is on the network, and a sealed container makes the agent fail with
    # `stream disconnected ... error sending request for url`, not merely lose its search tool.
    # What "no web" means is "reach your model and nothing else", and that is an ALLOWLIST.
    #
    #   none              allowlist: the model endpoint, nothing else
    #   corpus_retrieval  the same. A corpus travels WITH the task; if it is not in the task, the
    #                     task is incomplete, and an open network turns that into a web search
    #                     instead of a failure.
    #   open_web          public -- the system this is compared against used the open web, so
    #                     this may too, or the comparison is rigged.
    #
    # The endpoint host is the runner's, not the task's, so the task declares the POLICY and the
    # host arrives at run time with `--allow-agent-host`. The agent also has to be INSTALLED before
    # it is sealed in, so `[environment]` stays public for setup and `[agent]` is the policy for
    # the agent's own turn.
    mode = pol.get("web_mode")
    if a.web_mode and a.web_mode != mode:
        print(f"[emit] WEB-MODE OVERRIDE: run_policy says {mode!r}; this emission declares "
              f"{a.web_mode!r}. The prompt sentence and network_mode both follow the override.")
        mode = a.web_mode
    network = a.network or ("public" if mode == "open_web" else "allowlist")

    every = sorted(int(d.split("_")[-1]) for d in os.listdir(f"{cmp_dir}/variables")
                   if d.startswith("instance_"))
    if a.only:
        idxs = [int(x) for x in a.only.split(",")]
    else:
        n = a.n if a.n is not None else (pol.get("emit_n") or 20)
        idxs = every[:n]
        _warn_if_prefix_splits_an_arm(cmp_dir, every, idxs, pol)

    os.makedirs(a.out, exist_ok=True)
    made, refused = 0, 0
    for idx in idxs:
        instdir = f"{cmp_dir}/variables/instance_{idx}"
        if not os.path.exists(f"{instdir}/instance_result.json"):
            print(f"  instance_{idx}: no gold, skipped"); continue
        v = load_vars(instdir)
        gold = json.load(open(f"{instdir}/instance_result.json"))
        sigp = f"{cmp_dir}/task_signatures/task_signature_instance_{idx}.json"
        sig = json.load(open(sigp)) if os.path.exists(sigp) else {}
        outs = [o.get("name") for o in ((sig.get("spec") or {}).get("output") or [])] or ["answer"]

        name = f"{a.slug}-{idx:05d}"
        t = f"{a.out}/{name}"
        shutil.rmtree(t, ignore_errors=True)
        for sub in ("environment", "tests", "solution"):
            os.makedirs(f"{t}/{sub}", exist_ok=True)

        # STAGE THE INSTANCE'S DATA BEFORE THE POINTER CHECK BELOW.
        # A generator that hands the agent a file puts it at <instance>/data/, and this stages it
        # under environment/.
        # STAGING IS NOT DELIVERY: once environment/Dockerfile exists the directory is build
        # context and only a COPY puts anything in the image. The DOCKERFILE template emits that
        # COPY, and check_delivery.py proves it per benchmark.
        # symlinks=False dereferences, so a generator may symlink a large corpus that is shared by
        # every instance of a domain instead of writing one copy per instance.
        src_data = f"{instdir}/data"
        if os.path.isdir(src_data):
            shutil.copytree(src_data, f"{t}/environment/data", dirs_exist_ok=True, symlinks=False)

        body = instruction(v, {"output_names": outs}, pol.get("prompt_order"),
                           network_sentence(mode, pol.get("tool_hosts")),
                           (f"A read-only copy of this benchmark's official data resources is "
                            f"mounted at `{a.corpus_mount}`; it is large, so list it before reading "
                            f"and open only what the question needs."
                            if a.corpus_mount else
                            staging_sentence(os.path.isdir(f"{t}/environment/data"))),
                           pol.get("answer_format_note")) if a.prompt_form == "v2" else \
            instruction(v, {"output_names": outs}, pol.get("prompt_order"),
                        None, None, pol.get("answer_format_note"))
        # A prompt with no task in it is not a hard task, it is an unanswerable one -- and it
        # runs, scores, and produces a mean reward like any other. Refuse instead: an absent
        # benchmark is a known gap, a silently unanswerable one is a wrong number.
        # A variable whose whole value is a relative path is a POINTER to data, not the data. If
        # that path is not staged into the task, the prompt tells the agent to read a file the
        # container does not have. That is not a hard task either.
        import re as _re
        ptrs = [k for k, val in v.items()
                if isinstance(val, str) and "\n" not in val and len(val) < 200
                and _re.fullmatch(r"[\w./-]+\.\w{1,5}", val.strip())
                and not os.path.exists(f"{t}/environment/{val.strip()}")]
        if ptrs:
            print(f"  {name}: REFUSED -- variable(s) {', '.join(ptrs)} name a file that is not "
                  f"staged into the task, so the prompt points the agent at data it cannot read.",
                  file=sys.stderr)
            shutil.rmtree(t, ignore_errors=True)
            refused += 1
            continue
        if not [k for k in v if k not in ("instance_index", "instance_id", "instance",
                                          "answer_format")]:
            print(f"  {name}: REFUSED -- every variable was dropped, so the prompt would contain "
                  f"no task at all. See the VARIABLE DROPPED lines above.", file=sys.stderr)
            shutil.rmtree(t, ignore_errors=True)
            refused += 1
            continue
        open(f"{t}/instruction.md", "w").write(body)
        deps = evaluator_deps(f"{bdir}/evaluator.py") if os.path.exists(f"{bdir}/evaluator.py") else []
        # Packages the AGENT needs, distinct from the ones the GRADER needs. They must be baked in
        # at BUILD time: `[environment] network_mode = "public"` during build, but the agent phase
        # runs under the allowlist with only the model endpoint reachable, so apt and PyPI are
        # unreachable by the time the agent runs. Without a solver in the image, for example, an
        # agent on an optimization benchmark spends its budget failing to install one.
        env_pip, env_apt, verifier_timeout, env_net = [], [], 300.0, False
        gs = f"{bdir}/generator_summary.json"
        if os.path.exists(gs):
            try:
                _gs = json.load(open(gs))
                env_pip = list(_gs.get("environment_pip") or [])
                env_apt = list(_gs.get("environment_apt") or [])
                # A grader that needs more than the 300 s that suits an exact-match check; a
                # timeout kill is scored as a miss, silently.
                verifier_timeout = _gs.get("verifier_timeout_sec") or 300.0
                # A grader that reaches an external verification service, without importing an LLM
                # client that would reveal it.
                env_net = bool(_gs.get("verifier_needs_network"))
            except Exception:
                env_pip, env_apt, verifier_timeout, env_net = [], [], 300.0, False
        all_pip = sorted(set(deps) | set(env_pip))
        staged_data = os.path.isdir(f"{t}/environment/data")
        apt = APT_LAYER.format(pkgs=" ".join(env_apt)) if env_apt else ""
        open(f"{t}/environment/Dockerfile", "w").write(DOCKERFILE.format(
            base=BASE_IMAGE, apt=apt,
            deps=(f"RUN pip install --no-cache-dir --quiet {' '.join(all_pip)}\n" if all_pip else ""),
            copy_data=("COPY data /workspace/data\n" if staged_data else "")))
        open(f"{t}/tests/gold.json", "w").write(json.dumps(gold, ensure_ascii=False))
        open(f"{t}/tests/meta.json", "w").write(json.dumps({"instance": idx, "benchmark": a.slug}))
        open(f"{t}/tests/check.py", "w").write(CHECK_PY)
        # The evaluator, and whatever it imports from the benchmark directory. Vendored per task
        # so the container is self-contained: a task that needs a checkout of this repository to
        # be scored is not a task anyone else can run.
        for dep in local_modules(bdir):
            src = f"{bdir}/{dep}"
            if os.path.exists(src):
                shutil.copy(src, f"{t}/tests/{dep}")
        open(f"{t}/tests/test.sh", "w").write(TEST_SH)
        oracle = oracle_answer(outs, gold)
        open(f"{t}/solution/solve.sh", "w").write(
            "#!/bin/bash\nmkdir -p /workspace\ncat > /workspace/answer.json <<'JSON'\n"
            + json.dumps(oracle, ensure_ascii=False) + "\nJSON\n"
            if oracle is not None else
            "#!/bin/bash\n# No oracle: this benchmark's FINAL fields cannot be derived from the\n"
            "# stored gold without benchmark-specific glue. A wrong oracle scoring 0 reads as a\n"
            "# broken task, which is worse than saying there isn't one.\n"
            "echo 'no oracle for this task' >&2\nexit 1\n")
        # Whether the VERIFIER needs the network. It is inferred from the evaluator's imports,
        # which catches a grader that calls an LLM, and it can be declared outright
        # (`verifier_needs_network` in generator_summary.json) for a grader that calls an external
        # verification service over plain HTTP and has no LLM client to give it away. A grader
        # that cannot reach what it grades with writes a well-formed 0.0, which is
        # indistinguishable from a wrong answer. The agent phase's policy is a separate question
        # and is not relaxed by this.
        judge = any(d in ("openai", "anthropic", "litellm", "google", "httpx", "requests")
                    for d in deps) or bool(env_net)
        # Network yes; credentials NO. `task.toml` does not expand `$VAR`, so writing
        # `OPENAI_API_KEY = "$OPENAI_API_KEY"` would put the literal text into the container and
        # the judge would fail with a connection error that looks like a network problem. Keys
        # are passed at run time with `--ve`, which also keeps a task file free of anything
        # shaped like a secret.
        vx = ('# LLM-judge evaluator: run with\n'
              '#   --ve OPENAI_API_KEY=... --ve OPENAI_BASE_URL=...\n') if judge else ""
        # An allowlist with no hosts blocks everything, including the model. The runner adds its
        # own endpoint with `--allow-agent-host`; these are the hosts the TASK knows it needs.
        hosts = ('allowed_hosts = []\n'
                 '# The model endpoint is added at run time:\n'
                 '#   harbor run ... --allow-agent-host <your endpoint host>\n') \
                if network == "allowlist" else ""
        open(f"{t}/task.toml", "w").write(TASK_TOML.format(
            org=a.org, name=name, slug=a.slug, idx=idx, network=network,
            agent_hosts=hosts, verifier_net="public" if judge else network,
            verifier_timeout=float(verifier_timeout),
            verifier_extra=vx, desc=f"{a.slug} instance {idx}"))
        for f in (f"{t}/tests/test.sh", f"{t}/solution/solve.sh"):
            os.chmod(f, 0o755)
        made += 1

    if refused:
        print(f"\n!! {refused} task(s) REFUSED: their variables could not be loaded, so the prompt "
              f"would have carried no task. They are not on disk and must not be counted as a gap "
              f"in the agent's ability.", file=sys.stderr)
    print(f"{made} task(s) written to {a.out}  (network_mode={network}, "
          f"web_mode={pol.get('web_mode')})")
    if not a.no_manifest:
        register_in_manifest(a.out, made)


if __name__ == "__main__":
    main()
