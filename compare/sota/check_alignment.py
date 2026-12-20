#!/usr/bin/env python3
"""Report what is and is not held equal between each purpose-built (SOTA) agent and the coding agent.

A comparison is fair to the extent that someone can check it. This reads the `alignment.json` and
`comparator_spec.json` of an agent recipe (sota_agents/<id>/) and prints the variables one by one,
so the answer to "how do you know the two sides are comparable" is a table and a command rather
than a paragraph. The two documents are optional parts of a recipe; schema/ holds their schemas.

Three things it refuses to let pass quietly:

  * A variable that is absent from `alignment.json` is reported UNDECLARED, not assumed aligned.
    Most unfair comparisons are unfair by omission.
  * A `differs` without `is_method_boundary` is an unpaid debt: an environmental difference nobody
    decided to accept. Those are listed separately and are what the exit code keys on.
  * A `differs` WITH `is_method_boundary` is fine and is meant to exist: an agent's own embedding
    model or evolved population is the thing being measured. It is still printed, because it has
    to reach the write-up.

    python compare/sota/check_alignment.py                # every recipe that has a comparator_spec.json
    python compare/sota/check_alignment.py <agent id>     # one
    python compare/sota/check_alignment.py --json out.json

The recipes of this repository do not include the two documents, so without them the first form
reports that it found none (exit 1); tests/metering/test_check_alignment.py shows their shape.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compare import paths  # noqa: E402

HERE = paths.SOTA_AGENTS          # one folder per agent recipe

REQUIRED_VARIABLES = [
    "benchmark_instances", "answer_key", "grader", "backbone_model", "reasoning_effort",
    "sampling", "execution_environment", "network_policy", "tool_surface", "compute_budget",
]
OK_STATUS = {"identical", "equivalent", "not_applicable"}
MARK = {"identical": "=", "equivalent": "~", "differs": "!", "not_applicable": "-", "undeclared": "?"}


def load(cid: str) -> tuple[dict, dict]:
    d = HERE / cid
    spec = json.loads((d / "comparator_spec.json").read_text(encoding="utf-8"))
    align = json.loads((d / "alignment.json").read_text(encoding="utf-8"))
    return spec, align


def schema_problems(doc: dict, which: str):
    """Validate one document against its JSON Schema, or say why validation could not run.

    A schema that is never run enforces nothing: a document could omit every required field and
    still print "comparable on its protocol class". Silence on a failed validation would be the
    same defect twice (an unvalidated document reported as valid), so a missing schema or a
    missing library is itself a problem, not a pass.
    """
    path = pathlib.Path(__file__).parent / "schema" / f"{which}.schema.json"
    if not path.is_file():
        yield f"SCHEMA MISSING: {path.name} is absent, so {which} was NOT validated"
        return
    try:
        import jsonschema
    except ImportError:
        yield (f"NOT VALIDATED: jsonschema is not installed, so {which} was not checked against "
               f"{path.name}. That is a fact about this machine, not about the document.")
        return
    try:
        schema = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        yield f"SCHEMA UNREADABLE: {path.name} ({type(e).__name__}: {e})"
        return
    for err in sorted(jsonschema.Draft202012Validator(schema).iter_errors(doc),
                      key=lambda e: list(e.path)):
        where = "/".join(str(x) for x in err.path) or "(root)"
        yield f"{which} schema: {where}: {err.message[:160]}"


def audit(cid: str) -> dict:
    spec, align = load(cid)
    variables = align.get("variables") or {}
    rows, debts, boundaries, undeclared = [], [], [], []

    for name in REQUIRED_VARIABLES:
        v = variables.get(name)
        if v is None:
            rows.append((name, "undeclared", "", False))
            undeclared.append(name)
            continue
        status = v.get("status", "undeclared")
        boundary = bool(v.get("is_method_boundary"))
        rows.append((name, status, v.get("detail", ""), boundary))
        if status == "differs":
            (boundaries if boundary else debts).append((name, v.get("reason", "no reason given")))

    extra = [k for k in variables if k not in REQUIRED_VARIABLES]
    for name in extra:
        v = variables[name]
        rows.append((name, v.get("status", "undeclared"), v.get("detail", ""),
                     bool(v.get("is_method_boundary"))))

    # The schema itself, first. A check that does not gate manufactures confidence, so schema
    # errors count as problems and decide the exit code.
    problems = list(schema_problems(spec, "comparator_spec"))
    problems += list(schema_problems(align, "alignment"))

    # Cross-checks that the schema cannot express.
    if spec.get("integration_class") == "D" and not (spec.get("requires") or {}).get("fitting_phase"):
        problems.append("integration_class D but requires.fitting_phase is absent -- a method that "
                        "fits on benchmark data must declare which data")
    fp = (spec.get("requires") or {}).get("fitting_phase") or {}
    if fp and fp.get("leaks_into_eval"):
        problems.append("fitting phase overlaps the scored split -- the number is not a "
                        "held-out result")
    if spec.get("protocol_class") == "P3" and spec.get("repo"):
        problems.append("protocol_class P3 (not reproducible) but a repo is given -- reclassify or "
                        "drop the repo")
    bk = spec.get("backbone") or {}
    if bk.get("used_here") and bk.get("used_here") != bk.get("published") and not bk.get("swappable"):
        problems.append(f"backbone was changed to {bk['used_here']} but swappable=false")

    return {"id": cid, "spec": spec, "rows": rows, "debts": debts,
            "boundaries": boundaries, "undeclared": undeclared, "problems": problems}


def render(a: dict) -> None:
    s = a["spec"]
    print(f"\n{'='*84}")
    print(f"{a['id']}  ->  {s.get('benchmark')}   [class {s.get('integration_class')}"
          f" / {s.get('protocol_class')}]")
    pub = s.get("published") or {}
    print(f"  published: {pub.get('score')} {pub.get('metric','')} on {pub.get('eval_set','?')[:60]}")
    bk = s.get("backbone") or {}
    print(f"  backbone : {bk.get('published')} -> {bk.get('used_here') or '(unchanged)'}"
          f"   swappable={bk.get('swappable')}")
    print(f"{'='*84}")
    for name, status, detail, boundary in a["rows"]:
        tag = " [method boundary]" if boundary else ""
        print(f"  {MARK.get(status,'?')} {name:<24} {status:<15}{tag}")
        if detail:
            print(f"      {detail[:92]}")

    if a["boundaries"]:
        print(f"\n  METHOD BOUNDARIES ({len(a['boundaries'])}) -- intended differences, must reach the write-up:")
        for n, r in a["boundaries"]:
            print(f"    - {n}: {r[:88]}")
    if a["undeclared"]:
        print(f"\n  UNDECLARED ({len(a['undeclared'])}) -- not checked, so not aligned:")
        print(f"    {', '.join(a['undeclared'])}")
    if a["debts"]:
        print(f"\n  UNALIGNED ({len(a['debts'])}) -- environmental differences nobody decided to accept:")
        for n, r in a["debts"]:
            print(f"    - {n}: {r[:88]}")
    if a["problems"]:
        print(f"\n  SPEC PROBLEMS ({len(a['problems'])}):")
        for p in a["problems"]:
            print(f"    - {p}")

    clean = not (a["debts"] or a["undeclared"] or a["problems"])
    verdict = ("comparable on its protocol class" if clean
               else "NOT ready to compare -- resolve the items above")
    print(f"\n  => {verdict}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("comparators", nargs="*", help="agent ids; default: all with a comparator_spec.json")
    ap.add_argument("--json", dest="json_out", default=None)
    a = ap.parse_args(argv[1:])

    ids = a.comparators or sorted(
        p.parent.name for p in HERE.glob("*/comparator_spec.json")
    )
    if not ids:
        print("no agent recipe with a comparator_spec.json found", file=sys.stderr)
        return 1

    audits, bad = [], 0
    for cid in ids:
        try:
            au = audit(cid)
        except Exception as exc:  # noqa: BLE001
            print(f"\n  {cid}: could not audit -- {type(exc).__name__}: {exc}", file=sys.stderr)
            bad += 1
            continue
        render(au)
        audits.append(au)
        if au["debts"] or au["undeclared"] or au["problems"]:
            bad += 1

    print(f"\n{'='*84}\n{len(audits)} agent(s); {bad} with unresolved items")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(
            [{k: v for k, v in x.items() if k != "spec"} for x in audits],
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {a.json_out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
