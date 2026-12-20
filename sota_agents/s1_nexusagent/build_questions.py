#!/usr/bin/env python3
"""Emit the JSONL question file for the S1-NexusAgent batch runner, from a benchmark's own definition.

The purpose-built agent must be asked THE SAME QUESTION the coding agent is asked, so this does not compose
a prompt of its own. It drives the benchmark's real emit path:

    generator.generate_instance(i, root)   ->  variables/instance_<i>/inputs.py  (+ instance_result.json)
    emit_tasks.load_vars(instdir)          ->  the variables, as the generator wrote them
    emit_tasks.instruction(v, sig, order, net_sentence, staging_sentence)
                                           ->  the prompt body, byte-for-byte what the Harbor task carries

    python build_questions.py chembench --only 0,1,2 --out chembench.jsonl

## Why it goes through the emit path

The question text arrives under different keys in different benchmark folders (`question`, `prompt`,
`problem`, `query`, `task`, or none of those), and the instruction helper takes different arguments in
different folders. A builder that guesses those keys works on the benchmark it was written against.
Composing the pieces by hand can also put a generator's hand-written "there is no network" directly above
the policy's sentence granting tool hosts; `emit_tasks.instruction` strips that. Going through the
pipeline removes the whole class of mistake.

## The one deliberate difference, recorded as a deviation

The coding agent answers through a typed task signature, so its prompt names the output fields. An agent
driven through its own entry point has no such field and returns free text. By default the builder
appends a final-line `ANSWER: <...>` instruction naming the signature's own answer field
(`--no-answer-contract` leaves it out).
Nothing else about the prompt changes.

## Network

`emit_tasks.network_sentence(web_mode, tool_hosts)` writes the same sentence the coding agent gets, from
the same run policy.

## A task set of another setting

`--instructions-from <tasks dir>` takes each question's body from `<tasks dir>/<slug>-<NNNNN>/instruction.md`,
the prompt of an emitted coding-agent task, instead of rebuilding it. Biomni-Eval1 runs in the benchmark's
official setting (the E1 data lake and open web access), whose prompts are those of the task set that
`benchmarks/biomni_eval1/tools/make_datalake_tasks.py` writes; `run.sh` passes that folder. A missing
instruction file is an error, never a fallback to the rebuilt prompt.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from compare import paths  # noqa: E402

SPECS = paths.BENCHMARKS


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ANSWER_CONTRACT = (
    "\n\nReason as much as you need to. End your reply with a single final line of the form "
    "`ANSWER: <{field}>` containing the answer alone, in the form required above."
)


def resolve_answer_field(spec_root: Path, output_names: list[str], override: str | None) -> str:
    """Which output field the ANSWER: line must carry: established, or refused.

    NOT the first output name. That is right for most benchmarks and wrong for at least one:
    financemath's signature is `python_solution, answer`, so "first" would tell the agent to
    put its Python source on the ANSWER line and the scorer would read that as the answer.

    The evaluator's own `ANSWER_KEYS` is the authority where it has one. Where it
    does not, this REFUSES and asks for `--answer-field`, printing the choices. A builder that
    guesses here is worse than one that stops.
    """
    if override:
        if override not in output_names:
            raise SystemExit(f"--answer-field {override!r} is not one of {output_names}")
        return override

    ev = spec_root / "evaluator.py"
    if ev.is_file():
        m = re.search(r"^ANSWER_KEYS\s*=\s*\(([^)]*)\)", ev.read_text(), re.M)
        if m:
            keys = re.findall(r'"([^"]+)"', m.group(1))
            for k in keys:
                if k in output_names:
                    return k

    if len(output_names) == 1:
        return output_names[0]

    raise SystemExit(
        f"cannot establish which output field is the answer for this spec.\n"
        f"  signature outputs: {output_names}\n"
        f"  evaluator.py has no ANSWER_KEYS naming one of them.\n"
        f"  Pass --answer-field <name>, or --no-answer-contract if the output is not a "
        f"single line (a file path, generated code, a ranked list)."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--n", type=int, default=None, help="default: run_policy.emit_n")
    ap.add_argument("--only", default=None, help="comma-separated instance indices")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--work", default=None,
                    help="where generate_instance writes (default: a temp dir, removed after)")
    ap.add_argument("--no-answer-contract", dest="answer_contract",
                    action="store_false", default=True,
                    help="omit the final-line ANSWER: instruction")
    ap.add_argument("--instructions-from", default=None, type=Path,
                    help="take each question's body from <dir>/<slug>-<NNNNN>/instruction.md of an emitted task set")
    ap.add_argument("--answer-field", default=None,
                    help="which signature output the ANSWER: line carries; required when the "
                         "evaluator names no ANSWER_KEYS and the signature has more than one output")
    args = ap.parse_args()

    root = SPECS / args.slug
    if not root.is_dir():
        raise SystemExit(f"no spec at {root}")
    policy = json.loads((root / "run_policy.json").read_text())

    from compare.harness.emit_tasks import instruction, load_vars, network_sentence, staging_sentence  # noqa: E402

    # The spec dir goes on sys.path and the adapter registers under its BARE name: generator.py
    # does `from dataset_adapter import ...`, and a uniquely-suffixed module name would be imported
    # a second time, each copy downloading and caching the corpus again.
    sys.path.insert(0, str(root))
    _load(root / "dataset_adapter.py", "dataset_adapter")
    generator = _load(root / "generator.py", f"{args.slug}_generator")

    if args.only:
        indices = [int(x) for x in args.only.split(",") if x.strip()]
    else:
        n = args.n if args.n is not None else policy.get("emit_n", 20)
        indices = list(range(n))

    net = network_sentence(policy.get("web_mode"), policy.get("tool_hosts"))
    work = Path(args.work) if args.work else Path(tempfile.mkdtemp(prefix=f"{args.slug}_bq_"))
    written, skipped = 0, []
    try:
        with args.out.open("w", encoding="utf-8") as fh:
            for i in indices:
                generator.generate_instance(i, work)
                instdir = work / "variables" / f"instance_{i}"
                gold_path = instdir / "instance_result.json"
                if not gold_path.is_file():
                    skipped.append(i)          # no gold -> nothing to score against
                    continue
                v = load_vars(str(instdir))
                gold = json.loads(gold_path.read_text())

                sigp = work / "task_signatures" / f"task_signature_instance_{i}.json"
                sig = json.loads(sigp.read_text()) if sigp.is_file() else {}
                outs = [o.get("name") for o in
                        ((sig.get("spec") or {}).get("output") or [])] or ["answer"]

                # staging_sentence(False): an agent driven through its own entry point has no Harbor
                # container, so nothing is staged under environment/. A benchmark that DOES stage a
                # corpus needs its own handling before it can be run this way -- it is not covered
                # by pointing this at it, and the emitted prompt would name a path that does not
                # exist on the agent's side.
                staged = (work / "variables" / f"instance_{i}" / "data").is_dir()
                body = instruction(v, {"output_names": outs}, policy.get("prompt_order"),
                                   net, staging_sentence(False))
                if staged:
                    skipped.append(i)
                    continue
                if args.instructions_from is not None:
                    ipath = args.instructions_from / f"{args.slug}-{i:05d}" / "instruction.md"
                    if not ipath.is_file():
                        raise SystemExit(f"--instructions-from: no {ipath}")
                    body = ipath.read_text(encoding="utf-8").strip()

                if args.answer_contract:
                    field = resolve_answer_field(root, outs, args.answer_field)
                    body += ANSWER_CONTRACT.format(field=field)
                    answer_field = field
                else:
                    answer_field = None

                fh.write(json.dumps({
                    "id": str(i),
                    "question": body,
                    "gold": gold.get("expected", gold.get("answer")),
                    "instance_result": gold,
                    "output_names": outs,
                    "answer_field": answer_field,
                }, ensure_ascii=False) + "\n")
                written += 1
    finally:
        if not args.work:
            shutil.rmtree(work, ignore_errors=True)

    print(f"{written} question(s) -> {args.out}")
    print(f"  web_mode={policy.get('web_mode')}  tool_hosts={len(policy.get('tool_hosts') or [])}")
    if skipped:
        print(f"  SKIPPED {len(skipped)}: {skipped[:10]}{'...' if len(skipped) > 10 else ''}")
        print("  (no gold, or the instance stages a corpus this path cannot deliver)")
    return 0 if written else 2


if __name__ == "__main__":
    raise SystemExit(main())
