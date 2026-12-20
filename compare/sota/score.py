"""Score a run of a purpose-built (SOTA) agent with the recipe's own scorer.

    python -m compare sota score <agent> <benchmark> --run <run folder | run name> [--out <scores.jsonl>]
                                 [--metered] [--python <interpreter>] [-- <arguments of the recipe's score.py>]

This command only dispatches: it starts ``sota_agents/<agent>/score.py --benchmark <slug> --run
<dir> --out <file>`` with the locations and model names of the comparison system in its
environment, and afterwards checks that the file it wrote has the shape the contract gives
``scores.jsonl`` (``sota_agents/README.md``). The scoring rules are the recipe's and the
benchmark's; nothing is computed here.

``--metered`` runs the scorer behind the usage meter and the egress proxy
(``compare/metering/probe.sh``, run name ``<name of the run>.score``), for scorers that call a
judge model: the calls are then counted and logged like the agent's.

Exit status: the scorer's, or 2 usage | 6 the scorer exited 0 but ``scores.jsonl`` is missing or
does not follow the contract.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from compare import paths
from compare.sota import recipe as recipe_mod
from compare.sota import run as run_mod
from compare.sota import setup as setup_mod

USAGE, BAD_SCORES = 2, 6
# Other file names under which a recipe's scorer may write its aggregate (the contract's name is
# <scores>.aggregate.json); the first one found is reported.
_LEGACY_AGGREGATES = ("{stem}_aggregate.json", "aggregate.json", "sample_aggregate.json")


def scores_problems(path: Path, limit: int = 5) -> tuple[int, list[str]]:
    """(number of lines, contract violations) of a scores.jsonl."""
    found: list[str] = []
    if not path.is_file():
        return 0, [f"{path} was not written"]
    seen = set()
    n = 0
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            try:
                row = json.loads(line)
            except ValueError:
                found.append(f"line {n}: not a JSON object")
                continue
            if not isinstance(row, dict):
                found.append(f"line {n}: not a JSON object")
                continue
            ident = row.get("id")
            if isinstance(ident, bool) or not isinstance(ident, int):
                found.append(f"line {n}: `id` must be the instance index (an integer), is {ident!r}")
            elif ident in seen:
                found.append(f"line {n}: id {ident} appears twice")
            seen.add(ident)
            if "score" not in row or not (row["score"] is None or
                                          (isinstance(row["score"], (int, float)) and not isinstance(row["score"], bool))):
                found.append(f"line {n}: `score` must be a number or null")
            if "correct" not in row or not (row["correct"] is None or isinstance(row["correct"], bool)):
                found.append(f"line {n}: `correct` must be true, false or null")
            if "answer" not in row:
                found.append(f"line {n}: `answer` is missing")
    if len(found) > limit:
        found = found[:limit] + [f"... and {len(found) - limit} more"]
    return n, found


def find_aggregate(out: Path) -> tuple[Path | None, bool]:
    """(the aggregate file beside ``out``, whether it has the contract's name)."""
    wanted = out.with_suffix(".aggregate.json")
    if wanted.is_file():
        return wanted, True
    for pattern in _LEGACY_AGGREGATES:
        candidate = out.parent / pattern.format(stem=out.stem)
        if candidate.is_file():
            return candidate, False
    return None, False


def build_parser(prog: str = "python -m compare sota score") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=prog, description="Score a run with the recipe's score.py.")
    ap.add_argument("agent")
    ap.add_argument("benchmark")
    ap.add_argument("--run", required=True,
                    help="the run folder, or a run name under $COMPARE_WORK/runs/<benchmark>/")
    ap.add_argument("--out", type=Path, default=None, help="scores.jsonl to write (default: <run folder>/scores.jsonl)")
    ap.add_argument("--metered", action="store_true",
                    help="run the scorer behind the usage meter and the egress proxy (scorers that call a judge model)")
    ap.add_argument("--python", default=sys.executable, help="interpreter for score.py (default: this one)")
    ap.add_argument("--agent-dir", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the command and start nothing")
    ap.add_argument("--recipes-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return ap


def split_extra(argv: list[str]) -> tuple[list[str], list[str]]:
    """(arguments of this command, arguments after `--` for the recipe's score.py)."""
    if "--" in argv:
        cut = argv.index("--")
        return argv[:cut], argv[cut + 1:]
    return list(argv), []


def main(argv: list[str] | None = None) -> int:
    own, extra = split_extra(list(sys.argv[1:] if argv is None else argv))
    args = build_parser().parse_args(own)
    try:
        rec = recipe_mod.load(args.agent, args.recipes_dir, strict=False)
        rec.require_benchmark(args.benchmark)
    except recipe_mod.RecipeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return USAGE
    script = rec.script("score")
    if script is None or not script.is_file():
        print(f"error: {rec.id} has no scorer ({script})", file=sys.stderr)
        return USAGE
    run_dir = Path(args.run).expanduser()
    if not run_dir.is_dir() and (paths.RUNS / args.benchmark / args.run).is_dir():
        run_dir = paths.RUNS / args.benchmark / args.run
    run_dir = run_dir.resolve()
    if not run_dir.is_dir() and not args.dry_run:
        print(f"error: no run folder {run_dir}", file=sys.stderr)
        return USAGE
    out = (args.out or run_dir / "scores.jsonl").expanduser().resolve()
    clone = setup_mod.agent_dir(rec, args.agent_dir, args.benchmark)
    env_add = {
        "COMPARE_REPO": str(paths.REPO), "COMPARE_WORK": str(paths.WORK), "COMPARE_AGENTS_DIR": str(paths.AGENTS),
        "BACKBONE_MODEL": paths.BACKBONE_MODEL, "SMALL_MODEL": paths.SMALL_MODEL,
        "AGENT_DIR": str(clone), "AGENT_VENV": str(setup_mod.agent_venv(rec, clone)),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join([str(paths.REPO)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
    }
    policy_file = paths.benchmark_dir(args.benchmark) / "run_policy.json"
    judge = os.environ.get("JUDGE_MODEL")
    if not judge and policy_file.is_file():
        judge = json.loads(policy_file.read_text(encoding="utf-8")).get("judge_model")
    if judge:
        env_add["JUDGE_MODEL"] = str(judge)
    argv_score = [args.python, str(script), "--benchmark", args.benchmark, "--run", str(run_dir), "--out", str(out), *extra]
    if args.metered:
        command = " ".join(shlex.quote(a) for a in argv_score)
        argv_run = ["bash", str(paths.REPO / "compare" / "metering" / "probe.sh"), args.benchmark,
                    f"{run_dir.name}.score", "", command]
    else:
        argv_run = argv_score
    if args.dry_run:
        print("$ " + " ".join(shlex.quote(a) for a in argv_run))
        for key, value in env_add.items():
            print(f"  {key}={run_mod.shown(key, value)}")
        for key in ["OPENAI_BASE_URL", "OPENAI_API_KEY"] if args.metered else []:
            print(f"  {key}={run_mod.shown(key, os.environ.get(key))}  (from the caller's environment)")
        print("dry run: nothing was started")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    status = subprocess.run(argv_run, env={**os.environ, **env_add}, check=False).returncode
    lines, found = scores_problems(out)
    aggregate, conforming = find_aggregate(out)
    print(f"[sota] score.py exit {status}; {out}: {lines} line(s)", flush=True)
    if aggregate is not None:
        print(f"[sota] aggregate: {aggregate}" + ("" if conforming else
              f" (the contract's name is {out.with_suffix('.aggregate.json').name})"))
    for problem in found:
        print(f"[sota] scores.jsonl: {problem}", file=sys.stderr)
    if status != 0:
        return status
    return BAD_SCORES if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
