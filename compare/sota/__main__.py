"""Command line of the generic runner for purpose-built (SOTA) agents.

    python -m compare.sota <command> ...        (mounted by compare/cli.py as `python -m compare sota ...`)

    list                         the recipes, one line each
    show   <agent>               one recipe: what it runs, where, with which services, and what does not conform
    check  [<agent> ...]         static check of the recipes (schema, files, syntax, benchmarks, patches)
    setup  <agent>               clone at the pinned commit, apply the patch series, verify; --check-only changes nothing
    probe  <agent> <benchmark>   run the first instance(s) of the ids file, to measure the cost of one instance
    run    <agent> <benchmark>   prepare, start the metered and proxied environment and the sandbox, run
    score  <agent> <benchmark>   the recipe's scorer on a run folder

`<command> --help` prints the options of a command. compare/sota/README.md has a worked example.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from compare.sota import check as check_mod
from compare.sota import recipe as recipe_mod
from compare.sota import run as run_mod
from compare.sota import score as score_mod
from compare.sota import setup as setup_mod

COMMANDS = ("list", "show", "check", "setup", "probe", "run", "score")


def _list(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m compare sota list", description="List the SOTA agent recipes.")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--recipes-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    rows = []
    for agent_id in recipe_mod.list_ids(args.recipes_dir):
        try:
            rec = recipe_mod.load(agent_id, args.recipes_dir, strict=False)
        except recipe_mod.RecipeError as exc:
            rows.append({"id": agent_id, "error": "; ".join(exc.problems)})
            continue
        rows.append({**rec.summary(), "conforms": not rec.problems})
    if args.json:
        print(json.dumps(rows, indent=1, ensure_ascii=False))
        return 0
    print(f"{'id':15s} {'agent':16s} {'benchmarks':40s} {'sandbox':24s} {'patches':12s} contract")
    for row in rows:
        if "error" in row:
            print(f"{row['id']:15s} cannot be read: {row['error']}")
            continue
        sandbox = row["sandbox"] if isinstance(row["sandbox"], str) else \
            ", ".join(f"{b}: {m}" for b, m in row["sandbox"].items())
        patches = f"{row['patches']}" + ("" if row["patches_included"] or not row["patches"] else " (not included)")
        print(f"{row['id']:15s} {row['name']:16s} {', '.join(row['benchmarks']):40s} {sandbox:24s} {patches:12s} "
              f"{'conforms' if row['conforms'] else 'does not conform (see check)'}")
    return 0


def _show(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m compare sota show", description="Show one SOTA agent recipe.")
    ap.add_argument("agent")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--recipes-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    try:
        rec = recipe_mod.load(args.agent, args.recipes_dir, strict=False)
    except recipe_mod.RecipeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    per_benchmark = {}
    for slug in rec.benchmarks:
        allow, deny = rec.network(slug)
        per_benchmark[slug] = {
            "sandbox": rec.setting("sandbox", slug), "sandbox_entry": rec.setting("sandbox_entry", slug),
            "run_image": rec.setting("run_image", slug), "instance_selection": rec.setting("instance_selection", slug),
            "extra_allow": allow, "deny": deny, "patches": rec.patches_for(slug),
            "reasoning_effort": rec.reasoning_effort(slug), "meter_strip_keys": rec.meter_strip_keys(slug)}
    info = {**rec.summary(), "python": rec.data.get("python"), "lock": rec.data.get("lock"),
            "patch_files": rec.patches, "entry": rec.data.get("entry"), "after_run": rec.after_run,
            "secrets": rec.secrets, "order_dependent": rec.order_dependent, "per_benchmark": per_benchmark,
            "services": rec.data.get("services"), "operating_point": rec.data.get("operating_point"),
            "deviations": rec.data.get("deviations"), "folder": str(rec.dir), "problems": rec.problems}
    if args.json:
        print(json.dumps(info, indent=1, ensure_ascii=False))
        return 0
    print(f"{rec.id}: {rec.name}")
    print(f"  upstream   {info['upstream']} at {info['commit']} (license: {info['license']})")
    print(f"  python     {info['python']}, lock file {info['lock']}")
    print(f"  patches    {len(rec.patches)}" + ("" if rec.patches_included or not rec.patches else
                                                " (not included in the repository)"))
    for name in rec.patches:
        print(f"               {name}")
    print(f"  entry      {info['entry']}" + (f", after_run {rec.after_run}" if rec.after_run else ""))
    print(f"  secrets    {', '.join(rec.secrets)}")
    print(f"  order      {'order-dependent' if rec.order_dependent else 'instances are independent'}")
    for slug, s in per_benchmark.items():
        mode = s["sandbox"] if s["sandbox"] != "sidecar" else f"sidecar entered by {s['sandbox_entry']}"
        print(f"  {slug}: sandbox {mode}; instances {s['instance_selection']}; "
              f"extra hosts {s['extra_allow'] or 'none'}; denied {s['deny'] or 'none'}"
              + (f"; patches {', '.join(s['patches']) or 'none'}" if rec.patches_per_benchmark else "")
              + (f"; meter strips {s['meter_strip_keys']}" if s["meter_strip_keys"] else "")
              + (f"; image {s['run_image']}" if s["run_image"] else ""))
    for service in info["services"] or []:
        if isinstance(service, dict):
            print(f"  service    {service.get('kind')}: {service.get('what')}")
    if rec.problems:
        print("  does not conform to the contract:")
        for problem in rec.problems:
            print(f"    {problem}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point; ``argv`` is the argument list after `sota` (default: sys.argv[1:])."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if argv else 2
    command, rest = argv[0], argv[1:]
    if command == "list":
        return _list(rest)
    if command == "show":
        return _show(rest)
    if command == "check":
        return check_mod.main(rest)
    if command == "setup":
        return setup_mod.main(rest)
    if command == "probe":
        return run_mod.main(rest, probe=True)
    if command == "run":
        return run_mod.main(rest)
    if command == "score":
        return score_mod.main(rest)
    print(f"error: unknown command {command!r}; the commands are {', '.join(COMMANDS)}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
