"""Static check of the SOTA agent recipes. Starts no agent, reads no credential, makes no network call.

    python -m compare sota check [<agent> ...] [--json]

For each recipe (all of them when none is named):

  schema      recipe.yaml against schema/recipe.schema.json and the rules of sota_agents/README.md
  files       README.md, NOTES.md, the lock file and the entry scripts exist; a prepare.sh that
              exists is declared as entry.prepare
  arguments   run.sh and prepare.sh take --benchmark, --ids, --out; score.py takes --benchmark, --run, --out
  shell       every *.sh passes `bash -n`
  python      every *.py compiles (in memory; no bytecode is written)
  benchmarks  every benchmark named exists in benchmarks/ with a run_policy.json, and the upstream
              repository and commit of the recipe are the ones that run policy records
  patches     every listed patch file exists, or the recipe declares the files absent
              (patches_included: false); patches/ holds no file the recipe does not list
  network     where a recipe opens hosts on a benchmark whose own policy is closed (reported, not an error)

Exit status: 0 no error | 1 at least one error | 2 usage. Warnings do not change the exit status.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import shutil
import subprocess
import sys
from pathlib import Path

from compare import paths
from compare.sota import recipe as recipe_mod

_ARGUMENTS = {"prepare": ("--benchmark", "--ids", "--out"), "run": ("--benchmark", "--ids", "--out"),
              "score": ("--benchmark", "--run", "--out")}


def _is_loopback(host: str) -> bool:
    host = recipe_mod.split_host(host)[0]
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _same_repo(a: str, b: str) -> bool:
    def norm(url: str) -> str:
        url = url.strip().rstrip("/")
        return (url[:-4] if url.endswith(".git") else url).lower()
    return norm(a) == norm(b)


def check_recipe(agent_id: str, root: Path | None = None, benchmarks_dir: Path | None = None) -> dict:
    """{"agent", "errors": [...], "warnings": [...], "notes": [...]} for one recipe."""
    errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []
    out = {"agent": agent_id, "errors": errors, "warnings": warnings, "notes": notes}
    bench_root = Path(benchmarks_dir) if benchmarks_dir else paths.BENCHMARKS
    try:
        rec = recipe_mod.load(agent_id, root, strict=False)
    except recipe_mod.RecipeError as exc:
        errors += [f"schema: {p}" for p in exc.problems]
        return out
    errors += [f"schema: {p}" for p in rec.problems]
    folder = rec.dir

    # files ------------------------------------------------------------------------------------
    for name in ("README.md", "NOTES.md"):
        if not (folder / name).is_file():
            errors.append(f"files: {name} is missing")
    lock = rec.lock_file()
    if lock is not None and not lock.is_file():
        errors.append(f"files: the lock file {lock.name} is missing")
    for role, wanted in _ARGUMENTS.items():
        script = rec.script(role)
        if script is None:
            continue
        if not script.is_file():
            errors.append(f"files: entry.{role} names {script.name}, which is missing")
            continue
        text = script.read_text(encoding="utf-8", errors="replace")
        absent = [a for a in wanted if a not in text]
        if absent:
            errors.append(f"arguments: {script.name} does not take {', '.join(absent)}")
    if (folder / "prepare.sh").is_file() and rec.script("prepare") is None:
        errors.append("files: prepare.sh exists but entry.prepare does not name it, so the runner would not call it")
    run_script = rec.script("run")
    if run_script is not None and run_script.is_file():
        enters_itself = "harbor_sandbox.sh" in run_script.read_text(encoding="utf-8", errors="replace")
        for slug in rec.benchmarks:
            if rec.setting("sandbox", slug) != "sidecar":
                continue
            declared = rec.setting("sandbox_entry", slug)
            if declared == "runner" and enters_itself:
                warnings.append(f"sandbox ({slug}): sandbox_entry is runner, but run.sh calls harbor_sandbox.sh itself")
            if declared == "run_sh" and not enters_itself:
                warnings.append(f"sandbox ({slug}): sandbox_entry is run_sh, but run.sh never calls harbor_sandbox.sh")

    # shell and python ---------------------------------------------------------------------------
    bash = shutil.which("bash")
    for script in sorted(folder.rglob("*.sh")):
        if bash is None:
            warnings.append("shell: bash is not available; the shell files were not checked")
            break
        done = subprocess.run([bash, "-n", str(script)], capture_output=True, text=True, check=False)
        if done.returncode != 0:
            errors.append(f"shell: {script.relative_to(folder)}: {' '.join(done.stderr.split())[:200]}")
    for script in sorted(folder.rglob("*.py")):
        try:
            compile(script.read_text(encoding="utf-8"), str(script), "exec")
        except (SyntaxError, ValueError, UnicodeDecodeError) as exc:
            errors.append(f"python: {script.relative_to(folder)}: {exc}")

    # benchmarks -------------------------------------------------------------------------------
    for slug in rec.benchmarks:
        policy_file = bench_root / slug / "run_policy.json"
        if not policy_file.is_file():
            errors.append(f"benchmarks: {slug} has no benchmarks/{slug}/run_policy.json")
            continue
        try:
            policy = json.loads(policy_file.read_text(encoding="utf-8"))
        except ValueError as exc:
            errors.append(f"benchmarks: benchmarks/{slug}/run_policy.json is not JSON: {exc}")
            continue
        pinned = policy.get("comparator_repo") if isinstance(policy.get("comparator_repo"), dict) else {}
        url, commit = rec.upstream.get("url"), rec.upstream.get("commit")
        if pinned.get("url") and isinstance(url, str) and not _same_repo(pinned["url"], url):
            errors.append(f"benchmarks: {slug} names the repository {pinned['url']}, the recipe {url}")
        if pinned.get("commit") and isinstance(commit, str) and not commit.startswith(str(pinned["commit"])):
            errors.append(f"benchmarks: {slug} pins commit {pinned['commit']}, the recipe {commit}")
        allow, _ = rec.network(slug)
        web = policy.get("web_mode")
        if allow == ["ALL"] and web != "open_web":
            warnings.append(f"network: all hosts are opened on {slug}, whose own policy is web_mode {web}")
        widened = [h for h in allow if h != "ALL" and not _is_loopback(h)]
        if widened and web != "open_web":
            notes.append(f"network: on {slug} (web_mode {web}) the recipe also allows {', '.join(widened)}; "
                         "`deviations` or `services` should say why")
        if web == "open_web" and allow != ["ALL"]:
            notes.append(f"network: {slug} is open_web; the recipe narrows the agent to "
                         f"{', '.join(allow) if allow else 'the model endpoint'} (plus the benchmark's tool_hosts)")

    # patches ----------------------------------------------------------------------------------
    listed = rec.patches
    present = sorted(p.name for p in rec.patches_dir.glob("*.patch")) if rec.patches_dir.is_dir() else []
    missing = [p for p in listed if p not in present]
    unlisted = [p for p in present if p not in listed]
    if unlisted:
        errors.append(f"patches: patches/ holds {', '.join(unlisted)}, which recipe.yaml does not list")
    if rec.patches_included:
        if missing:
            errors.append(f"patches: {', '.join(missing)} listed but not in patches/ (patches_included is true)")
    elif listed:
        if missing:
            notes.append(f"patches: {len(missing)} of {len(listed)} declared absent (patches_included: false); "
                         "setup needs them placed in patches/")
        readme = folder / "README.md"
        if readme.is_file() and "not included" not in readme.read_text(encoding="utf-8", errors="replace"):
            warnings.append("patches: README.md does not say that the patch files are not included")
    else:
        errors.append("patches: patches_included is false although no patch is listed")
    return out


def build_parser(prog: str = "python -m compare sota check") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=prog, description="Static check of the SOTA agent recipes.")
    ap.add_argument("agents", nargs="*", help="recipe ids (default: all)")
    ap.add_argument("--json", action="store_true", help="print the findings as JSON")
    ap.add_argument("--recipes-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ids = args.agents or recipe_mod.list_ids(args.recipes_dir)
    if not ids:
        print("error: no recipe found", file=sys.stderr)
        return 2
    results = [check_recipe(a, args.recipes_dir) for a in ids]
    if args.json:
        print(json.dumps(results, indent=1, ensure_ascii=False))
    else:
        for r in results:
            verdict = "ok" if not r["errors"] else f"{len(r['errors'])} error(s)"
            print(f"{r['agent']}: {verdict}" + (f", {len(r['warnings'])} warning(s)" if r["warnings"] else ""))
            for kind in ("errors", "warnings", "notes"):
                for item in r[kind]:
                    print(f"  {kind[:-1]:7s} {item}")
        bad = sum(1 for r in results if r["errors"])
        print(f"{len(results)} recipe(s) checked, {len(results) - bad} without errors")
    return 1 if any(r["errors"] for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
