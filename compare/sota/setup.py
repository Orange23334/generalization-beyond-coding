"""Set up the clone of a purpose-built (SOTA) agent: the pinned commit plus the recipe's patch series.

    python -m compare sota setup <agent>                 clone (or use the existing clone), apply, verify
    python -m compare sota setup <agent> --check-only    apply the series to a temporary export, then delete it
    python -m compare sota setup <agent> --check-only --source <dir>
                                                         the same against a tree exported from the pinned commit
    python -m compare sota setup <agent> --create-env    also create the Python environment from the lock file
    python -m compare sota setup <agent> --benchmark <slug>
                                                         only the clone of one benchmark (recipes whose
                                                         series depends on the benchmark)

The clone lives in ``$COMPARE_AGENTS_DIR/<agent>`` (``AGENT_DIR`` or ``--agent-dir`` overrides it). A
recipe whose ``patches`` is a mapping benchmark -> series has one clone per benchmark,
``$COMPARE_AGENTS_DIR/<agent>.<benchmark>``; without ``--benchmark`` every one of them is set up.
The only network call is ``git clone`` of the upstream repository, made when no clone exists; with
``--create-env`` the package manager also downloads packages.

What "verified" means. A patch series is checked by reconstruction, not patch by patch: the files
the series touches are taken as they are at the pinned commit, the series is applied to them in
recipe order in a temporary folder, and the result must be byte-identical to the working tree of
the clone. A per-patch reverse check cannot do this once two patches change the same lines.

A clone is never moved or cleaned for the user. One that is at another commit, or whose tracked
files differ from "pinned commit + series", is refused with the list of the files that differ.

Exit status: 0 done or already set up | 1 a patch does not apply or the result does not reconstruct |
2 usage | 3 the clone is at another commit, is modified, or is not a git clone | 4 a listed patch
file is not there.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from compare import paths
from compare.sota import recipe as recipe_mod

OK, FAILED, USAGE, REFUSED, NO_PATCH = 0, 1, 2, 3, 4
# The parts of recipe.yaml this command reads; a problem elsewhere in the recipe does not stop it.
_NEEDED_KEYS = ("id", "upstream", "patches", "patches_included", "python", "lock")


class SetupError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(message)


# ------------------------------------------------------------------------------------ locations
def agent_dir(rec, override: str | os.PathLike | None = None, slug: str | None = None) -> Path:
    """The clone of the agent: --agent-dir, else AGENT_DIR, else $COMPARE_AGENTS_DIR/<id>.

    A recipe whose patch series depends on the benchmark has one clone per benchmark,
    $COMPARE_AGENTS_DIR/<id>.<benchmark>.
    """
    value = override or os.environ.get("AGENT_DIR")
    if value:
        return Path(value).expanduser().resolve()
    if slug is not None and getattr(rec, "patches_per_benchmark", False):
        return paths.AGENTS / f"{rec.id}.{slug}"
    return paths.AGENTS / rec.id


def agent_venv(rec, clone: Path) -> Path:
    """The Python environment of the agent: AGENT_VENV, else <clone>/.venv."""
    value = os.environ.get("AGENT_VENV")
    return Path(value).expanduser().absolute() if value else clone / ".venv"


# ------------------------------------------------------------------------------------------ git
def _git_env(plain_tree: Path | None = None) -> dict:
    """Environment for git calls that must not depend on the user's configuration.

    For a plain (non-repository) tree GIT_CEILING_DIRECTORIES stops git from adopting a repository
    that happens to enclose the temporary folder: inside one, `git apply` silently skips every path
    outside the current directory.
    """
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_OPTIONAL_LOCKS"] = "0"      # read-only commands must not rewrite a clone's index
    env["GIT_LFS_SKIP_SMUDGE"] = "1"     # see _NO_FILTERS
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    if plain_tree is not None:
        env["GIT_CEILING_DIRECTORIES"] = str(Path(plain_tree).resolve().parent)
    return env


# `git archive` and `git apply` run a repository's content filters. With Git LFS configured in a
# clone, exporting a file would start a download and write a log and settings into the clone's
# .git folder. The checks here read source files only, so the filter is switched off for every
# call: an LFS-tracked file is exported as its pointer text, and nothing is fetched or written.
_NO_FILTERS = ["-c", "filter.lfs.smudge=", "-c", "filter.lfs.process=", "-c", "filter.lfs.clean=",
               "-c", "filter.lfs.required=false"]


def _git(args: list[str], cwd: Path | None = None, plain_tree: Path | None = None, binary: bool = False):
    return subprocess.run(["git", *_NO_FILTERS, *args], cwd=cwd, env=_git_env(plain_tree), capture_output=True,
                          text=not binary, check=False)


def is_git_clone(tree: Path) -> bool:
    return (tree / ".git").exists()


def head_commit(clone: Path) -> str | None:
    done = _git(["-C", str(clone), "rev-parse", "HEAD"])
    return done.stdout.strip() if done.returncode == 0 else None


def has_commit(clone: Path, commit: str) -> bool:
    return _git(["-C", str(clone), "cat-file", "-e", f"{commit}^{{commit}}"]).returncode == 0


# -------------------------------------------------------------------------------- patch series
def patch_paths(patch: Path) -> tuple[list[str], set[str]]:
    """(paths a patch touches, paths it creates), as `git apply` itself reads the patch.

    Asking git, and not parsing the file here, keeps this list identical to what `git apply` will
    do: the patch files of the recipes come in two shapes (with and without `diff --git` lines) and
    start with a prose preamble.
    """
    work = Path(tempfile.mkdtemp(prefix="sota_patch_"))
    try:
        stat = _git(["apply", "--numstat", "-z", str(patch.resolve())], cwd=work, plain_tree=work)
        summary = _git(["apply", "--summary", str(patch.resolve())], cwd=work, plain_tree=work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if stat.returncode != 0 or summary.returncode != 0:
        raise SetupError(FAILED, f"{patch.name} is not a patch git can read: {' '.join((stat.stderr or summary.stderr).split())[:300]}")
    touched: list[str] = []
    tokens = stat.stdout.split("\0")
    i = 0
    while i < len(tokens):
        fields = tokens[i].split("\t")
        i += 1
        if len(fields) < 3:
            continue
        names = [fields[2]] if fields[2] else tokens[i:i + 2]      # a rename lists old and new separately
        if not fields[2]:
            i += 2
        for name in names:
            if name and name not in touched:
                touched.append(name)
    created = set()
    for line in summary.stdout.splitlines():
        words = line.split()
        if words[:2] == ["create", "mode"] and len(words) >= 4:
            created.add(line.split(None, 3)[3])
    return touched, created & set(touched)


def series_paths(patches: list[Path]) -> tuple[list[str], set[str]]:
    """Paths touched and paths created by a series, over all its patches."""
    touched: list[str] = []
    created: set[str] = set()
    for patch in patches:
        t, c = patch_paths(patch)
        for path in t:
            if path not in touched:
                touched.append(path)
                if path in c:           # created by the series: its first appearance is a creation
                    created.add(path)
    for path in touched:
        if Path(path).is_absolute() or ".." in Path(path).parts:
            raise SetupError(FAILED, f"a patch names a path outside the clone: {path}")
    return sorted(touched), created


def resolve_patches(rec, patches_dir: Path | None = None, slug: str | None = None) -> list[Path]:
    """The recipe's patch files in recipe order (of one benchmark when ``slug`` is given);
    SetupError(NO_PATCH) when one is not there."""
    folder = Path(patches_dir) if patches_dir else rec.patches_dir
    found, missing = [], []
    for name in rec.patches_for(slug):
        path = folder / name
        (found if path.is_file() else missing).append(path)
    if missing:
        names = ", ".join(p.name for p in missing)
        if rec.patches_included:
            raise SetupError(NO_PATCH, f"{rec.id}: recipe.yaml lists {names}, which {folder} does not hold")
        raise SetupError(NO_PATCH,
                         f"{rec.id}: the patch files of this agent are not distributed with the repository "
                         f"(patches_included: false). Place {names} in {folder}; NOTES.md of the recipe "
                         "describes each change.")
    return found


def export_from_clone(clone: Path, commit: str, files: list[str], dest: Path) -> list[str]:
    """Write the given files as they are at ``commit`` into ``dest``; returns the ones that exist there."""
    present = [f for f in files if _git(["-C", str(clone), "cat-file", "-e", f"{commit}:{f}"]).returncode == 0]
    if not present:
        return present
    done = _git(["-C", str(clone), "archive", "--format=tar", commit, "--", *present], binary=True)
    if done.returncode != 0:
        raise SetupError(FAILED, f"git archive failed in {clone}: {done.stderr.decode(errors='replace').strip()}")
    root = dest.resolve()
    with tarfile.open(fileobj=io.BytesIO(done.stdout)) as tar:
        for member in tar.getmembers():
            target = (root / member.name).resolve()
            if root != target and root not in target.parents:
                raise SetupError(FAILED, f"archive member outside the export folder: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.chmod(target, member.mode & 0o777)
            elif member.issym():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(member.linkname, target)
    return present


def export_from_tree(tree: Path, files: list[str], dest: Path) -> list[str]:
    """Copy the given files out of a plain tree (an export of the pinned commit) into ``dest``."""
    present = []
    for f in files:
        src = tree / f
        if src.is_symlink() or src.is_file():
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / f, follow_symlinks=False)
            present.append(f)
    return present


def apply_series(tree: Path, patches: list[Path]) -> list[dict]:
    """Apply the patches in order to a plain tree; one result per patch, stopping at the first failure."""
    results = []
    for patch in patches:
        done = _git(["apply", "--whitespace=nowarn", str(patch.resolve())], cwd=tree, plain_tree=tree)
        ok = done.returncode == 0
        results.append({"patch": patch.name, "applies": ok,
                        "message": "" if ok else " ".join(done.stderr.split())[:400]})
        if not ok:
            break
    return results


def _same(a: Path, b: Path) -> bool:
    if a.is_symlink() or b.is_symlink():
        return a.is_symlink() and b.is_symlink() and os.readlink(a) == os.readlink(b)
    if not a.exists() and not b.exists():
        return True          # deleted by the series and absent in the clone
    if not (a.is_file() and b.is_file()):
        return False
    return a.read_bytes() == b.read_bytes()


def reconstruct(clone: Path, commit: str, patches: list[Path], tmp_root: Path | None = None) -> dict:
    """Is the working tree of ``clone`` exactly ``commit`` plus the series, in the files it touches?

    Returns {"ok", "files", "differing", "results"}; ``results`` are the per-patch outcomes on the
    files of the pinned commit.
    """
    touched, _ = series_paths(patches)
    work = Path(tempfile.mkdtemp(prefix="sota_reconstruct_", dir=tmp_root))
    try:
        export_from_clone(clone, commit, touched, work)
        results = apply_series(work, patches)
        if not all(r["applies"] for r in results) or len(results) != len(patches):
            return {"ok": False, "files": len(touched), "differing": [], "results": results}
        differing = [f for f in touched if not _same(work / f, clone / f)]
        return {"ok": not differing, "files": len(touched), "differing": differing, "results": results}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def clone_state(clone: Path, commit: str, patches: list[Path], tmp_root: Path | None = None) -> dict:
    """Classify a clone: absent | not_git | wrong_commit | clean | patched | dirty.

    clean    HEAD is the pinned commit and no tracked file is modified (the series is not applied)
    patched  HEAD is the pinned commit and the working tree is exactly commit + series
    dirty    tracked files are modified in another way; ``outside`` lists modified files the series
             does not touch, ``differing`` the touched files that are not what the series produces
    Untracked files (data, indexes, an environment) do not make a clone dirty.
    """
    if not clone.exists() or (clone.is_dir() and not any(clone.iterdir())):
        return {"state": "absent"}
    if not is_git_clone(clone):
        return {"state": "not_git"}
    head = head_commit(clone)
    if head != commit:
        return {"state": "wrong_commit", "head": head}
    done = _git(["-C", str(clone), "diff", "--name-only", "HEAD", "--"])
    if done.returncode != 0:
        raise SetupError(FAILED, f"git diff failed in {clone}: {done.stderr.strip()}")
    modified = [line for line in done.stdout.splitlines() if line]
    touched, created = series_paths(patches)
    outside = sorted(f for f in modified if f not in touched)
    if not modified and not any((clone / f).exists() for f in created):
        return {"state": "clean", "head": head, "outside": [], "differing": []}
    rebuilt = reconstruct(clone, commit, patches, tmp_root)
    state = "patched" if rebuilt["ok"] and not outside else "dirty"
    return {"state": state, "head": head, "outside": outside, "differing": rebuilt["differing"],
            "reconstructed": rebuilt["ok"], "results": rebuilt["results"], "files": rebuilt["files"]}


# ----------------------------------------------------------------------------------- the checks
def check_only(rec, patches: list[Path], source: Path, tmp_root: Path | None = None) -> dict:
    """Apply the series to a temporary export of ``source`` and delete the export.

    ``source`` is a git clone that contains the pinned commit, or a plain tree exported from it
    (for example with `git archive`). Nothing in ``source`` is changed.
    """
    commit = rec.upstream.get("commit", "")
    touched, created = series_paths(patches)
    out = {"agent": rec.id, "commit": commit, "patches": len(patches), "applied": 0,
           "files_touched": len(touched), "files_created": len(created), "source": "clone",
           "ok": False, "message": ""}
    if not source.is_dir():
        raise SetupError(REFUSED, f"{rec.id}: {source} is not a folder")
    work = Path(tempfile.mkdtemp(prefix="sota_check_", dir=tmp_root))
    try:
        if is_git_clone(source):
            if not has_commit(source, commit):
                raise SetupError(REFUSED, f"{rec.id}: {source} does not contain the pinned commit {commit}")
            export_from_clone(source, commit, touched, work)
        else:
            out["source"] = "exported tree"
            export_from_tree(source, touched, work)
        results = apply_series(work, patches)
        out["results"] = results
        out["applied"] = sum(1 for r in results if r["applies"])
        out["ok"] = out["applied"] == len(patches)
        if not out["ok"]:
            bad = results[-1]
            out["message"] = f"{bad['patch']} does not apply on the pinned commit and the patches before it: {bad['message']}"
        elif not patches:
            out["message"] = "the recipe has no patches"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out["export_deleted"] = not work.exists()
    return out


def env_commands(rec, venv: Path) -> list[list[str]]:
    """The commands that create the agent's environment from its lock file (not run here)."""
    lock = rec.lock_file()
    version = str(rec.data.get("python", "3"))
    if lock is not None and lock.name == "environment.yml":
        return [["conda", "env", "create", "--prefix", str(venv), "--file", str(lock)]]
    if shutil.which("uv"):
        return [["uv", "venv", "--python", version, str(venv)],
                ["uv", "pip", "install", "--python", str(venv / "bin" / "python"), "-r", str(lock)]]
    return [[f"python{version}", "-m", "venv", str(venv)],
            [str(venv / "bin" / "python"), "-m", "pip", "install", "-r", str(lock)]]


def _say(text: str = "") -> None:
    print(text, flush=True)


def _run_visible(argv: list[str], cwd: Path | None = None) -> int:
    _say("  $ " + " ".join(shlex.quote(a) for a in argv))
    return subprocess.run(argv, cwd=cwd, check=False).returncode


def setup(rec, clone: Path, patches: list[Path], create_env: bool = False, tmp_root: Path | None = None) -> int:
    """Clone if needed, apply the series, verify by reconstruction, print (or run) the environment commands."""
    url, commit = rec.upstream.get("url", ""), rec.upstream.get("commit", "")
    state = clone_state(clone, commit, patches, tmp_root)
    _say(f"[setup] {rec.id}: {clone} is {state['state']}")
    if state["state"] == "absent":
        clone.parent.mkdir(parents=True, exist_ok=True)
        if _run_visible(["git", "clone", url, str(clone)]) != 0:
            raise SetupError(FAILED, f"{rec.id}: git clone of {url} failed")
        if _run_visible(["git", "-C", str(clone), "checkout", "--detach", commit]) != 0:
            raise SetupError(FAILED, f"{rec.id}: the pinned commit {commit} could not be checked out")
        state = clone_state(clone, commit, patches, tmp_root)
    if state["state"] == "not_git":
        raise SetupError(REFUSED, f"{rec.id}: {clone} exists and is not a git clone. Move it away, or test the "
                                  "series against it with --check-only --source.")
    if state["state"] == "wrong_commit":
        raise SetupError(REFUSED, f"{rec.id}: {clone} is at {state.get('head')}, not at the pinned commit {commit}. "
                                  "An existing clone is never moved; check out the pinned commit, or use another folder.")
    if state["state"] == "dirty":
        lines = [f"{rec.id}: the tracked files of {clone} are not the pinned commit plus the patch series."]
        if state["outside"]:
            lines.append("  modified files the series does not touch: " + ", ".join(state["outside"]))
        if state["differing"]:
            lines.append("  files that differ from what the series produces: " + ", ".join(state["differing"]))
        bad = [r for r in state.get("results", []) if not r["applies"]]
        if bad:
            lines.append(f"  {bad[0]['patch']} does not apply on the pinned commit: {bad[0]['message']}")
        lines.append("  Nothing was changed. Restore the files, or use a fresh clone.")
        raise SetupError(REFUSED, "\n".join(lines))
    if state["state"] == "clean" and patches:
        # Prove the whole series on a temporary export first, so that a patch that fails in the
        # middle cannot leave the clone half patched.
        trial = check_only(rec, patches, clone, tmp_root)
        if not trial["ok"]:
            raise SetupError(FAILED, f"{rec.id}: {trial['message']}. The clone was not changed.")
        for patch in patches:
            done = _git(["-C", str(clone), "apply", "--whitespace=nowarn", str(patch.resolve())])
            if done.returncode != 0:
                raise SetupError(FAILED, f"{rec.id}: {patch.name} did not apply in {clone}: {done.stderr.strip()}")
            _say(f"  applied {patch.name}")
        state = clone_state(clone, commit, patches, tmp_root)
        if state["state"] != "patched":
            raise SetupError(FAILED, f"{rec.id}: after applying the series the working tree does not reconstruct: "
                                     f"{', '.join(state.get('differing') or state.get('outside') or [])}")
    if patches:
        _say(f"[setup] {rec.id}: {commit[:12]} + {len(patches)} patch(es), byte-identical in "
             f"{state.get('files', len(series_paths(patches)[0]))} file(s)")
    else:
        _say(f"[setup] {rec.id}: {commit[:12]}, no patches")

    venv = agent_venv(rec, clone)
    commands = env_commands(rec, venv)
    _say(f"[setup] {rec.id}: environment (Python {rec.data.get('python')}, {rec.data.get('lock')}) at {venv}")
    if venv.exists():
        _say("  exists; not created again")
    elif create_env:
        for argv in commands:
            if _run_visible(argv) != 0:
                raise SetupError(FAILED, f"{rec.id}: {argv[0]} failed while creating the environment")
    else:
        _say("  not created (pass --create-env to run these commands):")
        for argv in commands:
            _say("  $ " + " ".join(shlex.quote(a) for a in argv))
    _say(f"  NOTES.md of the recipe lists what else a run needs (data, services, images): {rec.dir / 'NOTES.md'}")
    return OK


def load_for_setup(agent_id: str, root: Path | None = None):
    """Load a recipe for setup: only the keys setup reads have to conform."""
    rec = recipe_mod.load(agent_id, root, strict=False)
    blocking = [p for p in rec.problems if p.split(":")[0].split(".")[0].split("[")[0] in _NEEDED_KEYS]
    if blocking:
        raise recipe_mod.RecipeError(agent_id, blocking)
    return rec


def build_parser(prog: str = "python -m compare sota setup") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=prog, description="Clone a SOTA agent at its pinned commit and apply the recipe's patch series.")
    ap.add_argument("agent", help="recipe id (a folder under sota_agents/)")
    ap.add_argument("--benchmark", default=None,
                    help="only the clone of this benchmark (a recipe whose patch series depends on the benchmark "
                         "has one clone per benchmark; default: all of them)")
    ap.add_argument("--check-only", action="store_true",
                    help="apply the series to a temporary export of the pinned commit and delete it; changes nothing")
    ap.add_argument("--source", type=Path, default=None,
                    help="with --check-only: a git clone that contains the pinned commit, or a tree exported from it")
    ap.add_argument("--agent-dir", type=Path, default=None, help="the clone (default: $AGENT_DIR, else $COMPARE_AGENTS_DIR/<agent>)")
    ap.add_argument("--patches-dir", type=Path, default=None, help="read the patch files from this folder instead of the recipe's patches/")
    ap.add_argument("--create-env", action="store_true", help="run the environment commands instead of printing them")
    ap.add_argument("--tmp", type=Path, default=None, help="folder for the temporary export (default: the system's)")
    ap.add_argument("--json", action="store_true", help="with --check-only: print the result as one JSON object")
    ap.add_argument("--recipes-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return ap


def _one(rec, args, slug: str | None) -> int:
    """setup or --check-only for one clone (one benchmark's series, or the recipe's only series)."""
    patches = resolve_patches(rec, args.patches_dir, slug)
    clone = agent_dir(rec, args.agent_dir, slug)
    label = rec.id + (f" ({slug})" if slug and rec.patches_per_benchmark else "")
    if args.check_only:
        source = (args.source or clone).expanduser().resolve()
        if not source.exists():
            raise SetupError(REFUSED, f"{label}: nothing to check against: {source} does not exist "
                                      "(run setup without --check-only to clone, or pass --source)")
        result = check_only(rec, patches, source, args.tmp)
        if slug and rec.patches_per_benchmark:
            result["benchmark"] = slug
        if args.json:
            _say(json.dumps(result, ensure_ascii=False))
        else:
            for r in result.get("results", []):
                _say(f"  {'applies' if r['applies'] else 'FAILS  '}  {r['patch']}" + (f"  ({r['message']})" if r["message"] else ""))
            verdict = "the series applies" if result["ok"] else "the series does NOT apply"
            _say(f"[check-only] {label}: {result['commit'][:12]} ({result['source']}), "
                 f"{result['applied']}/{result['patches']} patch(es), {result['files_touched']} file(s) touched, "
                 f"{result['files_created']} created: {verdict}; the temporary export is deleted")
        return OK if result["ok"] else FAILED
    return setup(rec, clone, patches, args.create_env, args.tmp)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rec = load_for_setup(args.agent, args.recipes_dir)
        if args.source is not None and not args.check_only:
            raise SetupError(USAGE, "--source is an option of --check-only")
        if args.benchmark is not None and args.benchmark not in rec.benchmarks:
            raise SetupError(USAGE, f"{rec.id} runs {', '.join(rec.benchmarks)}; not {args.benchmark}")
        if not rec.patches_per_benchmark:
            return _one(rec, args, args.benchmark)
        slugs = [args.benchmark] if args.benchmark else rec.benchmarks
        if len(slugs) > 1 and (args.agent_dir or os.environ.get("AGENT_DIR")) and not args.check_only:
            raise SetupError(USAGE, f"{rec.id} has one clone per benchmark; with --agent-dir or AGENT_DIR name "
                                    "the benchmark (--benchmark)")
        status = OK
        for slug in slugs:
            rc = _one(rec, args, slug)
            status = status or rc
        return status
    except SetupError as exc:
        print(f"refusing: {exc}" if exc.status in (REFUSED, NO_PATCH) else f"error: {exc}", file=sys.stderr)
        return exc.status
    except recipe_mod.RecipeError as exc:
        print(f"error: recipe {exc.agent_id} cannot be used:", file=sys.stderr)
        for problem in exc.problems:
            print(f"  {problem}", file=sys.stderr)
        return USAGE


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
