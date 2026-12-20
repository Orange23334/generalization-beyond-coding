"""Assert that files a task stages under `environment/` actually reach the container.

WHY THIS STAGE EXISTS
---------------------
No other pre-run check can see this failure, and it fails in the direction that looks like a
result.

Harbor uploads `environment/` as a directory only for a task with no build spec:
`should_upload_environment_dir()` returns False the moment `environment/Dockerfile`
exists. With a Dockerfile present the directory is build CONTEXT, so a staged
corpus enters the image only through a `COPY`. Without that line `/workspace` is
empty while the instruction says to read `data/<file>`.

The other gates pass in that state. `check` reads the instruction, not the image. The
oracle's `solve.sh` writes the gold answer without opening the corpus, so it scores
1.0 with the data absent; `nop` scores 0.0 either way. The grader then writes a
well-formed 0.0 with no error key, indistinguishable from the model being wrong.
So a data-staging benchmark could pass every gate and score its whole set near the
floor, and the number would read as a model failure.

An oracle pass therefore carries NO information about data delivery. This stage is
what carries it. It builds one image per benchmark and runs it (`docker build`,
`docker run`); no model is called.

    python -m compare.harness.check_delivery $COMPARE_WORK/tasks/oolong
    python -m compare.harness.check_delivery $COMPARE_WORK/tasks --all

By default one task per benchmark is probed: the emitter generates the Dockerfile
from the same template for every instance of a benchmark, so delivery is a property
of the benchmark, not of the instance. `--all` probes every task.
"""

import argparse, ast, re
import hashlib
import os
import json
import pathlib
import subprocess
import sys

try:
    from compare import paths
except ImportError:      # run as a script: put the repository root on the import path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from compare import paths

DOCKERFILE = "Dockerfile"
WORKDIR = "/workspace"


def staged(task_dir):
    """Top-level entries under environment/ that the agent is meant to receive."""
    env = pathlib.Path(task_dir) / "environment"
    if not env.is_dir():
        return []
    return sorted(p.name for p in env.iterdir() if p.name != DOCKERFILE)


def benchmark_of(task_dir):
    m = pathlib.Path(task_dir) / "tests" / "meta.json"
    if m.exists():
        try:
            return json.loads(m.read_text()).get("benchmark")
        except (OSError, json.JSONDecodeError):
            pass
    return pathlib.Path(task_dir).parent.name


def tasks_under(root):
    root = pathlib.Path(root)
    if (root / "environment").is_dir():
        return [root]
    return sorted(p for p in root.rglob("*") if (p / "environment").is_dir() and (p / "tests").is_dir())


def record_environment(tag, task_dir, env):
    """What the image actually turned out to be.

    Harbor writes no image id into any trial artifact, so a finished result cannot be tied to
    the image behind it. The base is pinned by digest in the Dockerfile, which fixes the largest
    floating input, but the pip layer still resolves at build time. This records the rest: the
    built image id, the base it came FROM, and the installed package set. Written beside the
    tasks, which are digested in dataset.toml and checked by the manifest stage.
    """
    def out(*cmd):
        r = subprocess.run(cmd, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    base = None
    df = (env / DOCKERFILE).read_text().splitlines()
    for line in df:
        if line.strip().upper().startswith("FROM "):
            base = line.split(None, 1)[1].strip()
            break
    freeze = out("docker", "run", "--rm", tag, "python", "-m", "pip", "freeze") or ""
    return {
        "image_id": out("docker", "image", "inspect", tag, "--format", "{{.Id}}"),
        "base_image": base,
        "base_pinned_by_digest": bool(base and "@sha256:" in base),
        "python": out("docker", "run", "--rm", tag, "python", "-V"),
        "packages": sorted(x for x in freeze.splitlines() if x.strip()),
        "packages_sha256": hashlib.sha256(freeze.encode()).hexdigest() if freeze else None,
        "probed_task": pathlib.Path(task_dir).name,
    }


def probe(task_dir, names):
    """Build the image as Harbor would and test each staged path inside it."""
    env = pathlib.Path(task_dir) / "environment"
    tag = f"delivery_probe_{pathlib.Path(task_dir).name}".lower()
    b = subprocess.run(["docker", "build", "-q", "-t", tag, "-f", str(env / DOCKERFILE), str(env)],
                       capture_output=True, text=True)
    if b.returncode != 0:
        return None, f"image would not build: {(b.stderr or '').strip()[:200]}", None
    rec = record_environment(tag, task_dir, env)
    if not names:                       # nothing staged: the image record is the whole job here
        subprocess.run(["docker", "rmi", "-f", tag], capture_output=True)
        return True, "", rec
    test = " && ".join(f'test -e {WORKDIR}/{n}' for n in names)
    r = subprocess.run(["docker", "run", "--rm", tag, "sh", "-c", f"{test} && echo OK"],
                       capture_output=True, text=True)
    if r.returncode == 0 and "OK" in r.stdout:
        subprocess.run(["docker", "rmi", "-f", tag], capture_output=True)
        return True, "", rec
    missing = [n for n in names
               if subprocess.run(["docker", "run", "--rm", tag, "sh", "-c", f"test -e {WORKDIR}/{n}"],
                                 capture_output=True).returncode != 0]
    subprocess.run(["docker", "rmi", "-f", tag], capture_output=True)
    return False, f"absent in container: {', '.join(missing or names)}", rec


def declared_vars(task):
    """The variables the generator DECLARED for this instance, from the materialized instances.

    The emitted task does not carry variable_configs.json -- only the prompt built from it -- so
    the declaration is read back from `$COMPARE_WORK/instances/<benchmark>/_cmp`. Returns None
    when it cannot be found, which is reported as unknown rather than as a pass.
    """
    meta = pathlib.Path(task) / "tests" / "meta.json"
    if not meta.is_file():
        return None
    try:
        m = json.loads(meta.read_text())
        b, idx = m["benchmark"], m["instance"]
    except Exception:
        return None
    cfg = paths.INSTANCES / b / "_cmp" / "variables" / f"instance_{idx}" / "variable_configs.json"
    if not cfg.is_file():
        return None
    try:
        decl = json.loads(cfg.read_text())
    except Exception:
        return None
    # READ THE FILE EACH VARIABLE DECLARES, not a fixed inputs.py. A benchmark may put its
    # variables in other files (query.py and instructions.py, for example); with a fixed file
    # name this function would return None for it, which is reported as "unknown" rather than as
    # a failure, so the gate would silently do nothing: a copy of such a task with the QUESTION
    # deleted would pass. A gate that cannot fail is not a gate.
    out = {}
    cache = {}
    for c in decl:
        if not isinstance(c, dict) or not c.get("name"):
            continue
        name = c["name"]
        vf = c.get("var_file") or "inputs.py"
        if vf not in cache:
            f = cfg.parent / vf
            cache[vf] = f.read_text(errors="ignore") if f.is_file() else None
        src = cache[vf]
        if src is None:
            out[name] = None
            continue
        m2 = re.search(r"^" + re.escape(name) + r" = (.*)$", src, re.M)
        if not m2:
            out[name] = None
            continue
        try:
            out[name] = str(ast.literal_eval(m2.group(1)))
        except Exception:
            out[name] = None
    return out or None


def prompt_carries_vars(task):
    """Does instruction.md actually contain every variable the generator declared?

    The other gates cannot catch an instruction.md with no QUESTION in it: `delivery` checks
    staged FILES and such a benchmark may stage none, `oracle` writes its answer from the gold
    and never reads the prompt, and `nop` scores 0.0 whether the task is sound or empty.

    One way to get there is a variable_configs.json whose entries have no `var_file`, which
    emit_tasks' load_vars requires before it will honour a declaration; without it every variable
    is dropped and the prompt is built from the boilerplate that survives. Nothing downstream
    says so, because instruction.md is still a plausible-looking file.
    """
    decl = declared_vars(task)
    if decl is None:
        return None, "no variable declaration found among the materialized instances"
    ins = pathlib.Path(task) / "instruction.md"
    if not ins.is_file():
        return False, "no instruction.md"
    body = ins.read_text(errors="ignore")
    missing = []
    for name, val in decl.items():
        if not val or not val.strip():
            continue
        # Bookkeeping identifiers are declared so that a row can be joined back to its instance,
        # not so the agent can read them, and emit_tasks deliberately keeps them out of the prompt
        # (see its `instruction()` skip list). Requiring them here would report a benchmark as
        # broken when its prompt carries everything the task needs and only omits `instance_id`.
        # The check has to stay narrow to keep meaning what it says: a benchmark whose QUESTION
        # is missing must still fail.
        if name in ("instance_id", "instance", "id", "index", "instance_index", "uid", "qid",
                    "question_id", "sample_id", "task_id"):
            continue
        # COMPARE AGAINST WHAT THE EMITTER RENDERS, NOT THE PYTHON repr. instruction() prints a
        # list as "  - item" per line and a dict as "  key: value", so str(['a', ...]) never
        # appears in the prompt even though every element does. Check the ELEMENTS for a
        # container, and the value itself for a scalar.
        hay = " ".join(body.split())
        try:
            parsed = ast.literal_eval(val)
        except Exception:
            parsed = None
        if isinstance(parsed, (list, tuple, set)):
            parts = [str(x) for x in parsed]
        elif isinstance(parsed, dict):
            parts = [str(k) for k in parsed]
        else:
            parts = [val]
        # A container counts as delivered when its elements are there; requiring every one of a
        # 400-item list to survive re-wrapping would fail on formatting rather than on delivery.
        probes = [" ".join(str(x).split())[:45] for x in parts[:8] if str(x).strip()]
        if probes and not any(pr in hay for pr in probes):
            missing.append(name)
    if missing:
        return False, f"declared but absent from instruction.md: {', '.join(missing)}"
    return True, f"{len(decl)} declared variable(s) all present"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", help="a task directory, or a directory of them")
    ap.add_argument("--all", action="store_true", help="probe every task, not one per benchmark")
    a = ap.parse_args()

    all_tasks = tasks_under(a.tasks)
    if not all_tasks:
        print(f"no tasks under {a.tasks}", file=sys.stderr)
        return 1

    staged_by = {t: staged(t) for t in all_tasks}
    # One task per benchmark unless --all: the emitter writes the Dockerfile from one template per
    # benchmark, so both delivery and the image are properties of the benchmark, not the instance.
    probes, seen = [], set()
    for t in all_tasks:
        b = benchmark_of(t)
        if a.all or b not in seen:
            seen.add(b)
            probes.append(t)

    n_staging = sum(1 for v in staged_by.values() if v)
    print(f"{len(all_tasks)} task(s), {n_staging} staging data; probing {len(probes)}"
          f"{'' if a.all else ' (one per benchmark, --all for every task)'}\n")

    failed, records = 0, {}
    for t in probes:
        names, b = staged_by[t], benchmark_of(t)
        ok, why, rec = probe(t, names)
        if rec:
            records.setdefault(b, rec)
        if ok is None:
            failed += 1
            print(f"  FAIL {b:<22} {why}")
            continue
        pv, pwhy = prompt_carries_vars(t)
        if pv is False:
            failed += 1
            print(f"  FAIL {b:<22} {pwhy}")
            print(f"       the prompt is missing what the generator declared, so the agent is "
                  f"asked to answer a question it was never given.")
            continue
        if not names:
            note = "nothing staged" if pv is None else f"nothing staged; {pwhy}"
            print(f"  ok   {b:<22} {note}; image recorded")
        elif ok:
            print(f"  ok   {b:<22} {', '.join(names)} reach {WORKDIR}/")
        else:
            failed += 1
            n_bench = sum(1 for x, v in staged_by.items() if v and benchmark_of(x) == b)
            print(f"  FAIL {b:<22} {why}")
            print(f"       {n_bench} task(s) of this benchmark stage data and would run with an "
                  f"empty workspace. A score from them is not a model result.")

    if records:
        root = pathlib.Path(a.tasks)
        dest = (root if root.is_dir() and not (root / "environment").is_dir()
                else root.parent) / "environment_record.json"
        dest.write_text(json.dumps(records, indent=1, sort_keys=True) + "\n")
        print(f"\n  environment recorded -> {dest}")
        for b, r in sorted(records.items()):
            pin = "pinned" if r.get("base_pinned_by_digest") else "NOT PINNED — base tag can move"
            print(f"    {b:<22} {r.get('python') or '?':<12} {len(r.get('packages') or [])} pkgs  "
                  f"base {pin}")

    print()
    if failed:
        print(f"{failed} benchmark(s) do not deliver their staged data. Re-emit after fixing the "
              f"Dockerfile; a run before then produces numbers that cannot be read.")
        return 1
    print("every staged path reaches the container")
    return 0


if __name__ == "__main__":
    sys.exit(main())
