#!/usr/bin/env python3
"""Materialize benchmark instances: the step between a benchmark folder and emit_tasks.py.

Every benchmark folder `benchmarks/<slug>/` has a `generator.py` with one entry point,

    generate_instance(index, benchmark_root)

which loads row `index` of the benchmark's dataset (through the folder's `dataset_adapter.py`,
which downloads the pinned dataset into `$COMPARE_WORK/datasets/<slug>/` on first use) and writes
that instance below `benchmark_root`:

    variables/instance_<index>/variable_configs.json    the declared prompt variables
    variables/instance_<index>/<file>.py                their values
    variables/instance_<index>/instance_result.json     the gold record (never shown to an agent)
    variables/instance_<index>/data/                    files staged for the agent (optional)
    task_signatures/task_signature_instance_<index>.json   the names of the output fields

This script calls that entry point for the requested indices with
`benchmark_root = $COMPARE_WORK/instances/<slug>/_cmp`, which is where emit_tasks.py reads.

    python -m compare.harness.materialize scitab --n 20
    python -m compare.harness.materialize scitab --ids my_ids.json
    python -m compare.harness.materialize scitab --all

An ids file is a JSON list of integers, a JSON object, or plain text with one index per line. In a
JSON object the indices are its `instance_index` list when it has one, otherwise its `ids` list:
a sample file whose `ids` are the benchmark's own question ids gives the adapter's indices under
`instance_index`. An instance that is already on disk is left alone unless --force is given. The
exit status is 1 when any requested instance could not be materialized.
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

try:
    from compare import paths
except ImportError:      # run as a script: put the repository root on the import path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from compare import paths


def read_ids(path):
    """The instance indices named by an ids file, in file order, without repeats."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        blob, is_json = json.loads(text), True
    except ValueError:
        blob, is_json = None, False
    if isinstance(blob, dict):
        # `instance_index` is the explicit key for the adapter's indices; `ids` holds them too
        # unless the file says its ids are in another id space and gives `instance_index`.
        blob = blob["instance_index"] if "instance_index" in blob else blob.get("ids")
    if isinstance(blob, list):
        raw = blob
    elif isinstance(blob, int) and not isinstance(blob, bool):      # a text file with a single index
        raw = [blob]
    elif not is_json:
        raw = [tok for line in text.splitlines()
               for tok in line.split("#", 1)[0].replace(",", " ").split()]
    else:
        raise SystemExit(f"{path}: expected a JSON list, a JSON object with an 'instance_index' or 'ids' list, "
                         f"or one index per line")
    ids = []
    for x in raw:
        try:
            if isinstance(x, bool) or (isinstance(x, float) and not x.is_integer()):
                raise ValueError(x)
            i = int(x)
            if i < 0:
                raise ValueError(x)
        except (TypeError, ValueError):
            raise SystemExit(f"{path}: {x!r} is not an instance index")
        if i not in ids:
            ids.append(i)
    if not ids:
        raise SystemExit(f"{path}: no instance index found")
    return ids


def load_generator(bench_dir):
    """The benchmark's generate_instance(), imported from its folder.

    The benchmark folder goes on the import path because a generator imports its sibling
    `dataset_adapter`; the repository root goes there because an adapter asks `compare.paths` where
    the dataset cache is.
    """
    gen = bench_dir / "generator.py"
    if not gen.is_file():
        raise SystemExit(f"{gen} does not exist")
    for p in (str(paths.REPO), str(bench_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location(f"benchmark_generator_{bench_dir.name}", gen)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "generate_instance", None)
    if not callable(fn):
        raise SystemExit(f"{gen} defines no generate_instance(index, benchmark_root)")
    return fn


def instance_files(root, index):
    """(instance folder, gold record, task signature) of one index below a benchmark root."""
    inst = root / "variables" / f"instance_{index}"
    sig = root / "task_signatures" / f"task_signature_instance_{index}.json"
    return inst, inst / "instance_result.json", sig


def is_materialized(root, index):
    _, gold, sig = instance_files(root, index)
    return gold.is_file() and sig.is_file()


def remove_instance(root, index):
    inst, _, sig = instance_files(root, index)
    if inst.is_dir():
        shutil.rmtree(inst)
    if sig.is_file():
        sig.unlink()


def materialize_one(generate_instance, root, index, force=False):
    """('ok' | 'present' | 'failed', detail) for one index. A failed instance leaves nothing behind."""
    if is_materialized(root, index):
        if not force:
            return "present", ""
        remove_instance(root, index)
    try:
        generate_instance(index, root)
    except Exception as e:
        remove_instance(root, index)
        last = traceback.extract_tb(e.__traceback__)[-1]
        return "failed", f"{type(e).__name__}: {e} ({Path(last.filename).name}:{last.lineno})"
    inst, gold, sig = instance_files(root, index)
    missing = [str(p.relative_to(root)) for p in (gold, sig) if not p.is_file()]
    if missing:
        remove_instance(root, index)
        return "failed", "the generator did not write " + ", ".join(missing)
    if not (inst / "variable_configs.json").is_file():
        return "ok", "no variable_configs.json: the emitter will infer one variable per .py file"
    return "ok", ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("slug", help="benchmark folder name under benchmarks/")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--ids", metavar="FILE", help="file with the instance indices to materialize")
    which.add_argument("--n", type=int, help="materialize the indices 0 .. N-1")
    which.add_argument("--all", action="store_true",
                       help="materialize the indices 0 .. emit_n-1, with emit_n from the benchmark's run_policy.json")
    ap.add_argument("--force", action="store_true", help="regenerate instances that are already on disk")
    a = ap.parse_args(argv)

    bench_dir = paths.benchmark_dir(a.slug)
    if not bench_dir.is_dir():
        raise SystemExit(f"no benchmark folder {bench_dir}")
    if a.ids:
        indices = read_ids(a.ids)
    elif a.all:
        n = json.loads((bench_dir / "run_policy.json").read_text(encoding="utf-8")).get("emit_n")
        if not isinstance(n, int) or n <= 0:
            raise SystemExit(f"{bench_dir / 'run_policy.json'} has no positive emit_n; use --n or --ids")
        indices = list(range(n))
    else:
        if a.n <= 0:
            raise SystemExit("--n must be positive")
        indices = list(range(a.n))

    generate_instance = load_generator(bench_dir)
    root = paths.ensure(paths.INSTANCES / a.slug / "_cmp")
    print(f"[materialize] {a.slug}: {len(indices)} instance(s) -> {root}")

    counts = {"ok": 0, "present": 0, "failed": 0}
    for done, index in enumerate(indices, 1):
        status, detail = materialize_one(generate_instance, root, index, force=a.force)
        counts[status] += 1
        if status == "failed":
            print(f"  instance_{index}: FAILED -- {detail}", file=sys.stderr)
        elif detail:
            print(f"  instance_{index}: {detail}", file=sys.stderr)
        if done % 100 == 0 and done < len(indices):
            print(f"  {done}/{len(indices)} ...")

    print(f"[materialize] {counts['ok']} written, {counts['present']} already on disk, "
          f"{counts['failed']} failed")
    if counts["failed"]:
        print("  A failed instance is not on disk; emit_tasks.py will not emit a task for it.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
