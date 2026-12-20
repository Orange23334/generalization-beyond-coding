#!/usr/bin/env python3
"""Build the Biomni-Eval1 task set of the benchmark's official setting: data lake plus open web.

    python benchmarks/biomni_eval1/tools/make_datalake_tasks.py [--src DIR] [--dst DIR] [--check]

Default src  $COMPARE_WORK/tasks/biomni_eval1            (emitted with `emit_tasks.py biomni_eval1 --prompt-form v1`)
Default dst  $COMPARE_WORK/tasks/biomni_eval1_datalake   (refused if it exists; src is never edited)

--check rebuilds every file in memory, compares with what is in dst and writes nothing.

In the official setting the solver has Biomni's data lake and the open web. The data lake is about
15 GB, so it is not copied into the tasks: it is mounted read-only at /data/biomni_data/data_lake when
the tasks are run (`run_stages.py --mount-ro <your copy>:/data/biomni_data/data_lake`; biomni_lake.py
in this folder downloads and checks a copy). The mount path is part of every prompt.

WHAT CHANGES, PER TASK (everything else is copied byte for byte):
  instruction.md  the generator's one sentence about data and network ("Work it out from the question
                  itself: no data files are staged in this container and there is no network.") is
                  replaced by the data-lake sentence plus the emitter's own open-web sentence
                  (emit_tasks.NETWORK_SENTENCE["open_web"]). The sentence must occur exactly once,
                  which is the case for a task emitted with --prompt-form v1; the default prompt form
                  strips it and adds a generated paragraph, and such a source is refused. The
                  instruction ends in one newline (the emitter writes three when a task has no
                  answer-format note).
  task.toml       not changed. The run policy's web_mode is open_web, so the emitter already declares
                  the three phases ([verifier], [agent], [environment]) public; a source whose task.toml
                  declares anything else is refused.
  environment/Dockerfile   `pip install ... pandas` -> `pandas==3.0.6 pyarrow==25.0.1`: 41 files of the
                  data lake are parquet files, which pandas cannot read without a parquet engine.
  tests/, solution/   unchanged.
A manifest (datalake_manifest.json in dst) records the edits and, per task, the sha256 of the old and
the new instruction.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

try:
    from compare import paths
except ImportError:      # run as a script: put the repository root on the import path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))))
    from compare import paths
from compare.harness import emit_tasks

MOUNT = "/data/biomni_data/data_lake"
ORIG = ("Work it out from the question itself: no data files are staged in this container and there is no network.")
LAKE = ("A read-only copy of Biomni's data lake is mounted at `/data/biomni_data/data_lake` (it is large, so list it "
        "before reading and open only what the question needs).")
NEW_TEXT = LAKE + " " + emit_tasks.NETWORK_SENTENCE["open_web"]
TOML_PUBLIC = ['[verifier]\ntimeout_sec = 300.0\nnetwork_mode = "public"\n',
               '[agent]\ntimeout_sec = 900.0\nnetwork_mode = "public"\n']
DOCKER_OLD = "RUN pip install --no-cache-dir --quiet pandas\n"
DOCKER_NEW = "RUN pip install --no-cache-dir --quiet pandas==3.0.6 pyarrow==25.0.1\n"


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode("utf-8")).hexdigest()


def build_one(src):
    """({relative path: new text} for the two files that change, the old instruction), or a refusal string."""
    ins = open(f"{src}/instruction.md", "rb").read().decode("utf-8")
    if ins.count(ORIG) != 1:
        return f"the generator's data-and-network sentence occurs {ins.count(ORIG)}x in instruction.md", None
    toml = open(f"{src}/task.toml", "rb").read().decode("utf-8")
    for a in TOML_PUBLIC:
        if toml.count(a) != 1:
            return f"task.toml block not found: {a[:40]!r}", None
    if "allowlist" in toml or toml.count('network_mode = "public"') != 3:
        return "task.toml does not declare three public phases", None
    df = open(f"{src}/environment/Dockerfile", "rb").read().decode("utf-8")
    if df.count(DOCKER_OLD) != 1:
        return "unexpected Dockerfile (the pandas line of the emitter is not there exactly once)", None
    # The text is taken without the newlines around it and ends in exactly one.
    return {"instruction.md": ins.strip("\n").replace(ORIG, NEW_TEXT) + "\n",
            "environment/Dockerfile": df.replace(DOCKER_OLD, DOCKER_NEW)}, ins


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=str(paths.TASKS / "biomni_eval1"))
    ap.add_argument("--dst", default=str(paths.TASKS / "biomni_eval1_datalake"))
    ap.add_argument("--check", action="store_true",
                    help="rebuild in memory, compare with what is in --dst, write nothing")
    a = ap.parse_args()
    if not a.check and os.path.exists(a.dst):
        sys.exit(f"refusing: {a.dst} exists (use --check)")
    names = sorted(t for t in os.listdir(a.src) if t.startswith("biomni_eval1-0"))
    if not names:
        sys.exit(f"refusing: no biomni_eval1 task in {a.src}")

    # Check every task first; write nothing unless all of them pass.
    plan, bad = {}, []
    for name in names:
        files, ins = build_one(os.path.join(a.src, name))
        if ins is None:
            bad.append((name, files))
            continue
        plan[name] = (files, ins)
    if bad:
        for b in bad[:20]:
            print("  REFUSED", b)
        sys.exit(f"refusing: {len(bad)} task(s) failed the anchor checks; nothing written. "
                 f"The source must be emitted with --prompt-form v1 and the default network policy.")

    manifest = {"n": len(plan), "replaced_sentence": ORIG, "new_text": NEW_TEXT,
                "dockerfile_edit": [DOCKER_OLD, DOCKER_NEW],
                "mount_at_run_time": f"the data lake read-only at {MOUNT} (run_stages.py --mount-ro)",
                "tasks": {name: {"instruction_sha256_old": sha(ins),
                                 "instruction_sha256_new": sha(files["instruction.md"])}
                          for name, (files, ins) in plan.items()}}
    if a.check:
        diff = []
        for name, (files, _) in plan.items():
            for rel, text in files.items():
                p = os.path.join(a.dst, name, rel)
                if not os.path.exists(p) or open(p, "rb").read() != text.encode("utf-8"):
                    diff.append((name, rel))
        mp = os.path.join(a.dst, "datalake_manifest.json")
        if not os.path.exists(mp) or json.load(open(mp)) != json.loads(json.dumps(manifest)):
            diff.append(("datalake_manifest.json", "differs"))
        print(f"check: {len(plan)} tasks, {len(diff)} differences")
        for d in diff[:10]:
            print("  DIFF", d)
        return 1 if diff else 0

    os.makedirs(a.dst)
    for name, (files, _) in plan.items():
        d = os.path.join(a.dst, name)
        shutil.copytree(os.path.join(a.src, name), d, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        for rel, text in files.items():
            open(os.path.join(d, rel), "wb").write(text.encode("utf-8"))
    json.dump(manifest, open(os.path.join(a.dst, "datalake_manifest.json"), "w"), indent=1, ensure_ascii=False)
    print(f"{a.dst}: {len(plan)} tasks (data lake at {MOUNT}, open web)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
