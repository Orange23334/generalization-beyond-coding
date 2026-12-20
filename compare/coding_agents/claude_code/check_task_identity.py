#!/usr/bin/env python3
"""Are the task directories a second coding agent runs the ones the first agent's records ran?

The second configuration changes only the agent and the model, so its task directories must be the task
directories of the Codex runs. A task manifest records, per task name:

  digest          Harbor's content digest of the task directory (the value a job's lock.json records;
                  Harbor 0.20.0 and 0.21.0 compute it with the same code). A list: every digest that counts
                  as the same task.
  prompt_sha256   sha256 of the prompt the agent receives (instruction.md, trailing newlines stripped)

Subcommands (run with the Python that runs Harbor, which the digest needs; Python >= 3.8):

  manifest --tasks-dir DIR --out FILE [--slug S] [--rule digest|prompt]
                                   record digest and prompt hash of every task directory under DIR
  check    --tasks-dir DIR --manifest FILE [--slug S] [--rule digest|prompt]
                                   verify DIR/<task> for every task of the manifest: digest (rule "digest") or
                                   prompt (rule "prompt"); prints a summary line, exit 1 on any mismatch or
                                   missing directory
  check    --all --root DIR --manifest FILE
                                   the same for every benchmark of the manifest, DIR/<slug> each
  prompt-of-trial TRIAL_DIR        sha256 of the prompt a recorded Codex trial received (its rollout's first user
                                   message), for comparing a record with a task directory

Data files (environment/data) are part of the digest: a directory without them does not match.
"""
import argparse
import glob
import hashlib
import json
import os
import sys


def sha(s):
    return hashlib.sha256(s.encode("utf-8") if isinstance(s, str) else s).hexdigest()


def prompt_sha(text):
    return sha(text.rstrip("\n"))


def harbor_digest(d):
    from pathlib import Path
    from harbor.publisher.packager import Packager
    return Packager.compute_content_hash(Path(d))[0]


def instruction_text(d):
    # As Harbor reads it (Path.read_text: UTF-8, universal newlines).
    with open(os.path.join(d, "instruction.md"), encoding="utf-8") as fh:
        return fh.read()


def received_prompt(trial):
    """The prompt a recorded Codex trial received: its rollout's first user message that is not an <...> block."""
    for f in sorted(glob.glob(os.path.join(trial, "agent", "sessions", "**", "rollout-*.jsonl"), recursive=True)):
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                p = o.get("payload") or {}
                if o.get("type") == "response_item" and p.get("type") == "message" and p.get("role") == "user":
                    txt = "".join(c.get("text") or "" for c in p.get("content") or [] if isinstance(c, dict))
                    if txt and not txt.lstrip().startswith("<"):
                        return txt
                if o.get("type") == "event_msg" and p.get("type") == "user_message" and p.get("message"):
                    return p["message"]
    return None


def build_manifest(a):
    names = sorted(n for n in os.listdir(a.tasks_dir) if os.path.isfile(os.path.join(a.tasks_dir, n, "task.toml")))
    if not names:
        sys.exit("no task directories under %s" % a.tasks_dir)
    slug = a.slug or os.path.basename(os.path.abspath(a.tasks_dir))
    ents = {}
    for n in names:
        d = os.path.join(a.tasks_dir, n)
        ents[n] = {"digest": [harbor_digest(d)], "prompt_sha256": prompt_sha(instruction_text(d))}
    doc = {"rows": {}}
    if os.path.exists(a.out):
        doc = json.load(open(a.out))
    doc.setdefault("rows", {})[slug] = {"rule": a.rule or "digest", "n": len(ents), "tasks": ents}
    json.dump(doc, open(a.out, "w"), indent=1)
    print("%s: %d tasks recorded in %s" % (slug, len(ents), a.out))
    return 0


def check_one(slug, row, tdir, rule=None):
    rule = rule or row["rule"]
    prompt_ids = set(row.get("prompt_rule_ids") or [])
    ok = bad = miss = 0
    problems = []
    for n, e in sorted(row["tasks"].items()):
        d = os.path.join(tdir, n)
        if not os.path.isfile(os.path.join(d, "task.toml")):
            miss += 1
            problems.append((n, "missing"))
            continue
        ps = prompt_sha(instruction_text(d))
        prompt_ok = ps == e["prompt_sha256"]
        if rule == "prompt" or n in prompt_ids:
            good = prompt_ok
            why = "prompt differs"
        else:
            dg = harbor_digest(d)
            good = dg in e["digest"] and (prompt_ok or not e["prompt_sha256"])
            why = "digest %s != recorded %s%s" % (dg[:12], (e["digest"][0] or "")[:12],
                                                  "" if prompt_ok else "; prompt differs")
        if good:
            ok += 1
        else:
            bad += 1
            problems.append((n, why))
    print("%-15s %-12s rule=%-6s ok %d/%d, mismatched %d, missing %d" % (slug, os.path.basename(tdir.rstrip("/")),
                                                                       rule, ok, len(row["tasks"]), bad, miss))
    for p in problems[:8]:
        print("    %s: %s" % p)
    return 0 if (bad == 0 and miss == 0) else 1


def do_check(a):
    rows = json.load(open(a.manifest))["rows"]
    if a.all:
        rc = 0
        for slug in rows:
            rc |= check_one(slug, rows[slug], os.path.join(a.root, slug))
        return rc
    slug = a.slug or os.path.basename(os.path.abspath(a.tasks_dir))
    if slug not in rows:
        sys.exit("no benchmark %r in %s (has: %s)" % (slug, a.manifest, ", ".join(sorted(rows))))
    return check_one(slug, rows[slug], a.tasks_dir, a.rule)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    m = sub.add_parser("manifest")
    m.add_argument("--tasks-dir", required=True)
    m.add_argument("--out", required=True, help="manifest file; an existing one gets this benchmark added or replaced")
    m.add_argument("--slug", help="benchmark name in the manifest (default: the folder name of --tasks-dir)")
    m.add_argument("--rule", choices=("digest", "prompt"), default=None)
    c = sub.add_parser("check")
    c.add_argument("--slug")
    c.add_argument("--tasks-dir")
    c.add_argument("--rule", choices=("digest", "prompt"), default=None,
                   help="override the benchmark's rule (prompt: compare only the prompt the agent receives)")
    c.add_argument("--all", action="store_true")
    c.add_argument("--root", help="with --all: the directory holding <slug> for every benchmark")
    c.add_argument("--manifest", required=True)
    p = sub.add_parser("prompt-of-trial")
    p.add_argument("trial")
    a = ap.parse_args()
    if a.cmd == "manifest":
        return build_manifest(a)
    if a.cmd == "check":
        if not (a.all and a.root) and not a.tasks_dir:
            ap.error("check needs --tasks-dir, or --all --root")
        return do_check(a)
    if a.cmd == "prompt-of-trial":
        rp = received_prompt(a.trial)
        print(prompt_sha(rp) if rp else "no prompt found in the trial's rollout")
        return 0 if rp else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
