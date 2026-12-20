#!/usr/bin/env python3
"""Input preparation and gold isolation for the jail (called by run.sh). No model call, no network.

    s1_jail_inputs.py ids <ids.json>
        print the instance ids, comma-separated. <ids.json> is a JSON list of ids, or an object with an
        "ids" list (the sample files of this repository).
    s1_jail_inputs.py prefix <questions.jsonl> <ids,comma> <tasks dir of the benchmark> <slug>
        assert that every picked question STARTS WITH the instruction.md of the emitted Harbor task of the
        same id, so the agent is asked what the coding agent was asked. Ids whose task folder is absent
        are reported, not refused.
    s1_jail_inputs.py strip <questions.jsonl> <questions.nogold.jsonl>
        write the question file the runner reads: id, question, output_names, answer_field and nothing else.
    s1_jail_inputs.py goldcheck <run dir> <questions.nogold.jsonl>
        refuse (exit 5) if a file directly under the run directory carries a gold-bearing field. The runner
        container mounts the run directory read-write (it is its HOME and holds its outputs), so any answer
        key in it is readable by the agent's own process even though it is fed the stripped file.
"""
import json, os, sys


def cmd_ids(path):
    d = json.load(open(path, encoding="utf-8"))
    ids = d["ids"] if isinstance(d, dict) else d
    assert isinstance(ids, list) and ids, "no ids in %s" % path
    print(",".join(str(i) for i in ids))


def cmd_prefix(src, ids, tasks, slug):
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(src) if l.strip()}
    absent = []
    for i in ids.split(","):
        r = rows[str(i)]
        p = f"{tasks}/{slug}-{int(i):05d}/instruction.md"
        if not os.path.isfile(p):
            absent.append(i)
            continue
        inst = open(p).read().strip()
        assert r["question"].startswith(inst), f"id {i}: the question does not start with its instruction.md"
    if absent:
        print(f"[s1_jail] note: no emitted task for {len(absent)} id(s) under {tasks}; prefix check skipped for them")
    print(f"[s1_jail] {len(ids.split(',')) - len(absent)} question(s) start with the coding agent's instruction")


def cmd_strip(src, dst):
    keep = ("id", "question", "output_names", "answer_field")
    n = 0
    with open(dst, "w") as o:
        for l in open(src):
            if not l.strip(): continue
            d = json.loads(l); row = {k: d[k] for k in keep if k in d}
            assert "question" in row and not ({"gold", "answer", "instance_result"} & set(row))
            o.write(json.dumps(row, ensure_ascii=False) + "\n"); n += 1
    print(f"[s1_jail] {n} questions, gold-stripped -> {dst}")


def cmd_goldcheck(run, ok):
    ok = os.path.realpath(ok)
    GOLD = {"gold", "answer", "instance_result", "answer_idx", "ideal", "label"}
    bad = []
    for name in sorted(os.listdir(run)):
        p = os.path.join(run, name)
        if not os.path.isfile(p) or os.path.realpath(p) == ok: continue
        if not name.endswith((".json", ".jsonl", ".csv", ".parquet")): continue
        try:
            d = json.loads(open(p, encoding="utf-8", errors="ignore").readline())
        except Exception:
            continue
        if isinstance(d, dict) and (GOLD & set(d)):
            bad.append((name, sorted(GOLD & set(d))))
    if bad:
        print("[s1_jail] REFUSING: gold-bearing files inside the mounted run dir:", file=sys.stderr)
        for n, f in bad:
            print("           " + os.path.join(run, n) + "  carries " + str(f), file=sys.stderr)
        print("           Move the source outside the run directory (a sibling path is enough) and pass that path", file=sys.stderr)
        print("           as the questions file. The runner mounts the run directory read-write and reads all of it.", file=sys.stderr)
        raise SystemExit(5)
    print("[s1_jail] run dir carries no gold-bearing file")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"ids": cmd_ids, "prefix": cmd_prefix, "strip": cmd_strip, "goldcheck": cmd_goldcheck}[cmd](*args)
