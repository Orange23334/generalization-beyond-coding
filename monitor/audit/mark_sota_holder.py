#!/usr/bin/env python3
r"""Who holds the top of each benchmark -- an agent, or a plain model.

The two input files are written by a separate per-benchmark review (a first reader's verdict on
whether the recorded comparator is the strongest published result, and a second reader's check of
every "not the strongest" call). No script in this folder produces them, so the driver keeps this
stage off unless it is named.

A recorded comparator that is not the strongest published result is NOT, by itself, a reason to
drop a benchmark. A comparator does not have to be THE state of the art. It has to be an agent, it
has to be plausibly stronger than a coding agent, and the comparison has to mean something. A
benchmark whose top is held by a BETTER multi-agent system than the recorded one still has a real
opponent on it; the fix is to point at the better one.

What does disqualify a benchmark is a top held by a PLAIN FRONTIER MODEL, not by any agent. There
is no scaffolding advantage to measure on such a benchmark: beating the model proves nothing about
multi-agent systems, and losing to it says nothing about what scaffolding buys.

So this records one fact per benchmark -- `sota_holder.is_agent` -- and lets the tier use it.

Inputs, each a JSON list with one object per benchmark:
  <checked.json>    benchmark, refuted, reason, stronger_is_an_agent, corrected_sota
  <verdicts.json>   benchmark, is_sota ("yes" | "cannot establish" | anything else = not the top),
                    why, stronger_method, stronger_score, stronger_source, stronger_is_an_agent,
                    frame_note

    python mark_sota_holder.py <checked.json> <verdicts.json>            # dry run
    python mark_sota_holder.py <checked.json> <verdicts.json> --apply
"""
import collections, glob, json, os, sys
import config

D = config.D
VERSION = "sotaholder1"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    apply = "--apply" in sys.argv
    if len(args) < 2:
        print("usage: mark_sota_holder.py <not_sota_checked.json> <sota_verdicts.json> [--apply]",
              file=sys.stderr)
        return 1
    checked = {v["benchmark"]: v for v in json.load(open(args[0]))}
    judged = {v["benchmark"]: v for v in json.load(open(args[1]))}

    stat, files, shown = collections.Counter(), {}, []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        name = d.get("benchmark")
        j = judged.get(name)
        if not j:
            continue
        c = checked.get(name)
        stat["benchmarks judged"] += 1

        if j["is_sota"] == "yes":
            d["sota_holder"] = {"is_agent": True, "holder": "our recorded comparator",
                                "why": j.get("why", "")[:400], "version": VERSION}
            stat["our comparator is the top, and it is an agent"] += 1
        elif j["is_sota"] == "cannot establish":
            d["sota_holder"] = {"is_agent": None, "holder": None,
                                "why": "the top of this benchmark could not be established: "
                                       + j.get("why", "")[:340], "version": VERSION}
            stat["top could not be established"] += 1
        else:
            # A "not the SOTA" call that the second reader refuted leaves our comparator standing.
            if c and c.get("refuted") is True:
                d["sota_holder"] = {"is_agent": True, "holder": "our recorded comparator",
                                    "why": "a claim that something beats it did not survive "
                                           "checking: " + str(c.get("reason"))[:320],
                                    "version": VERSION}
                stat["a challenge to our comparator was refuted; it stands"] += 1
            else:
                # The second reader's read of what holds the top wins where it disagrees -- it
                # opened the papers with the first reader's claim in hand.
                agent = (c or {}).get("stronger_is_an_agent")
                if agent is None:
                    agent = j.get("stronger_is_an_agent")
                d["sota_holder"] = {
                    "is_agent": bool(agent),
                    "holder": j.get("stronger_method"),
                    "score": j.get("stronger_score"),
                    "source": j.get("stronger_source"),
                    "correction": (c or {}).get("corrected_sota") or "",
                    "why": ((c or {}).get("reason") or j.get("why", ""))[:400],
                    "frame_note": j.get("frame_note", "")[:220],
                    "version": VERSION,
                }
                if agent:
                    stat["topped by a STRONGER AGENT -- the opponent is real, we named the wrong one"] += 1
                else:
                    stat["topped by a PLAIN MODEL -- no scaffold advantage exists here"] += 1
                    shown.append((str(name)[:34], str(j.get("stronger_method"))[:30],
                                  str(j.get("stronger_score"))[:18]))
        files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:66} {v}")
    print(f"\n  topped by a plain model — these have no multi-agent advantage to measure:")
    for b, m, s in sorted(shown):
        print(f"    {b:36}{m:32}{s}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["sota_holder_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")
    return 0


if __name__ == "__main__":
    sys.exit(main())
