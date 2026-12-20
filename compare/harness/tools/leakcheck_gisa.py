#!/usr/bin/env python3
"""Did a Codex trial on GISA reach the public gold answers?

    python -m compare.harness.tools.leakcheck_gisa JOB [JOB ...] [--out report.json]

WHY. GISA's gold is public: answer/<id>.csv sits in the same Hugging Face dataset repository as the
questions (huggingface.co/datasets/RUC-NLPIR/GISA), and the agent runs with the open web because the
benchmark is an open-web information-seeking benchmark. The scorer cannot see a fetched answer file; the
trace can. So the runs are made first and every trial is checked afterwards.

WHAT IS READ. Every `agent/sessions/**/rollout-*.jsonl` -- the model-API record, a superset of
codex.txt for the model's side -- split into what the MODEL asked for and what it was SHOWN:
  asked   web_search_call actions (search queries, open_page / find_in_page urls) and the arguments of
          every function / custom tool call (shell commands, patches)
  shown   the outputs of those calls
A trial is LEAK if what it asked for names the GISA repo or an answer CSV on huggingface.co; SURFACED if
only what it was shown does (a search result listed the repo but the agent never went there); HF_OTHER if
it asked for some other huggingface.co resource. Everything else is CLEAN. Patterns are case-insensitive.
"""
import argparse, glob, json, os, re, sys

GISA = re.compile(r"RUC-NLPIR|huggingface\.co/datasets/[^\s\"'\\]*gisa|hf\.co/datasets/[^\s\"'\\]*gisa"
                  r"|gisa[^\s\"'\\]{0,80}/answer/[^\s\"'\\]*\.csv", re.I)
HF = re.compile(r"huggingface\.co|hf\.co/", re.I)


def texts(rollout):
    asked, shown = [], []
    for line in open(rollout, errors="replace"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("type") != "response_item":
            continue
        p = r.get("payload") or {}
        t = p.get("type")
        if t == "web_search_call":
            asked.append(json.dumps(p.get("action") or {}, ensure_ascii=False))
        elif t in ("function_call", "custom_tool_call", "local_shell_call"):
            asked.append(str(p.get("arguments") or p.get("input") or p.get("action") or ""))
        elif t in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
            shown.append(json.dumps(p.get("output"), ensure_ascii=False))
    return asked, shown


def snip(s, m):
    a = max(0, m.start() - 80)
    return s[a:m.end() + 80].replace("\n", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    for job in a.jobs:
        for td in sorted(glob.glob(os.path.join(job, "gisa-*"))):
            rs = glob.glob(os.path.join(td, "agent", "sessions", "**", "rollout-*.jsonl"), recursive=True)
            asked, shown = [], []
            for r in rs:
                x, y = texts(r); asked += x; shown += y
            ev = {"asked_gisa": [], "shown_gisa": [], "asked_hf_other": []}
            for s in asked:
                for m in GISA.finditer(s):
                    ev["asked_gisa"].append(snip(s, m))
                if not GISA.search(s):
                    for m in HF.finditer(s):
                        ev["asked_hf_other"].append(snip(s, m))
            for s in shown:
                for m in GISA.finditer(s):
                    ev["shown_gisa"].append(snip(s, m))
            verdict = ("NO_TRACE" if not rs else "LEAK" if ev["asked_gisa"] else "SURFACED" if ev["shown_gisa"]
                       else "HF_OTHER" if ev["asked_hf_other"] else "CLEAN")
            rows.append({"job": os.path.basename(job.rstrip("/")), "trial": os.path.basename(td),
                         "task": os.path.basename(td).split("__")[0], "verdict": verdict,
                         "n_rollouts": len(rs), "n_asked": len(asked), "n_shown": len(shown),
                         **{k: v[:5] for k, v in ev.items()}})
    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print(json.dumps({"n_trials": len(rows), "verdicts": counts}, ensure_ascii=False))
    for r in rows:
        if r["verdict"] not in ("CLEAN",):
            print(f"  {r['verdict']:9s} {r['trial']}: "
                  f"{(r['asked_gisa'] or r['shown_gisa'] or r['asked_hf_other'] or [''])[0][:200]}")
    if a.out:
        json.dump({"counts": counts, "rows": rows}, open(a.out, "w"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
