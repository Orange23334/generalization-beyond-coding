#!/usr/bin/env python3
"""Sort the untracked names into benchmarks, duplicates of ours, and things that are not benchmarks.

The harvest (`find_missing_benchmarks.py`) returns the names announced in citing papers' titles.
Their number is not a count of missing benchmarks: many share a stem with something already
tracked and need disambiguating, and the list also holds evaluation toolkits (VLMEvalKit), methods
(LLatrieval), world models (WebWorld) and testbeds, all of which announce themselves in the same
title shape.

Every candidate is judged, not just the well-cited ones. Ranking by citations would drop exactly
the most recent benchmarks, which are the ones most likely to already carry a multi-agent result:
a benchmark published this year has few citations by construction.

Cheap by design: the decision needs only the title and the abstract, so candidates go in batches,
and the expensive question -- does a reproducible multi-agent system exist on it -- is left to the
audit pipeline, which is what that pipeline is for.
"""
import os, re, sys, json, glob
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config
sys.path.insert(0, str(config.HERE))
from _audit_t1_v3 import distinctive                              # noqa: E402

litellm.drop_params = True
D = config.D
BASE = config.BASE
MINI = config.MODEL_SMALL
KEYS = config.api_keys()
VERSION = "cm2"   # cm2: title+abstract, and near-matches filtered by distinctiveness
BATCH = 12   # smaller: each entry now carries an abstract

P = """Each entry below is a name taken from a paper's title, with that paper's title and abstract.

{items}

For each, decide two things.

1. `kind` -- what the named thing IS:
     benchmark   -- an evaluation dataset/environment/suite that systems are scored on
     toolkit     -- an evaluation harness or library, not a task set (VLMEvalKit, FreeEval)
     method      -- a technique, model, agent or framework (LLatrieval, WebWorld)
     unclear     -- the title does not settle it

2. `domain` -- for a benchmark only, one of:
     web_gui | computer_use | tool_use | science | medical | finance | legal | math_reasoning |
     nlp_qa | retrieval_rag | multimodal | embodied_robotics | games | security | coding | other

   `coding` means the tasks ARE programming (repair a repo, pass unit tests). A benchmark whose
   tasks are scientific or clerical but that happens to be solved by writing code is NOT coding.

Some lines carry "possibly the same as:" followed by names we already track. Set `same_as` to the
one it is genuinely the same benchmark as, or null. A variant, a subset, or a different benchmark
that merely shares a stem is NOT the same -- say null and let the name stand on its own.

Return ONLY JSON:
{{"items": [{{"name": string, "kind": string, "domain": string|null, "same_as": string|null}}]}}"""


def llm(prompt, maxtok=3000):
    last = None
    for k in KEYS * 3:
        try:
            return litellm.completion(model=MINI, api_key=k, api_base=BASE, timeout=180,
                                      messages=[{"role": "user", "content": prompt}],
                                      max_tokens=maxtok).choices[0].message.content
        except Exception as e:
            last = str(e)
    raise RuntimeError(f"LLM failed: {last[:150]}")


def main():
    d = json.load(open(f"{D}/_missing_benchmarks.json"))
    tracked = {}
    for f in glob.glob(f"{D}/_v3_audit/*.json"):
        try: x = json.load(open(f))
        except Exception: continue
        short = re.split(r'[(（:]', x.get("benchmark", ""))[0].strip()
        tracked[re.sub(r'[^a-z0-9]', '', short.lower())] = short
        for a in (x.get("aliases") or []):
            tracked.setdefault(re.sub(r'[^a-z0-9]', '', a.lower()), a)
    tracked.pop("", None)
    path = f"{D}/_missing_classified.json"
    have = json.load(open(path)) if os.path.exists(path) else {}
    todo = [(k, v) for k, v in d.items() if have.get(k, {}).get("version") != VERSION]
    print(f"{len(d)} candidates, {len(todo)} to classify\n")

    def near(k):
        # Match on the DISTINCTIVE part only. Suggesting a tracked name because both end in
        # "bench" leads the model to agree that unrelated benchmarks are the tracked one.
        kd = distinctive(k)
        if not kd:
            return []
        out = []
        for kk, t in tracked.items():
            td = distinctive(kk)
            if not td or td == kd:
                continue
            if (td in kd or kd in td) and min(len(td), len(kd)) >= 5:
                out.append(t)
        return out[:4]

    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]

    def run(batch):
        lines = []
        for k, v in batch:
            n = near(k)
            lines.append(
                f"- {v['name']}\n    title: {v['title'][:150]}\n"
                f"    abstract: {(v.get('abstract') or '(none)')[:500]}"
                + (f"\n    possibly the same as: {', '.join(n)}" if n else ""))
        try:
            o = json.loads(re.search(r'\{.*\}', llm(P.format(items="\n".join(lines))), re.S).group(0))
        except Exception:
            return []
        by = {re.sub(r'[^a-z0-9]', '', str(x.get("name", "")).lower()): x
              for x in (o.get("items") or []) if isinstance(x, dict)}
        out = []
        for k, v in batch:
            x = by.get(k) or by.get(re.sub(r'[^a-z0-9]', '', v["name"].lower()))
            if x:
                out.append((k, {"version": VERSION, "name": v["name"], "kind": x.get("kind"),
                                "domain": x.get("domain"), "same_as": x.get("same_as"),
                                "n_our_graphs": v["n_our_graphs"], "citations": v.get("citations"),
                                "year": v.get("year"), "arxiv": v.get("arxiv"),
                                "title": v["title"]}))
        return out

    # Stop here when no endpoint or key is configured: inside the worker threads a failed call is
    # caught and the batch is silently left unclassified.
    config.require_endpoint()
    config.api_key()

    done = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(run, b) for b in batches]):
            for k, r in fut.result():
                have[k] = r
            done += 1
            if done % 20 == 0:
                print(f"  {done}/{len(batches)} batches", flush=True)
    json.dump(have, open(path, "w"), indent=1, ensure_ascii=False)
    kinds = Counter(v.get("kind") for v in have.values())
    print(f"\n{len(have)} classified: {dict(kinds)}")
    bench = [v for v in have.values() if v.get("kind") == "benchmark" and not v.get("same_as")]
    print(f"genuinely untracked benchmarks: {len(bench)}")
    print("  by domain:", dict(Counter(v.get("domain") for v in bench).most_common()))
    noncoding = [v for v in bench if v.get("domain") not in ("coding", None)]
    print(f"  non-coding: {len(noncoding)}")
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
