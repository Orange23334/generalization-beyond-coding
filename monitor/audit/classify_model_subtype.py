#!/usr/bin/env python3
r"""Sub-type the rows typed `model`, because that bucket holds several different things.

`verify_method_type.py` sorts every row into model / single_agent / multi_agent, and its prompt
defines the first as *"a plain model or a prompting setup over one. GPT-4, Llama-3, Google
Translate, a fine-tuned encoder, a retrieval baseline. No agent architecture."*

That definition is correct for the question it answers -- **is there an agent architecture** -- and
it is the wrong input for the two places `model` is consumed:

  tier M          "the strongest published result here is a plain model, so no scaffolding
                  advantage exists to measure". A retrieval pipeline, a paper's own long-context
                  model or an intervention on the model's activations is not a plain model, and a
                  benchmark topped by one of them has scaffolding advantage to measure.

  scaffold gain   the subtrahend is meant to be a GENERAL frontier model, not a fine-tuned
                  specialist. `tier_by_run_value.py` narrows it with its own `FRONTIER` name test.

Most `model` rows are named systems, and a name test cannot say what those are. The paper can:
most of these rows carry a `method_type_evidence` quote taken from the paper when the type was
first judged. So this re-reads nothing: name, paper title, and the sentence already on the record.

`method_kind` is NOT changed. The split the rest of the pipeline is built on stays as it is, and
this adds `model_subtype` beside it, set only where the kind is `model`:

  frontier      a general model anyone can call: GPT-4, Llama-3-70B, Gemini. The only value that
                should ever satisfy "a plain model holds the top".
  fine_tuned    trained or adapted for this task -- SFT, DPO, LoRA, a domain model. The weights
                are the contribution.
  steering      an intervention on the model itself or its activations: ReFT, SAE steering,
                activation addition, probing. Neither a bare model nor a scaffold around one.
  retrieval     a retrieval or RAG pipeline. Structure around the model, just not agentic.
  task_specific a non-LLM or purpose-built architecture: a GNN, BERT, XGBoost.
  prompting     a prompting technique over a general model: CoT, self-consistency, few-shot.

    python classify_model_subtype.py            # dry run
    python classify_model_subtype.py --apply
    python classify_model_subtype.py --apply --limit=200
"""
import collections, glob, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import litellm
import config

D = config.D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LLMC = f"{D}/_llm_cache"
VERSION = "msub2"  # part of the cache key; stored on each row as `model_subtype_version`

from render_leaderboard import method_kind                                  # noqa: E402
from verify_method_type import MINI, BASE, GW, cache_get, cache_put, jparse  # noqa: E402

litellm.drop_params = True
_lk = threading.Lock()
_gk = [0]
usage = [0, 0]

SUBTYPES = ("frontier", "fine_tuned", "steering", "retrieval", "task_specific", "prompting")

P = """A results-table row was judged to have no agent architecture. Say which kind it is.

  method: {method}
  reported by: {paper}
  what the paper says about it: {quote}

  frontier       a general model anyone can call as-is: GPT-4, Llama-3-70B, Gemini, Qwen-72B.
                 Nothing was trained, added or wrapped around it for this task.
  fine_tuned     trained or adapted for the task -- SFT, DPO, LoRA, a domain-specific model. The
                 weights are what the paper contributes.
  steering       an intervention INSIDE the model: activation steering, ReFT, sparse autoencoders,
                 probing, representation editing. Not a wrapper, not a bare model.
  retrieval      a retrieval or RAG pipeline around a model.
  task_specific  a purpose-built or non-LLM architecture: a GNN, BERT/T5 encoder, XGBoost, a
                 classical baseline.
  prompting      a prompting technique over a general model: chain-of-thought, self-consistency,
                 few-shot, a judge prompt.

A model called by its plain name with a size or a version is `frontier`. If the sentence describes
something the PAPER BUILT, it is not `frontier` whatever model sits underneath.

Answer `unclear` rather than guess. The sentence is the evidence; if it does not say what the thing
IS, no amount of plausibility about the name substitutes for it. A first pass guessed `prompting`
for `Specter2 (no finetuning)` -- a sentence encoder whose name says it was not tuned -- on the
words "manual prompt adjustment", and gave the same method two different answers on two rows. If
your `why` would contain "likely", "probably" or "appears to", the answer is `unclear`.

Reply with JSON only:
{{"subtype": "frontier"|"fine_tuned"|"steering"|"retrieval"|"task_specific"|"prompting"|"unclear",
  "why": "<up to 12 words, grounded in the name or the sentence>"}}"""


def _ck(*p):
    import hashlib
    return "msub_" + hashlib.sha1("||".join(str(x) for x in p).encode()).hexdigest()[:20]


def llm(prompt, maxtok=120):
    last = None
    for a in range(5):
        with _lk:
            k = GW[_gk[0] % len(GW)]
            _gk[0] += 1
        try:
            r = litellm.completion(model=MINI, api_key=k, api_base=BASE, timeout=60,
                                   messages=[{"role": "user", "content": prompt}],
                                   max_tokens=maxtok)
            with _lk:
                usage[0] += r.usage.prompt_tokens
                usage[1] += r.usage.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            last = str(e)
            time.sleep(min(2 ** a, 20))
    raise RuntimeError(str(last)[:80])


def judge(method, paper, quote):
    ck = _ck(VERSION, MINI, method[:60], paper[:60], (quote or "")[:200])
    got = cache_get(ck)
    if got is None:
        got = jparse(llm(P.format(method=str(method)[:60], paper=str(paper)[:90],
                                  quote=(str(quote or "")[:400] or "(no sentence recorded)")))) or {}
        if got.get("subtype"):
            cache_put(ck, got)
    return got


def main():
    apply = "--apply" in sys.argv
    limit = next((int(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--limit=")), None)

    jobs, files = [], {}
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        files[f] = d
        for r in d.get("leaderboard") or []:
            if method_kind(r) != "model" or not r.get("method"):
                continue
            if r.get("model_subtype") and r.get("model_subtype_version") == VERSION:
                continue
            jobs.append((f, r, str(r["method"]), str(r.get("paper") or d.get("resolved_paper") or ""),
                         r.get("method_type_evidence")))
    if limit:
        jobs = jobs[:limit]
    print(f"  {len(jobs)} model row(s) to classify")

    stat, shown = collections.Counter(), []
    touched = set()
    config.require_endpoint()
    config.api_key()
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(judge, m, p, q): (f, r, m) for f, r, m, p, q in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            f, r, m = futs[fu]
            try:
                got = fu.result()
            except Exception as e:
                stat[f"call failed: {type(e).__name__}"] += 1
                continue
            sub = str(got.get("subtype") or "").strip()
            if sub not in SUBTYPES:
                stat["unclear"] += 1
                continue
            r["model_subtype"] = sub
            r["model_subtype_why"] = str(got.get("why") or "")[:90]
            r["model_subtype_version"] = VERSION
            stat[sub] += 1
            touched.add(f)
            if sub != "frontier" and len(shown) < 14:
                shown.append((m[:30], sub, str(got.get("why") or "")[:46]))
            if i % 500 == 0:
                print(f"    {i}/{len(jobs)} | tokens {usage[0]}/{usage[1]}", flush=True)

    for k, v in stat.most_common():
        print(f"  {k:24}{v}")
    print("\n  not a plain model after all — these are what tier M was excluding benchmarks over:")
    for m, s, w in shown:
        print(f"    {m:32}{s:14}{w}")
    price = usage[0] / 1e6 * 0.15 + usage[1] / 1e6 * 0.60
    print(f"\n  tokens in/out {usage[0]}/{usage[1]} | ~${price:.2f}")

    if apply:
        for f in touched:
            files[f].setdefault("provenance", {})["model_subtype_version"] = VERSION
            json.dump(files[f], open(f, "w"), ensure_ascii=False, indent=1)
        print(f"  written to {len(touched)} records")
    else:
        print("  dry run; pass --apply to write")


if __name__ == "__main__":
    main()
