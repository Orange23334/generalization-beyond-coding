#!/usr/bin/env python3
r"""Judge per row, not per paper, whether a row is a model, a single agent or a multi-agent system.

A sentence that describes the paper's own system ("we introduce a multi-agent system") is not evidence
about the baselines listed in the same results table. A row keeps the type `multi_agent` only when its
evidence names the method, or when the row is the paper's own system.

Two passes, cheapest first.

  MECHANICAL. A row whose name is a model or a classical baseline (`GPT-4`, `Llama3-8b`, `Google
  Translate`, `Human`, `BM25`) is typed `model`. The name is the evidence and no judge is needed.

  JUDGED. Every other row is re-read from the paper that reports that row, and the answer must quote
  a sentence about that method.

    python verify_method_type.py --estimate
    python verify_method_type.py --apply
    python verify_method_type.py --unknown --apply    # the same judgment for rows that have no type yet
"""
import os, re, sys, json, glob, time, hashlib, threading, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config
from render_leaderboard import status

litellm.drop_params = True
D = config.D
VERSION = "mt2"
LLMC = f"{D}/_llm_cache"
FT = f"{D}/_p2_fulltext"
GW = config.api_keys()
BASE = config.BASE
MINI = config.MODEL_SMALL
_lk = threading.Lock(); _gk = [0]; usage = [0, 0]

# Names that are models or classical baselines. They have no agent architecture; a results table
# lists them because they are what the paper's system is compared against.
MODEL_NAME = re.compile(
    r'^\s*(gpt[-\s.]?[0-9o]|o[134]\b|chatgpt|claude|gemini|palm|bard|llama|qwen|mistral|mixtral|'
    r'deepseek|phi[-\s]?[0-9]|yi[-\s]?[0-9]|glm|vicuna|alpaca|falcon|command[-\s]?r|grok|nova|'
    r'kimi|ernie|baichuan|internlm|olmo|gemma|davinci|curie|babbage|ada\b|text-|turbo|'
    r'google\s+translate|deepl|bing\s+translate|human|random|majority|chance|baseline\b|'
    r'bm25|tf[-\s]?idf|word2vec|glove|bert|roberta|deberta|t5\b|flan|bart|electra|xlnet|'
    r'tapas|tapex|sentence[-\s]?bert|sbert|ada[-\s]?002|e5[-\s]|bge[-\s]|contriever)',
    re.I)


def _ck(*p):
    return hashlib.sha1("||".join(str(x) for x in p).encode()).hexdigest()[:20]


def cache_get(k):
    try:
        return json.load(open(f"{LLMC}/{k}.json"))
    except Exception:
        return None


def cache_put(k, v):
    try:
        json.dump(v, open(f"{LLMC}/{k}.json", "w"), ensure_ascii=False)
    except Exception:
        pass


def llm(prompt, maxtok=320):
    last = None
    for a in range(5):
        with _lk:
            k = GW[_gk[0] % len(GW)]; _gk[0] += 1
        try:
            r = litellm.completion(model=MINI, api_key=k, api_base=BASE, timeout=90,
                                   messages=[{"role": "user", "content": prompt}], max_tokens=maxtok)
            with _lk:
                usage[0] += r.usage.prompt_tokens; usage[1] += r.usage.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            last = str(e); time.sleep(min(2 ** a, 20))
    raise RuntimeError(str(last)[:80])


def jparse(s):
    m = re.search(r"\{.*\}", str(s or ""), re.S)
    try:
        return json.loads(m.group()) if m else None
    except Exception:
        return None


def toks(s):
    return {w for w in re.split(r'[^A-Za-z0-9]+', str(s).lower()) if len(w) > 2}


STOP = {"the", "and", "for", "with", "our", "ours", "using", "based", "model", "agent", "system",
        "gpt", "llm", "method", "approach", "framework", "large", "language"}


def evidence_names_method(method, evidence):
    """Does the quote mention the thing it is evidence about?"""
    m = toks(method) - STOP
    return bool(m and (m & toks(evidence)))


P = """What KIND of system is this row of a results table?

  method:  {method}
  the paper that reports it: {paper}
  windows from that paper mentioning the name:

{windows}

  model        a plain model or a prompting setup over one. GPT-4, Llama-3, Google Translate, a
               fine-tuned encoder, a retrieval baseline. No agent architecture.
  single_agent one agent with tools, memory or a reasoning loop. ReAct, a tool-using assistant.
  multi_agent  TWO OR MORE agents that communicate with each other -- roles, a debate, a
               planner/worker split, a pipeline of distinct agents exchanging messages.

The row you are asked about may be a BASELINE the paper compared against rather than the system
the paper proposes. A paper introducing a multi-agent system lists plain models beside it; a
sentence describing the paper's own system says nothing about those rows. Judge `{method}` and
nothing else.

Reply with JSON only:
{{"kind": "model" | "single_agent" | "multi_agent" | "unclear",
  "quote": "<a sentence from the windows that is ABOUT {method}, copied exactly; null if none>",
  "n_agents": <integer or null>}}"""


def windows(arxiv, method, n=3, w=700):
    """Passages of the paper that mention the method by name."""
    p = f"{FT}/{arxiv}.txt"
    if not arxiv or not os.path.exists(p):
        return None
    try:
        txt = open(p, errors="ignore").read()
    except Exception:
        return None
    stem = re.sub(r'\s*\([^)]*\)\s*$', '', str(method)).strip()
    if len(stem) < 3:
        return None
    out, seen = [], 0
    for m in re.finditer(re.escape(stem), txt, re.I):
        if m.start() < seen:
            continue
        out.append(txt[max(0, m.start() - w // 3): m.start() + w])
        seen = m.start() + w
        if len(out) >= n:
            break
    return "\n---\n".join(out) if out else None


def judge(method, paper, arxiv):
    win = windows(arxiv, method)
    if not win:
        return {"kind": None, "why": "the paper never names this method"}
    ck = _ck("mtype", VERSION, method, arxiv, hashlib.sha1(win.encode()).hexdigest()[:12])
    got = cache_get(ck)
    if got is None:
        try:
            got = jparse(llm(P.format(method=str(method)[:60], paper=str(paper)[:90],
                                      windows=win[:5000]))) or {}
        except Exception:
            return None
        if got.get("kind"):
            cache_put(ck, got)
    return got


def main():
    apply = "--apply" in sys.argv
    # `--unknown` applies the same judgment to rows that have no type yet: an untyped row is barred
    # from being a comparator just as a `model` row is. Same prompt, same windows, same rule that
    # the answer must quote a sentence about this method; only the input set differs.
    unknown_mode = "--unknown" in sys.argv
    mech, jobs, files = [], [], {}
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        for r in d.get("leaderboard") or []:
            kind = r.get("method_type_verified") or r.get("method_type")
            if unknown_mode:
                if kind not in (None, "", "unknown"):
                    continue
                if status(r)[0] != "clean":
                    continue          # an unclassified row with no verified score changes nothing
            elif kind != "multi_agent":
                continue
            m = str(r.get("method") or "").strip()
            ev = str(r.get("method_type_evidence") or "")
            if not unknown_mode and evidence_names_method(m, ev):
                continue                      # the quote is about this method; leave it
            if unknown_mode and not m:
                continue                      # a nameless row cannot be classified
            if MODEL_NAME.match(m):
                mech.append((f, d, r)); continue
            # The paper's own system may be described without its name repeated in that sentence.
            from render_leaderboard import band, defining_role
            if band(r) == "defining" and defining_role(r) == "own":
                continue
            jobs.append((f, d, r))

    print(f"{len(mech)} rows demoted mechanically (the name is a model)")
    print(f"{len(jobs)} rows to re-read from their own paper")
    print(f"estimate ${len(jobs)*3000/1e6*0.75 + len(jobs)*100/1e6*4.5:.2f}")
    if "--estimate" in sys.argv:
        return
    config.require_endpoint()
    config.api_key()

    stat = collections.Counter()
    for f, d, r in mech:
        r["method_type_was"] = {"kind": r.get("method_type_verified") or r.get("method_type"),
                                "evidence": r.get("method_type_evidence"),
                                "n_agents": r.get("n_agents")}
        r["method_type_verified"] = "model"
        r["method_type_evidence"] = (
            f"`{r.get('method')}` is a model, not a system with an agent architecture."
            + (" The row had no classification at all before this."
               if (r["method_type_was"] or {}).get("kind") in (None, "", "unknown")
               else " The multi-agent evidence on this row was a sentence about the paper's own "
                    "system."))
        r["n_agents"] = None
        stat["mechanical -> model"] += 1
        files[f] = d

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(judge, r.get("method"), r.get("paper"), r.get("arxiv")): (f, d, r)
                for f, d, r in jobs}
        for fu in as_completed(futs):
            f, d, r = futs[fu]
            try:
                o = fu.result() or {}
            except Exception:
                stat["error"] += 1; continue
            kind = o.get("kind")
            if kind is None:
                # The paper does not name the method, so nothing in it can be evidence about it.
                r["method_type_was"] = {"kind": "multi_agent",
                                        "evidence": r.get("method_type_evidence")}
                # "unknown", not None: readers take `method_type_verified or method_type`, so an empty
                # verdict would fall back to the raw extraction, which is the claim being withdrawn.
                r["method_type_verified"] = "unknown"
                r["method_type_evidence"] = o.get("why") or "the paper never names this method"
                r["n_agents"] = None
                stat["paper never names it -> unknown"] += 1
                files[f] = d
                continue
            q = str(o.get("quote") or "").strip()
            # The verdict must carry its own evidence: a multi_agent answer whose quote is not about
            # this method is not accepted.
            if kind == "multi_agent" and not evidence_names_method(r.get("method"), q):
                stat["said multi_agent but could not quote a sentence about it"] += 1
                kind = "unclear"
            if kind == "unclear":
                r["method_type_was"] = {"kind": "multi_agent",
                                        "evidence": r.get("method_type_evidence")}
                r["method_type_verified"] = "unknown"
                r["method_type_evidence"] = "re-read: could not establish the kind from this paper"
                r["n_agents"] = None
            else:
                r["method_type_was"] = {"kind": "multi_agent",
                                        "evidence": r.get("method_type_evidence"),
                                        "n_agents": r.get("n_agents")}
                r["method_type_verified"] = kind
                r["method_type_evidence"] = q[:300]
                r["n_agents"] = o.get("n_agents") if kind == "multi_agent" else None
            stat[f"re-read -> {kind}"] += 1
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:56} {v}")
    print(f"\ntokens in/out {usage[0]}/{usage[1]} | "
          f"${usage[0]/1e6*0.75 + usage[1]/1e6*4.5:.2f}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["method_type_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"written to {len(files)} records")
    else:
        print("dry run; pass --apply to write")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
