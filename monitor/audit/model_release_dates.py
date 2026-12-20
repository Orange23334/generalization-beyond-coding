#!/usr/bin/env python3
"""When was each model released?

A leaderboard row's date column answers "how old is this result". For a system that is a repository
the answer is the last push; for a row that is just a model -- `GPT-4o`, `Llama-3.1-70B`, `o3-mini`
-- there is no repository, and the honest date is when the model shipped. Without it those rows show
a dash and read as undated when they are the best-dated rows on the page.

Most distinct names in the `model` band are not models: `Ours`, `Closed Book`, `Retrieval based`,
`\\method`, `PIG-BM25`. A name only earns a date if it identifies a specific released model, at a
specific version. `GPT-4` does; `GPT` does not; `our fine-tuned Llama` does not.

    python model_release_dates.py --estimate
    python model_release_dates.py --apply
"""
import os, re, sys, json, glob, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config

litellm.drop_params = True
D = config.D
VERSION = "mrd1"
OUT = f"{D}/_model_dates.json"
LLMC = f"{D}/_llm_cache"
GW = config.api_keys()
BASE = config.BASE; MINI = config.MODEL_SMALL
_lk = threading.Lock(); _gk = [0]; usage = [0, 0]
BATCH = 20


def _ck(*p):
    return hashlib.sha1("||".join(str(x) for x in p).encode()).hexdigest()[:20]


def cache_get(k):
    f = f"{LLMC}/{k}.json"
    if os.path.exists(f):
        try: return json.load(open(f))
        except Exception: return None
    return None


def cache_put(k, v):
    try: json.dump(v, open(f"{LLMC}/{k}.json", "w"), ensure_ascii=False)
    except Exception: pass


def llm(prompt, maxtok=1400):
    last = None
    for a in range(5):
        with _lk: k = GW[_gk[0] % len(GW)]; _gk[0] += 1
        try:
            r = litellm.completion(model=MINI, api_key=k, api_base=BASE, timeout=90,
                                   messages=[{"role": "user", "content": prompt}], max_tokens=maxtok)
            with _lk: usage[0] += r.usage.prompt_tokens; usage[1] += r.usage.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            last = str(e); time.sleep(min(2 ** a, 20))
    raise RuntimeError(str(last)[:80])


P = """Each line below is a name taken from a results table in a research paper. Some name a
specific released model, commercial or open-weight. Most do not -- they are systems, ablations,
retrieval settings, or the paper's own method.

For each, give the release month of that exact model, if and only if the name identifies one
specific released model at a specific version.

  "GPT-4o"            -> a released model, a specific version        -> 2024-05
  "Llama-3.1-70B"     -> a released model, a specific version        -> 2024-07
  "GPT-4"             -> a released model, a specific version        -> 2023-03
  "GPT"               -> a family, not a version                     -> null
  "Ours", "\\method"   -> the paper's own system                      -> null
  "Closed Book"       -> an experimental setting                     -> null
  "PIG-BM25"          -> a system built on a retriever               -> null
  "GPT-4 (few-shot)"  -> a released model under a prompting setting  -> 2023-03

Give the month the named version first became available. If you are not confident of the month but
are confident of the year, give the year with month 01 and mark it approximate. If you do not
recognise the name as a specific released model, give null -- that is the expected answer for most
of these, and a guess is worse than a null.

Names:
{names}

Reply with JSON only, one key per name exactly as given:
{{"<name>": {{"released": "YYYY-MM" or null, "approx": true|false, "maker": "<org>" or null}}}}"""


def jparse(s):
    m = re.search(r"\{.*\}", str(s or ""), re.S)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except Exception:
        return None


def run_batch(names):
    ck = _ck("modeldate", VERSION, hashlib.sha1("|".join(names).encode()).hexdigest()[:14])
    got = cache_get(ck)
    if got is not None:
        return got
    try:
        got = jparse(llm(P.format(names="\n".join(f"  - {n}" for n in names)))) or {}
    except Exception:
        return {}
    if got:
        cache_put(ck, got)
    return got


def main():
    apply = "--apply" in sys.argv
    names = set()
    for f in glob.glob(f"{D}/_v3_audit/*.json"):
        try: d = json.load(open(f))
        except Exception: continue
        if (d.get("provenance") or {}).get("extract_version") != "e12":
            continue
        for r in (d.get("leaderboard") or []):
            t = r.get("method_type_verified") or r.get("method_type")
            m = str(r.get("method") or "").strip()
            if t == "model" and 1 < len(m) < 60:
                names.add(m)
    names = sorted(names)
    batches = [names[i:i + BATCH] for i in range(0, len(names), BATCH)]
    print(f"{len(names)} distinct names in the model band · {len(batches)} batches")
    print(f"estimate ${len(batches)*900/1e6*0.75 + len(batches)*700/1e6*4.5:.2f}")
    if "--estimate" in sys.argv:
        return
    config.require_endpoint()
    config.api_key()

    out = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fu in as_completed([ex.submit(run_batch, b) for b in batches]):
            try: out.update(fu.result() or {})
            except Exception: pass

    dated = {k: v for k, v in out.items()
             if isinstance(v, dict) and re.fullmatch(r"\d{4}-\d{2}", str(v.get("released") or ""))}
    print(f"\n{len(dated)} of {len(names)} name a released model")
    for k, v in sorted(dated.items(), key=lambda x: x[1]["released"])[-10:]:
        print(f"   {k[:36]:38}{v['released']}  {v.get('maker') or ''}")
    if apply:
        json.dump({"version": VERSION, "models": dated}, open(OUT, "w"),
                  ensure_ascii=False, indent=1)
        print(f"written {OUT}")
    print(f"tokens in/out {usage[0]}/{usage[1]} | "
          f"${usage[0]/1e6*0.75 + usage[1]/1e6*4.5:.2f}")


if __name__ == "__main__":
    main()
