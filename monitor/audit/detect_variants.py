#!/usr/bin/env python3
"""Standalone variant detector.

Answers one question per benchmark: is this entity a VARIANT / SUBSET / TRACK of a larger
parent benchmark, and does the resolved defining paper define the VARIANT or only the PARENT?

The distinction matters when identity is resolved to the parent's paper while extraction asks
about the variant: the papers that match by name then yield no usable rows for the variant.

Writes `is_variant` / `parent_benchmark` / `defining_paper_defines` onto existing audit records
and the identity registry. Touches nothing else.
"""
import os
import json, re, os, sys, glob, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
litellm.drop_params = True
import config

# The data root, the endpoint, the model name and the keys are decided in config.py.
D = config.D
AUD, REG = f"{D}/_v3_audit", f"{D}/_benchmark_identity.json"
VARIANT_VERSION = "var1"
GW = config.api_keys()
BASE = config.BASE; MINI = config.MODEL_SMALL
_lk = threading.Lock(); _gk = [0]; usage = [0, 0]

def llm(p, maxtok=500):
    last = None
    for a in range(5):
        with _lk: k = config.api_key(_gk[0]); _gk[0] += 1
        try:
            r = litellm.completion(model=MINI, api_key=k, api_base=BASE, timeout=90,
                                   messages=[{"role": "user", "content": p}], max_tokens=maxtok)
            with _lk: usage[0] += r.usage.prompt_tokens; usage[1] += r.usage.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            last = str(e); time.sleep(min(2 ** a, 20))
    raise RuntimeError(last[:80])

def jparse(s):
    m = re.search(r'\{.*\}', s or "", re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None

P = """Benchmark entry as listed in our audit: "{bench}"
Paper we resolved as its defining paper: "{paper}"

Question: is the entity named in the AUDIT ENTRY a VARIANT / SUBSET / TRACK / SPLIT of a larger
parent benchmark, rather than the parent benchmark itself?

Examples of variants: "AgentBench FC" (the function-calling track of AgentBench), "Seal-0"
(a split of SealQA), "Earth-Bench-Lite" (a 60-question subset of Earth-Bench), "ALCE-QAMPARI"
(the ALCE adaptation of QAMPARI).

Then judge what the resolved paper actually defines:
  "variant"     - the paper introduces this specific variant/subset/track
  "parent_only" - the paper introduces the PARENT benchmark but not this variant
  "both"        - the paper introduces the parent AND explicitly defines this variant/split

Return ONLY JSON:
{{"is_variant": bool,
  "parent_benchmark": string|null,
  "variant_scope": string|null,
  "defining_paper_defines": "variant|parent_only|both",
  "reason": string,
  "confidence": number}}"""

def main():
    reg = json.load(open(REG)) if os.path.exists(REG) else {}
    todo = []
    for f in sorted(glob.glob(f'{AUD}/*.json')):
        d = json.load(open(f))
        if d.get('flag'): continue
        if '--redo' not in sys.argv and d.get('is_variant') is not None: continue
        todo.append((f, d))
    print(f"detecting variants on {len(todo)} records", flush=True)
    if todo:
        config.require_endpoint(); config.api_key()

    def do(item):
        f, d = item
        o = jparse(llm(P.format(bench=d['benchmark'], paper=d.get('resolved_paper')))) or {}
        d['is_variant'] = bool(o.get('is_variant'))
        d['parent_benchmark'] = o.get('parent_benchmark')
        d['variant_scope'] = o.get('variant_scope')
        d['defining_paper_defines'] = o.get('defining_paper_defines')
        d['variant_reason'] = o.get('reason')
        d.setdefault('provenance', {})['variant_version'] = VARIANT_VERSION
        json.dump(d, open(f, 'w'), ensure_ascii=False, indent=1)
        b = d['benchmark']
        if b in reg:
            reg[b].update({k: d[k] for k in
                           ('is_variant', 'parent_benchmark', 'variant_scope', 'defining_paper_defines')})
        return d

    out = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fu in as_completed([ex.submit(do, t) for t in todo]):
            try: out.append(fu.result())
            except Exception as e: print("  err", str(e)[:60], flush=True)
    json.dump(reg, open(REG, 'w'), ensure_ascii=False, indent=1)

    var = [d for d in out if d.get('is_variant')]
    mism = [d for d in var if d.get('defining_paper_defines') == 'parent_only']
    cost = usage[0]/1e6*0.25 + usage[1]/1e6*2.0
    print(f"\n=== {len(out)} checked | ${cost:.2f} ===")
    print(f"  variants: {len(var)} | of those, paper defines PARENT ONLY (needs variant-aware extraction): {len(mism)}")
    for d in var:
        mark = "!!" if d.get('defining_paper_defines') == 'parent_only' else "  "
        print(f"  {mark} {d['benchmark'][:40]:42} parent={str(d.get('parent_benchmark'))[:24]:26} defines={d.get('defining_paper_defines')}")

if __name__ == "__main__": main()
