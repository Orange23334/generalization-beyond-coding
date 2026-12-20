#!/usr/bin/env python3
"""Price a run of a purpose-built agent from one instance before paying for the whole set.

WHY THIS EXISTS. An agent's cost is a property of its architecture and cannot be guessed
from another agent's. A chain-of-thought loop with verification makes a handful of calls
per problem; a chunk-level pipeline over long documents can make thousands of calls and
consume tens of millions of tokens on three instances without finishing one of them. The
mistake is not the spend, it is spending before measuring.

HOW TO USE IT

    1. Run the agent on ONE instance behind the usage meter (probe.sh), or with its own
       logs pointed somewhere known.
    2. Point this at that log directory:

           python cost_gate.py --logs <dir> --instances 1 --full-set 100 \\
                               --benchmark <slug> --system <agent> --model <model>

    3. Read the projection. It refuses (exit 2) when the full set would exceed the
       budget, and prints what it would take rather than just saying no.

The projection is deliberately linear: cost per instance times set size. That is the
right model when every instance carries a comparable payload, and it is CONSERVATIVE
where a system caches across instances. That is worth knowing about, because the absence
of such caching is itself a finding: when many questions share a few long documents and
the agent re-extracts the same document once per question, the linear projection is what
the run really costs.

PRICES come from a JSON file (USD per 1M tokens, per model): --prices <file>, else the
file METER_PRICES names, else prices.json beside this script, else prices.example.json.
The example file holds example rates and is meant to be copied to prices.json and edited
for the endpoint in use.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# PRICES COME FROM A FILE THE USER CONTROLS, not from constants in this script: what an
# endpoint charges is a fact about the deployment. The constants below are only a fallback
# for a model the file does not list, and are labelled as such wherever they are used.
#
# The rates matter more than a single list price would suggest, because they are not
# uniform: a small auxiliary model can cost a fiftieth of the backbone on input and a
# thirtieth on output. A run that grades with the small model and generates with the
# backbone has two very different halves, and averaging them hides that.
FALLBACK_IN_PER_M = 1.25
FALLBACK_OUT_PER_M = 10.00


def price_file(path=None):
    """The price file to read: --prices, METER_PRICES, prices.json, then prices.example.json."""
    for cand in (path, os.environ.get("METER_PRICES"), os.path.join(HERE, "prices.json"),
                 os.path.join(HERE, "prices.example.json")):
        if cand and os.path.isfile(cand):
            return cand
    return None


def _price_key(name):
    """The key of a model in the price file: lower case, route path and provider prefix removed,
    dots written as dashes (the same rule as usage_meter._price_key)."""
    n = str(name or "").strip().lower().rsplit("/", 1)[-1]
    for pre in [p.strip().lower() for p in os.environ.get("METER_MODEL_PREFIXES", "").split(",") if p.strip()]:
        if n.startswith(pre):
            n = n[len(pre):]
            break
    return n.replace(".", "-")


def fetch_prices(model, path=None):
    """(in_per_m, out_per_m, source) for `model` read from the price file, or None.

    The file is the authority on what the endpoint charges. Reading it, rather than a
    constant, removes the class of error where a gate is calibrated against a list price
    the deployment does not actually pay; with a spread of more than an order of magnitude
    between models that error is not a rounding matter.
    """
    f = price_file(path)
    if not f:
        return None
    try:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        fm = (d.get("models") or {}).get(_price_key(model))
        if not fm or fm.get("input") is None:
            return None
        return float(fm["input"]), float(fm["output"]), f
    except Exception:
        return None


def read_logs(log_dir):
    """(calls, input_tokens, output_tokens, per_prompt_counter) from a log tree."""
    calls = tin = tout = 0
    per_prompt = collections.Counter()
    pattern = os.path.join(log_dir, "**", "*.jsonl")
    for path in glob.glob(pattern, recursive=True):
        with open(path, errors="ignore") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                usage = rec.get("token_usage") or rec.get("usage")
                if not isinstance(usage, dict):
                    # Not an LLM-call record -- a debug line, a stage marker.
                    continue
                calls += 1
                tin += usage.get("prompt_tokens") or usage.get("input_tokens") or 0
                tout += usage.get("completion_tokens") or usage.get("output_tokens") or 0
                if rec.get("prompt_file"):
                    per_prompt[str(rec["prompt_file"])] += 1
    return calls, tin, tout, per_prompt


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logs", required=True, help="Directory of the probe run's JSONL logs.")
    ap.add_argument("--instances", type=int, required=True,
                    help="How many instances the probe actually COMPLETED. Not how many "
                         "were requested -- a run killed mid-instance completed zero, and "
                         "dividing by the requested count understates the true cost.")
    ap.add_argument("--full-set", type=int, required=True, help="Instances in the full run.")
    ap.add_argument("--benchmark", default="?")
    ap.add_argument("--system", default="?")
    ap.add_argument("--budget", type=float, default=50.0,
                    help="USD ceiling for the full run (default 50).")
    ap.add_argument("--in-price", type=float, default=None,
                    help="Input price per 1M tokens. Omit to read it from the price file.")
    ap.add_argument("--out-price", type=float, default=None,
                    help="Output price per 1M tokens. Omit to read it from the price file.")
    ap.add_argument("--model", default=None,
                    help="Model whose prices are read from the price file.")
    ap.add_argument("--prices", default=None,
                    help="JSON price file (shape of prices.example.json). Default: METER_PRICES, "
                         "then prices.json beside this script, then prices.example.json.")
    a = ap.parse_args()

    in_price, out_price, src = a.in_price, a.out_price, "given on the command line"
    if in_price is None or out_price is None:
        got = fetch_prices(a.model, a.prices) if a.model else None
        if got:
            in_price, out_price, pfile = got
            src = f"read from {pfile} for {a.model}"
        else:
            in_price, out_price = FALLBACK_IN_PER_M, FALLBACK_OUT_PER_M
            src = "FALLBACK list price -- the price file lists none for this model, so this is a guess"
    a.in_price, a.out_price = in_price, out_price

    calls, tin, tout, per_prompt = read_logs(a.logs)
    if calls == 0:
        print(f"  no LLM-call records found under {a.logs}", file=sys.stderr)
        print("  Either the probe made no calls, or its logs do not carry token usage.",
              file=sys.stderr)
        print("  A run that cannot be priced must not be scaled up.", file=sys.stderr)
        return 2

    probe_cost = tin / 1e6 * a.in_price + tout / 1e6 * a.out_price

    print(f"  {a.system} on {a.benchmark}")
    print(f"  prices: ${a.in_price:,.2f}/1M in, ${a.out_price:,.2f}/1M out ({src})")
    print(f"  probe: {calls:,} calls, {tin:,} in / {tout:,} out tokens, ~${probe_cost:,.2f}")
    if per_prompt:
        print("  calls by prompt:")
        for name, n in per_prompt.most_common(5):
            print(f"    {n:7,}  {name[:66]}  ({n / calls:.0%})")

    if a.instances <= 0:
        print()
        print("  THE PROBE COMPLETED ZERO INSTANCES, so there is no per-instance figure to")
        print("  project from. What is known is a LOWER BOUND: the full set costs at least")
        print(f"  ${probe_cost:,.2f}, because that was spent without finishing one instance.")
        print("  Reduce the payload -- fewer chunks, a smaller context, a cheaper stage --")
        print("  and probe again before scaling.")
        return 2

    per_inst = probe_cost / a.instances
    projected = per_inst * a.full_set
    print()
    print(f"  per instance: ~${per_inst:,.2f}   "
          f"({calls / a.instances:,.0f} calls, {(tin + tout) / a.instances:,.0f} tokens)")
    print(f"  full set ({a.full_set}): ~${projected:,.2f}   budget ${a.budget:,.2f}")

    if projected > a.budget:
        over = projected / a.budget
        print()
        print(f"  REFUSED: the full run is {over:.1f}x the budget.")
        print(f"  At this budget only {int(a.budget / per_inst)} of {a.full_set} instances fit.")
        print("  Options, in the order they cost the least:")
        print("    - check whether the authors released per-item outputs (then no run of the")
        print("      agent is needed at all)")
        print("    - run a stratified subset and report the denominator honestly")
        print("    - raise --budget deliberately, with the number above in hand")
        return 2

    print("\n  within budget.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
