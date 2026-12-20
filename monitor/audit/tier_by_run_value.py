#!/usr/bin/env python3
r"""What a benchmark is worth as an EXPERIMENT: is it worth running the coding agent on at full scale?

A tier that grades the benchmark itself (saturation, openness of the SOTA, fit of the citation
graph), or the comparator evidence alone, puts most benchmarks in one bucket and is not about the
experiment.

This grades the experiment. From the project's purpose -- showing that a coding agent generalises
beyond software -- a run is worth paying for on one of two routes:

  ROUTE A, the win.        Codex plausibly beats the specialist SOTA. Direct evidence of
                           generalisation.
  ROUTE B, the diagnosis.  Codex plausibly loses to a multi-agent or single-agent system that does
                           well. That says what the scaffolding buys.

WHAT SEPARATES THEM, measured rather than guessed:

    scaffold_gain = best comparator score - best GENERAL frontier-model score

on the same metric group, direction-aware. A small or negative gain means a plain model already
matches the specialist, so Codex has a real shot -- route A. A large gain means the scaffolding
demonstrably carries the result, so Codex probably loses -- route B, and losing there is the
informative outcome.

The word GENERAL is load-bearing. `method_kind(r) == "model"` includes fine-tuned specialists --
`DDxT`, `RadSight`, `CoLoR` -- and "a trained specialist beats the agent" says nothing about
whether a coding agent does. Requiring the baseline's name to match the audit's own `MODEL_NAME`
test is NOT enough -- that regex matches `random`, `human` and `bm25` on purpose -- so the
baseline must match a big-lab general family and must not be a trivial or retrieval baseline.

WHAT THIS DOES NOT USE. Earlier runs of the coding agent and rebuilt benchmark specs. Neither
"it was already run" nor "it was already built" is evidence about a benchmark.

    python tier_by_run_value.py                 # print the tiers and the shortlist
    python tier_by_run_value.py --apply         # also write _run_value_tiers.json
    python tier_by_run_value.py --shortlist=RUN_VALUE_SHORTLIST.md
"""
import collections, json, os, re, sys
import config

D = config.D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
VERSION = "rv1"

from render_leaderboard import comparator_class          # noqa: E402

# A GENERAL FRONTIER MODEL -- the thing a coding agent is, underneath.
#
# `verify_method_type.MODEL_NAME` is not usable for this: that regex answers "is this name a
# MODEL rather than an agent", and it deliberately matches `random`, `human`, `majority`,
# `chance`, `bm25` and `baseline` because its job is to demote non-agents. As a baseline test it
# would measure the gain over `Random`, over `BM25` or over a small fine-tune, and such gains
# say nothing about whether a coding agent competes.
#
# So: the big-lab general families, at a size where they are the frontier, and nothing else.
FRONTIER = re.compile(
    r'^\s*(?:'
    r'gpt[-\s]?[45]|gpt[-\s]?4o|gpt[-\s]?4\.1|chatgpt|o[134][-\s]?(?:mini|preview|pro|high)?\b|'
    r'claude|gemini|grok|deepseek|kimi|'
    # open-weight families only at frontier scale: >=70B, or the named max/plus/VL flagships.
    # A fine-tune of a mid-size model is not a frontier baseline.
    r'qwen[-\s.]?(?:3|2\.5)?[-\s]?(?:(?:7[0-9]|[89][0-9]|\d{3})b|max|plus|vl)|'
    r'llama[-\s]?[34][-\s.]?\d*[-\s]?(?:7[0-9]|[89][0-9]|\d{3})b|mistral[-\s]?large|command[-\s]?[ar]|'
    r'nova[-\s]?(?:pro|premier)|glm[-\s]?[45]|ernie[-\s]?[45]|doubao|step[-\s]?[123]'
    r')', re.I)

# Never a frontier-model baseline, whatever else the name looks like.
NOT_FRONTIER = re.compile(r'^\s*(?:random|human|majority|chance|baseline|bm25|tf[-\s]?idf|oracle|'
                          r'word2vec|glove|bert|roberta|deberta|t5\b|flan|bart|electra|xlnet|'
                          r'contriever|e5[-\s]|bge[-\s]|sbert|sentence[-\s]?bert)', re.I)

# A score that is a sentence is not a score: a cell that reads "100% syntactic and 76.5% semantic
# correctness with ..." cannot be differenced.
PROSE = re.compile(r'[A-Za-z]{4,}\s+[A-Za-z]{4,}')


def is_frontier(name):
    n = str(name or "").strip()
    return bool(FRONTIER.match(n)) and not NOT_FRONTIER.match(n)


def clean_number(row):
    """The row's score, only when the row prints a value rather than a description of one."""
    s = str(row.get("s") or "")
    return row.get("n") is not None and not PROSE.search(s)

# Gain thresholds. `WIN` is deliberately not 0: a comparator two points above a bare model is
# inside the noise of a single eval run, so it is still a benchmark where Codex has a real shot.
WIN_GAIN, DIAG_GAIN = 2.0, 10.0
CHEAP_WIN = 8.0              # below this the specialist is already beaten by a plain model
SATURATED_AT = 90.0          # on a 0-100 metric the benchmark is actually read on
CEILING_SLACK = 3.0          # within this of the human number counts as at the ceiling

# A metric whose name contains "rate" is not thereby the benchmark's own metric, nor pointed the
# same way: an attack success rate is lower-is-better, and a rate of agreement with human judges
# is not a success rate. So saturation requires the score to be ON the primary metric AND that
# metric to be recorded `hib is True` -- not None.
SOFTWARE = re.compile(r'cod(?:e|ing)|software|\bSWE\b|program|repositor|\bSQL\b|verilog|\bHDL\b|'
                      r'compil|debug|patch|GitHub', re.I)


def rate_metric(b, mk):
    md = (b.get("metric_defs") or {}).get(mk) or {}
    return md.get("hib") is True and str(md.get("scale") or "") in ("0-100", "0-1", "")


def row_hib(r, group_hib):
    """The row's own stated direction wins over its group's."""
    h = r.get("hib")
    return h if h is not None else group_hib


def best_on(rows, mk, hib):
    rows = [r for r in rows if r.get("mk") == mk and r.get("n") is not None]
    if not rows:
        return None
    # Sorted by each row's OWN direction: a group can hold both, and a lower-is-better row
    # (`... score ↓`) in a group marked higher-is-better would otherwise make the worst row the best.
    lo = [r for r in rows if row_hib(r, hib) is False]
    hi = [r for r in rows if row_hib(r, hib) is not False]
    best_hi = max(hi, key=lambda r: r["n"]) if hi else None
    best_lo = min(lo, key=lambda r: r["n"]) if lo else None
    if best_hi is None:
        return best_lo
    if best_lo is None:
        return best_hi
    # Two directions in one group means the numbers are not on one axis; prefer the majority.
    return best_hi if len(hi) >= len(lo) else best_lo


# An upper bound is not a system. An `Oracle ...` row is what a system would score if it were
# handed the right input -- a ceiling the paper prints to show how far real systems are from it.
# Treating it as the bar to beat sets the bar at a number nobody has reached. Same for a name
# that is still an unresolved LaTeX macro: it names nothing a reader can look up, which is the
# rule `refute_unnameable_rows.py` applies to blank names and to `Ours`.
NOT_A_SYSTEM = re.compile(r'\boracle\b|upper[\s-]?bound|\bceiling\b|\bgold\b|\bskyline\b|'
                          r'\bhuman\b|perfect\s+retrieval', re.I)
UNRESOLVED = re.compile(r'\\[A-Za-z@]')


def top_agent_row(b, mk, hib):
    """The best AGENT result held on this metric -- certified as runnable or not.

    `scaffold_gain` asks whether scaffolding carries this benchmark. That is a question about the
    best agent anyone has published, not about the best agent whose repository was probed to R2.
    Measuring the gain against a weaker recorded comparator understates how much the scaffolding
    buys, and on a benchmark where the weaker one sits below a plain model it flips the sign.

    Runnability stays a separate fact: `comparator_class` still decides which agent could
    actually be run against, and the tier prints both when they differ.
    """
    rows = [r for r in b["rows"]
            if r.get("t") in ("multi_agent", "single_agent") and r.get("st") == "clean"
            and r.get("mk") == mk and r.get("n") is not None and clean_number(r)
            and not NOT_A_SYSTEM.search(str(r.get("m") or ""))
            and not UNRESOLVED.search(str(r.get("m") or ""))]
    return best_on(rows, mk, hib)


def scaffold_gain(b):
    """(gain, comparator_row, model_row, why-not) on the benchmark's own terms, or (None, .., why).

    Returns the reason it could not be computed rather than a bare None: "no bare-model row" and
    "the metric names no measure" are different facts about a benchmark and a reader deciding
    where to spend compute needs to know which one they are looking at.
    """
    # Cleared FIRST. This is a function attribute read back by the caller, and four of the five
    # early returns below happen before it is set -- so without this reset a benchmark with no
    # comparator inherits the previous benchmark's runnable opponent and prints it as its own.
    scaffold_gain.runnable = None
    md = b.get("metric_defs") or {}
    cmps = [r for r in b["rows"] if r.get("cmp") and r.get("n") is not None]
    if not cmps:
        return None, None, None, "no comparator with a number"
    cmps = [r for r in cmps if clean_number(r)]
    if not cmps:
        return None, None, None, "the comparator's score is prose, not a value"
    best_c = max([r for r in cmps if r.get("hib") is not False], key=lambda r: r["n"],
                 default=None) or min(cmps, key=lambda r: r["n"])
    mk = best_c.get("mk")
    if not mk or mk == "unspecified":
        return None, best_c, None, "the comparator's metric string names no measure"
    hib = (md.get(mk) or {}).get("hib")
    # The gain is measured against the strongest agent we hold, which is often not the one that
    # cleared the repository probe.
    runnable = best_c
    top = top_agent_row(b, mk, hib)
    if top is not None and top is not best_c:
        best_c = top
    scaffold_gain.runnable = runnable   # who we could actually run against, when it differs
    models = [r for r in b["rows"]
              if r.get("t") == "model" and r.get("st") == "clean" and r.get("n") is not None
              and r.get("mk") == mk and is_frontier(r.get("m")) and clean_number(r)]
    if not models:
        return None, best_c, None, "no general frontier-model row on that metric to compare against"
    bm = best_on(models, mk, hib)
    lo, hi = sorted([best_c["n"], bm["n"]])
    if hi > 100.5 or lo < 0:
        return None, best_c, bm, "a score is off-scale for this metric"
    if hi > 1 and lo / hi < 0.02:
        return None, best_c, bm, "the two scores are on different scales"
    gain = (best_c["n"] - bm["n"]) if hib is not False else (bm["n"] - best_c["n"])
    return gain, best_c, bm, None


def saturation(b):
    """(is_saturated, why) -- only ever asserted on the benchmark's own, direction-known metric."""
    pm = b.get("primary_metric")
    if not pm or not rate_metric(b, pm):
        return False, None
    live = [r for r in b["rows"]
            if r.get("mk") == pm and r.get("st") == "clean" and r.get("band") != "ceiling"
            and r.get("n") is not None and r.get("hib") is not False]
    if not live:
        return False, None
    top = max(live, key=lambda r: r["n"])
    ceil = [r for r in b["rows"] if r.get("band") == "ceiling" and r.get("mk") == pm
            and r.get("st") == "clean" and r.get("n") is not None]
    if ceil:
        h = max(ceil, key=lambda r: r["n"])
        if top["n"] >= h["n"] - CEILING_SLACK:
            return True, (f"{top['m']} is at {top['sd'] or top['n']} on {pm}, and the human number "
                          f"on the same measure is {h['sd'] or h['n']}")
    if top["n"] >= SATURATED_AT:
        return True, f"{top['m']} is already at {top['sd'] or top['n']} on {pm}"
    return False, None


def env_needs(rec):
    tf = rec.get("testability_facts") or {}
    needs = []
    if tf.get("needs_simulator"):
        needs.append("a simulator")
    if tf.get("needs_live_web"):
        needs.append("a live web environment")
    for bl in rec.get("blockers") or []:
        needs.append(bl.replace("_", " "))
    return needs


def eval_size(rec):
    tf = rec.get("testability_facts") or {}
    n = tf.get("n_instances")
    if isinstance(n, (int, float)):
        return int(n)
    n = ((rec.get("set_size") or {}).get("evaluation_n"))
    return int(n) if isinstance(n, (int, float)) else None


CODING_AGENT = re.compile(r'claude[- ]?code|codex\s*(?:cli|\+|w/|with)|\bcodex\b\s*[-+]|openhands|'
                          r'swe-?agent|\baider\b|gemini\s*cli|openclaw|\bdevin\b', re.I)


def codex_covered(b):
    """Rows whose METHOD is a coding-agent product. Recorded, never a gate.

    A row whose backbone is a frontier model is not this: it says nothing about whether a coding
    AGENT has been measured here.
    """
    hits = [r for r in b["rows"] if CODING_AGENT.search(str(r.get("m") or ""))]
    clean = [r for r in hits if r.get("st") == "clean"]
    return (clean or hits), bool(clean)


def tier_of(b, rec):
    # A comparator does not have to be THE state of the art. It has to be an agent, plausibly
    # stronger than a coding agent, and worth comparing against.
    #
    # What IS a reason to set a benchmark aside: the top of the benchmark is held by a PLAIN MODEL.
    # There is no scaffolding advantage to measure there: beating the model says nothing about
    # multi-agent systems, and losing to it says nothing about what scaffolding buys.
    #
    # `is_agent is False` answers "is there an agent architecture", and the paragraph above needs
    # "is it a plain model" -- not the same question. A retrieval pipeline, a paper's own
    # long-context fine-tune or a purpose-built GNN is not an agent and not a plain model, and a
    # benchmark topped by one of them has scaffolding advantage left to measure.
    #
    # `holder` is prose, not a pointer to a row, so nothing can be joined to it and the question
    # has to be asked of the sentence. Asked in the conservative direction: M is KEPT unless the
    # sentence gives positive evidence of a built system -- no frontier model named anywhere in it,
    # and none of the words a reader reaches for when the top is a bare model. "Plain
    # frontier/reasoning model" keeps M on the word `frontier`; "Gemini 3 Pro (plain model)" keeps
    # it on the name. Falling through is not a counter-verdict; it only means the benchmark gets
    # tiered on its comparators like every other one.
    sh = rec.get("sota_holder") or {}
    if sh.get("is_agent") is False:
        _h = str(sh.get("holder") or "")
        _plain = bool(FRONTIER.search(_h)) or bool(re.search(
            r'\b(?:plain|bare|vanilla|base|frontier|off[- ]the[- ]shelf|unmodified|untuned)\b'
            r'[\s\w/,-]{0,24}\bmodels?\b', _h, re.I))
        if _plain or not _h:
            return "M", (f"the strongest published result here is a plain model, not an agent — "
                         f"{_h or 'a frontier model'}"
                         + (f" at {sh['score']}" if sh.get("score") else "")
                         + ". There is no scaffolding advantage to measure: beating it says nothing "
                           "about multi-agent systems, and losing to it says nothing about what "
                           "scaffolding buys")
        rec["holder_not_agent_not_frontier"] = _h[:160]

    gain, cmp_row, model_row, why_not = scaffold_gain(b)
    sat, sat_why = saturation(b)
    env = env_needs(rec)
    n_mas, n_sas = b.get("n_comparators") or 0, b.get("n_sas") or 0

    if rec.get("flag") == "aggregator" or (b.get("benchmark_type") == "aggregator"):
        return "X", "an aggregator of other benchmarks; its constituents are audited separately"
    if rec.get("scope") == "out_coding":
        return "X", "a coding benchmark, out of scope for a generalisation claim"

    if not (n_mas or n_sas):
        # "No opponent" is one fact with four different causes, and they are not equally final:
        # a benchmark with clean agent rows that fail only the repository probe is one probe away
        # from being usable, while one with no agent row at all never will be.
        rows = b["rows"]
        agent = [r for r in rows if r.get("t") in ("multi_agent", "single_agent")]
        clean = [r for r in agent if r.get("st") == "clean"]
        if not rows:
            return "D4", "nothing was extracted for this benchmark at all"
        if not agent:
            return "D3", (f"{len(rows)} rows here and not one is an agent — only models, humans or "
                          f"rows whose kind could not be established. There is nothing to compare "
                          f"a coding agent against, and no probe would change that")
        if not clean:
            return "D2", (f"{len(agent)} agent row(s) here, none of which passed the evidence "
                          f"gates. Re-extracting them is what would decide this benchmark")
        return "D1", (f"{len(clean)} clean agent row(s) here, and not one has a repository probed "
                      f"and found to implement it. This benchmark is ONE repository probe away "
                      f"from having a usable opponent")

    opp = (f"{cmp_row['m']} at {cmp_row.get('sd') or cmp_row['n']} on {cmp_row.get('mk')}"
           if cmp_row else f"{n_mas + n_sas} comparator(s)")
    # The bar and the opponent are not always the same row. `top_agent_row` picks the strongest
    # agent published on this benchmark; `comparator_class` picks one whose repository was probed
    # and found to implement it. Printing only the first would promise a run against a system we
    # cannot obtain; printing only the second understates the bar.
    run = getattr(scaffold_gain, "runnable", None)
    also = ("" if (run is None or cmp_row is None or run is cmp_row) else
            f". The strongest agent here is not the one we can run: the runnable comparator is "
            f"{run['m']} at {run.get('sd') or run['n']}")

    if gain is None:
        return "C", (f"has an opponent ({opp}) but the value of running it cannot be judged: "
                     f"{why_not}")

    base = f"{model_row['m']} at {model_row.get('sd') or model_row['n']}"
    if gain >= DIAG_GAIN:
        t = "B2" if env else "B1"
        why = (f"the scaffold carries {gain:+.1f} over a general model here ({opp} vs {base}), so "
               f"a direct agent probably loses — and what it loses to is the finding" + also)
        if env:
            why += f". Needs {', '.join(env)} before it can be run"
        return t, why
    if gain <= WIN_GAIN:
        # A gain of -33 is not a stronger A1 than a gain of -1. It means the specialist is already
        # beaten by a plain model, so the "SOTA" this benchmark offers is not a specialist at all
        # and winning proves little. The contest is where the two are close.
        cheap = gain < -CHEAP_WIN
        t = "A3" if cheap else ("A2" if sat else "A1")
        why = ((f"a plain general model already beats the specialist here by {abs(gain):.1f} "
                f"({base} vs {opp}) — a direct agent would very likely win, but beating a "
                f"specialist that a bare model already beats proves little")
               if cheap else
               (f"a general model is within {abs(gain):.1f} of the specialist "
                f"({base} vs {opp}), so a direct agent has a real shot at a SOTA worth beating"))
        if sat:
            why += f". Little headroom left: {sat_why}"
        if env:
            why += f". Needs {', '.join(env)}"
        return t, why
    return "C", (f"has an opponent ({opp}) and a general-model baseline ({base}), but the "
                 f"{gain:+.1f} between them is neither a plausible win nor a clear diagnosis")


def main():
    apply = "--apply" in sys.argv
    slpath = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--shortlist=")), None)
    D_ = json.load(open(f"{D}/audit_data.json"))
    recs = {}
    import glob
    for f in glob.glob(f"{D}/_v3_audit/*.json"):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if r.get("benchmark"):
            recs[r["benchmark"]] = r

    out, stat, rows = {}, collections.Counter(), []
    for b in D_:
        rec = recs.get(b["name"]) or {}
        t, why = tier_of(b, rec)
        gain, cmp_row, model_row, _ = scaffold_gain(b)
        sat, _sw = saturation(b)
        cov, cov_clean = codex_covered(b)
        env = env_needs(rec)
        out[b["name"]] = {
            "tier": t, "reason": why, "version": VERSION,
            "scaffold_gain": None if gain is None else round(gain, 2),
            "runnable_opponent": (lambda r: r and {"method": r["m"], "score": r.get("sd") or r.get("n"),
                                                   "kind": r.get("cmp")})(getattr(scaffold_gain, "runnable", None)),
            "opponent": cmp_row and {"method": cmp_row["m"], "score": cmp_row.get("sd") or cmp_row.get("n"),
                                     "metric": cmp_row.get("mk"), "kind": cmp_row.get("cmp")},
            "model_baseline": model_row and {"method": model_row["m"],
                                             "score": model_row.get("sd") or model_row.get("n")},
            "n_mas": b.get("n_comparators") or 0, "n_sas": b.get("n_sas") or 0,
            "saturated": sat,
            "sota_holder": rec.get("sota_holder"),
            "eval_n": eval_size(rec),
            "needs_env": env,
            "codex_covered": [r["m"] for r in cov][:4],
            "codex_covered_clean": cov_clean,
            "software_domain": bool(SOFTWARE.search(str(b.get("domain") or ""))),
            "author_reported_only": bool(
                [r for r in b["rows"] if r.get("cmp")]
                and all(r.get("reported_by") == "author_reported_only" or r.get("indep") != "independent"
                        for r in b["rows"] if r.get("cmp"))),
        }
        stat[t] += 1
        rows.append((t, gain, b, out[b["name"]]))

    n = len(D_)
    print(f"{n} benchmarks\n")
    ORDER = ["A1", "A2", "A3", "B1", "B2", "C", "M", "D1", "D2", "D3", "D4", "X"]
    LABEL = {"A1": "run it — a direct agent has a real shot at the SOTA",
             "A2": "same, but little headroom left",
             "A3": "a plain model already beats the specialist — a win is likely but cheap",
             "B1": "run it — the scaffold clearly matters, so losing is the finding",
             "B2": "same, but an environment has to be built first",
             "C":  "has an opponent, value undecidable from the evidence",
             "M":  "a plain model holds the top — no scaffold advantage exists to measure",
             "D1": "no opponent — but one repository probe away from having one",
             "D2": "no opponent — agent rows exist but failed the evidence gates",
             "D3": "no opponent — nothing here is an agent",
             "D4": "no opponent — nothing extracted",
             "X":  "out of scope"}
    for t in ORDER:
        if stat[t]:
            print(f"  {t:3} {stat[t]:>4}  ({stat[t]*100//n:>2}%)  {LABEL[t]}")

    # Self-check: a tier whose rows mostly share one reason string is undifferentiated.
    print()
    for t in ORDER:
        rs = [o["reason"] for _t, _g, _b, o in rows if _t == t]
        if not rs:
            continue
        top = collections.Counter(rs).most_common(1)[0]
        share = top[1] / len(rs)
        flag = "  <-- UNDIFFERENTIATED" if share > 0.8 and len(rs) > 20 else ""
        print(f"  {t:3} {len(rs):>4} rows, most common reason covers {share:5.0%}{flag}")
    # Size alone is not the failure: a large tier can be a finding. The failure is size PLUS one
    # reason repeated, which is what a catch-all looks like. Both have to be true before this
    # complains.
    biggest = max(stat, key=lambda t: stat[t])
    rs = [o["reason"] for _t, _g, _b, o in rows if _t == biggest]
    share = collections.Counter(rs).most_common(1)[0][1] / len(rs)
    big = stat[biggest] / n
    print(f"\n  largest tier is {biggest} at {big:.0%} of the corpus, its most common reason "
          f"covering {share:.0%} of it"
          + ("  <-- a catch-all" if big > 0.40 and share > 0.5
             else "  (differentiated; not a catch-all)"))

    short = sorted([r for r in rows if r[0] in ("A1", "B1", "A2", "B2", "A3")],
                   key=lambda r: (ORDER.index(r[0]), -abs(r[1] or 0)))
    print(f"\n{'='*100}\nSHORTLIST — {len(short)} benchmarks worth running\n{'='*100}")
    for t, gain, b, o in short:
        opp = o["opponent"] or {}
        base = o["model_baseline"] or {}
        print(f"\n  [{t}] {b['short'][:56]}")
        print(f"       opponent {str(opp.get('method'))[:26]:28}{str(opp.get('score')):>9} "
              f"({opp.get('kind')})   vs model {str(base.get('method'))[:20]:22}{str(base.get('score')):>9}"
              f"   gain {gain:+.1f}" if gain is not None else "")
        bits = []
        if o["eval_n"]:
            bits.append(f"{o['eval_n']:,} instances")
        if o["needs_env"]:
            bits.append("needs " + ", ".join(o["needs_env"]))
        if o["saturated"]:
            bits.append("little headroom")
        if o["codex_covered"]:
            bits.append("a coding agent has been measured here: " + ", ".join(o["codex_covered"][:2]))
        if o["author_reported_only"]:
            bits.append("the only comparator is its own authors'")
        if bits:
            print("       " + " · ".join(bits))

    if apply:
        json.dump(out, open(f"{D}/_run_value_tiers.json", "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {D}/_run_value_tiers.json")
    if slpath:
        write_shortlist(slpath if slpath.startswith("/") else f"{D}/{slpath}", short)
        print(f"written to {slpath}")
    if not apply:
        print("\ndry run; pass --apply to write _run_value_tiers.json")


def write_shortlist(path, short):
    L = ["# Benchmarks worth running the coding agent on",
         "",
         "Ranked by route, then by how far the scaffold is from a general frontier model.",
         "Computed by `tier_by_run_value.py` from the audit's verified rows only — earlier runs of",
         "the coding agent and rebuilt benchmark specs are not used as evidence.",
         "",
         "**A1/A2 — a direct agent has a real shot at the SOTA.** A win here is generalisation evidence.",
         "**B1/B2 — the scaffold clearly carries the result.** Losing here says what scaffolding buys.",
         "",
         "| Route | Benchmark | Opponent | Score | General model | Score | Gain | Eval N | Needs |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t, gain, b, o in short:
        opp, base = o["opponent"] or {}, o["model_baseline"] or {}
        needs = ", ".join(o["needs_env"]) or "—"
        L.append(f"| {t} | {b['short'][:44]} | {str(opp.get('method'))[:24]} | "
                 f"{opp.get('score')} | {str(base.get('method'))[:20]} | {base.get('score')} | "
                 f"{gain:+.1f} | {o['eval_n'] or '?'} | {needs} |")
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
