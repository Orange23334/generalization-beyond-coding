#!/usr/bin/env python3
"""Build the JSON the review UI reads. One definition of "usable", shared with the text renderer.

The rules for what a row IS -- clean or refuted, ceiling or baseline or method, comparator or not
-- are imported from `render_leaderboard`, never re-implemented here. A UI that decides `clean` on
its own drifts from the table it is supposed to show, and the drift is invisible: both look
authoritative.

    python make_ui_data.py --out=<data root>/audit_data.json
"""
import os, re, sys, json, glob, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_leaderboard import (status, comparator_class, band, defining_role, method_kind,
                                metric_key, code_note, num,
                                comparability, independence, caveats,
                                RATE_METRICS)     # noqa: E402
import config   # noqa: E402

D = config.D
if not os.path.isdir(f"{D}/_v3_audit"):
    raise SystemExit(f"no audit records under {D}/_v3_audit — set AUDIT_ROOT. Refusing to "
                     f"write an empty result that looks like a successful run.")

# The derived inputs below are never read as `try: ... except: <empty default>`. An empty default is
# not neutral: it is the PERMISSIVE answer (a missing tier file means "fall back to the catalog
# tier", a different vocabulary answering a different question), and the closing line of the build
# would look the same either way.
#
# One rule: a file that is REQUIRED stops the build; a file that is optional records that it took
# the default, and the closing line prints the ledger. A degraded build cannot be mistaken for a
# clean one.
DEGRADED = []


def require_json(path, why):
    """A file the page's numbers cannot be right without."""
    try:
        return json.load(open(path))
    except Exception as e:
        raise SystemExit(f"cannot read {path} ({type(e).__name__}). {why}\n"
                         f"Refusing to write a page whose numbers would silently differ.")


def load_optional(path, default, why):
    """A file whose absence changes the answer, recorded rather than swallowed."""
    try:
        return json.load(open(path))
    except Exception as e:
        DEGRADED.append(f"{os.path.basename(path)} unreadable ({type(e).__name__}) — {why}")
        return default


PAPER_METRIC = require_json(
    f"{D}/_primary_metric.json",
    "It decides each benchmark's primary_metric and every row's off-metric flag; without it the "
    "page silently falls back to a lower-ranked source.")


def short(name):
    """A compact label for the rail. Never a cut word, and never the only place the name appears.

    What comes after an em-dash, a semicolon or a sentence break is commentary and can go. A
    parenthetical often cannot -- `GAMA (CompA-R-test)` and `gama` are different rows. So the
    parenthetical stays, the label is cut at a word boundary, and the full name travels with it.
    """
    n = " ".join(str(name or "").split())
    n = re.split(r'\s+[—–]\s+|\s+-\s+|;\s|\.\s+(?=[A-Z])', n)[0].strip()
    return _balance(n if len(n) <= 46
                    else (n[:46].rsplit(" ", 1)[0].rstrip(" ,;:(/") or n[:46]) + "\u2026")


def _balance(label):
    """Close a parenthesis the cut left open. `Skin (TDC "Skin Reaction" toxicity task` reads as a
    line that was chopped, which is exactly what a reader should not have to wonder about."""
    n = label.count("(") - label.count(")")
    if n > 0:
        label = label.rstrip("\u2026 ") + "\u2026" + ")" * n
    if label.count('"') % 2:
        label = label.replace('"', "", 1)
    return label


def arxiv_month(aid):
    """The month a paper first appeared, from its arXiv identifier.

    A year is not enough to order a leaderboard. The modern arXiv identifier encodes year and month
    in its first four digits -- 2510.19181 is October 2025. Papers on the pre-2007 scheme, and rows
    with no identifier, keep whatever year they had.
    """
    m = re.match(r"^(\d{2})(\d{2})\.", str(aid or ""))
    if not m:
        return None
    yy, mm = int(m.group(1)), int(m.group(2))
    if not 1 <= mm <= 12:
        return None
    return f"20{yy:02d}-{mm:02d}"


_BACKBONE_TAIL = re.compile(
    r"""[\s(\[/+|-]*                                   # separator before the backbone
        (?:w/|with|using|on|based\s+on|backbone|base)?\s*
        (gpt|o[134]\b|claude|gemini|llama|qwen|mistral|mixtral|deepseek|phi|yi|glm|
         palm|vicuna|falcon|command|grok|nova|kimi|ernie|baichuan|internlm|olmo|
         davinci|turbo|sonnet|haiku|opus|flash|pro\b|mini\b|instruct|chat\b)
        [\w.\s+-]*\)?\s*$""", re.I | re.X)


def system_key(r):
    """What system is this row, ignoring which model was underneath it.

    A paper that runs its system on five backbones puts five rows in the table, and counting them as
    five methods is how a benchmark with three papers reports eighteen results. The rows are one
    system measured five times; the honest reading keeps the best and folds the rest. The paper's
    own identifier does most of the work -- rows only cluster within one paper, never across -- so
    this only has to strip the backbone from the label.
    """
    m = str(r.get("method") or "").strip()
    if r.get("defining_paper_system_variant"):
        # The extractor already decided this row is the paper's own system under another backbone,
        # and its `method` is the BACKBONE's name. Stripping that leaves nothing, so key the row
        # to the paper's system rather than to its label.
        return "\x00system"
    base = _BACKBONE_TAIL.sub("", m).strip(" -(/[|") or m
    return re.sub(r"[^a-z0-9]", "", base.lower())[:40] or m.lower()


# A digit inside a word is not a number. `Micro F1 21.5` offers the tokenizer the `1` of `F1`
# first; it is inside (0, 1], the rate rule multiplies it by 100, and the row reads 100.0. So a
# digit glued to a metric name (`F1`, `@10`, `top-1`) or a model name (`GPT-4`) is never taken.
#
# `-` is in the class so that `top-1` and `GPT-4` are blocked twice: once at the hyphen, which is
# preceded by a letter, and again at the digit, which is preceded by the hyphen. A real negative
# keeps working -- `-3.2` and `loss -3.2` both start their match at the `-`, where what precedes is
# the start of the string or a space.
_NUMTOK = re.compile(r'(?<![A-Za-z0-9@#\-])(-?\d+(?:\.\d+)?)\s*(%?)\s*([A-Za-z@][\w@.+-]{0,14})?')


def canonical_score(s, mk, metric_text="", scale=None):
    """One number, on one scale, from whatever the paper printed.

    Papers print the same measure as `0.456`, `45.6`, `45.6%` and `48.00 EM / 58.66 F1`. Ranked by
    the number as written, a 0.456 on the 0-1 scale sorts below a 39.8 on the 0-100 scale when it
    IS 45.6, and many metric groups hold both scales.

    So a rate is carried to the 0-100 scale and everything else is left exactly as it is: an RMSE,
    a rank and a latency have their own units and rescaling them would invent a number. Where the
    string holds several, the one whose label matches the metric wins, and the first otherwise.

    Returns (value, display, converted) -- `converted` says the printed form differs, so the
    reader can be shown both and nothing is quietly rewritten.
    """
    txt = str(s or "")
    toks = [(float(m.group(1)), m.group(2) == "%", (m.group(3) or "").lower())
            for m in _NUMTOK.finditer(txt)]
    toks = [t for t in toks if not (t[2] and t[2] in ("e", "e+", "e-"))]
    if not toks:
        return None, None, False

    pick = toks[0]
    if len(toks) > 1:
        want = {"exact match": ("em", "exact"), "f1": ("f1",), "accuracy": ("acc", "accuracy"),
                "execution accuracy": ("ex", "exec"), "pass": ("pass",), "recall": ("recall",),
                "success rate": ("sr", "success")}.get(mk, ())
        pick = next((t for t in toks if any(t[2].startswith(w) for w in want)), toks[0])

    v, pct, _lab = pick
    is_rate = (scale == "rate") if scale in ("rate", "other") else (mk in RATE_METRICS)
    if not is_rate:
        return v, txt.strip(), False
    # `%` settles the scale outright. Otherwise a rate strictly inside (0, 1] is a fraction: an
    # accuracy of 0.9 is 90%, and there is no benchmark on which 0.9 out of 100 is a result worth
    # printing. Exactly 0 is 0 on either scale and is never touched.
    if not pct and 0 < abs(v) <= 1.0:
        v, conv = v * 100, True
    else:
        conv = False
    # Precision has to follow the magnitude. With a flat one decimal a genuine 0.99% success rate
    # becomes "1.0"; on a benchmark whose numbers live under 2, rounding to a tenth throws away
    # most of what distinguishes one system from another.
    disp = (f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}")
    return v, disp, conv or (disp != txt.strip().rstrip('%'))


def _n_unquoted(n, quote):
    r"""True when the headline number does not occur in the row's OWN score quote.

    The comparison is against the quote and not against the columns `parse_score_columns` recovers:
    an incomplete column parse is not a contradiction, and treating it as one would put a
    refutation-coloured chip on correct rows.

    The quote is the evidence the row actually rests on, so this asks the one question the record
    can answer: is the number the page displays in the text the row cites for it? `_validate_score`
    checks the number against the whole paper; this checks it against the sentence chosen to
    support it.
    """
    if not quote:
        return None
    printed = re.findall(r'-?\d+(?:\.\d+)?', str(n or ""))
    if not printed:
        return None
    have = [x for x in re.findall(r'-?\d+(?:\.\d+)?', str(quote))]
    if not have:
        return None
    # Compared at the precision the page PRINTS, not at an absolute tolerance. HealthBench stores
    # `0.32` for a quote that reads `0.3233` -- rounding, not disagreement -- and any fixed epsilon
    # either lets that through and misses `26%` over a quote whose only number is `63.33`, or
    # catches both. Rounding each candidate to the displayed number of decimals separates them.
    for p in printed:
        dec = len(p.split(".")[1]) if "." in p else 0
        try:
            pv = float(p)
        except Exception:
            continue
        for x in have:
            try:
                v = float(x)
            except Exception:
                continue
            for cand in (v, v * 100, v / 100):
                if round(cand, dec) == round(pv, dec):
                    return False
    return True


def metric_note(r, pm, mk, bench_key):
    """What to say about this row's metric, when there is anything to say.

    A row is not called off-metric when its source column is unknown, and not when the column is
    named after a BENCHMARK instead of a metric: a RAG paper's table reads
    `Method | HotpotQA | 2Wiki | Bamboogle`, and the number under `Bamboogle` is on Bamboogle.

    So: say nothing where nothing is known, drop the claim where the column names this benchmark,
    and where the metric really does differ, NAME it. `F1` next to a benchmark scored on exact
    match tells a reader everything the chip was trying to say and cannot be read as an accusation.
    """
    if not pm or r.get("defining_paper_baseline") or mk == pm:
        return None
    col = re.sub(r'[^a-z0-9]', '', str(r.get("score_column") or "").lower())
    if col and bench_key and (col.startswith(bench_key[:8]) or bench_key.startswith(col[:8])):
        # The column is the benchmark's own name. The number is on this benchmark; what the column
        # does not say is which measure, and that is not the same complaint.
        return None
    if not r.get("metric"):
        return {"kind": "unknown", "label": "metric not recorded",
                "why": "no metric was recorded for this row, so it cannot be placed on or off "
                       f"{pm} -- it is shown apart from the ranked rows"}
    return {"kind": "other", "label": str(r.get("metric"))[:22],
            "why": f"this row reports {r.get('metric')}; this benchmark is scored on {pm}"}


def paper_key(r):
    """Which paper a row came from. arXiv id where there is one, title otherwise."""
    return (str(r.get("arxiv") or "").strip()
            or re.sub(r"[^a-z0-9]", "", str(r.get("paper") or "").lower())[:48]
            or None)


def board_note(r):
    ob = r.get("on_official_board") or {}
    if not ob:
        return None
    if ob.get("configurations"):
        return {"kind": "configs", "text": f"{len(ob['configurations'])} board configurations",
                "configs": ob["configurations"], "url": ob.get("url")}
    if ob.get("agrees") is True:
        return {"kind": "agree", "text": f"official board #{ob.get('rank')} agrees "
                                         f"({ob.get('board_score')} {ob.get('board_column')})",
                "url": ob.get("url")}
    if ob.get("agrees") is False:
        return {"kind": "conflict",
                "text": f"official board #{ob.get('rank')} says {ob.get('board_score')} "
                        f"({ob.get('board_column')}) -- this row says {r.get('score')}",
                "url": ob.get("url")}
    return {"kind": "nocmp", "text": f"on the official board at #{ob.get('rank')}, "
                                     f"not comparable to this row", "url": ob.get("url")}


def metric_defs(d):
    """{metric group -> what the defining paper says that metric is}.

    Keyed the same way the rows are grouped, so the definition lands on the heading a reader is
    actually looking at. Several of the paper's metric names can normalise to one group (`F1 %`
    and `Mic-F1` are both `f1`); the first one with a verified quote wins, and the rest are kept
    so the heading can say the group holds more than one measure.
    """
    out = {}
    for m in (PAPER_METRIC.get(d["benchmark"]) or {}).get("metrics") or []:
        name = str(m.get("name") or "").strip()
        if not name:
            continue
        k = metric_key({"metric": name})
        e = out.setdefault(k, {"names": [], "quote": None, "hib": m.get("higher_is_better"),
                               "scale": m.get("scale"), "headline": False})
        if name not in e["names"]:
            e["names"].append(name)
        if not e["quote"] and m.get("quote") and m.get("quote_verified"):
            e["quote"] = str(m["quote"])[:400]
        if m.get("is_headline"):
            e["headline"] = True

    # What the metric audit could say about measures the paper never defined in a quotable
    # sentence -- a benchmark's own composite, a domain abbreviation, `PGR`, `FlipFlop effect`.
    # Only where the paper itself is silent: the paper's own words outrank a description of them.
    for r in d.get("leaderboard") or []:
        g = str(r.get("metric_gloss") or "").strip()
        if not g or r.get("metric_usable") is False:
            continue
        k = metric_key(r)
        e = out.setdefault(k, {"names": [], "quote": None, "hib": None, "scale": None,
                               "headline": False})
        nm = str(r.get("metric_display") or r.get("metric") or "").strip()
        if nm and nm not in e["names"]:
            e["names"].append(nm)
        if not e["quote"]:
            e["quote"] = g[:300]
        # The gloss usually STATES the direction ("...; lower is better"). The page ranks a group
        # with no direction from high to low, so an unknown direction is silently the
        # higher-is-better one; a direction the definition states in words is therefore read here.
        #
        # Only where nothing better exists. `higher_is_better` from the paper's own metric table
        # is set at the top of this function and is not overwritten here; `fix_metric_direction`
        # reads the ROW's metric string, which outranks a group. This is the last resort of three,
        # and it records which one answered.
        if e.get("hib") is None:
            said = _dir_from_text(g)
            if said is not None:
                e["hib"] = said
                e["hib_from"] = "the metric's own definition"
    return out or None


_DIR_LOW = re.compile(r'\blower\s+is\s+better\b|\bhigher\s+is\s+worse\b|\blower\s+the\s+better\b',
                      re.I)
_DIR_HIGH = re.compile(r'\bhigher\s+is\s+better\b|\blower\s+is\s+worse\b|\bhigher\s+the\s+better\b',
                       re.I)


def _dir_from_text(text):
    r"""True / False / None -- the direction a definition states in words, and nothing inferred.

    Deliberately not a name test: attack success rate is a measure whose direction depends on what
    the benchmark is FOR -- lower on a defence suite, higher on a jailbreak one -- so its name
    settles nothing. A sentence saying `lower is better` is not an inference about the name; it is
    the definition, and both halves of a text that says both are refused.
    """
    t = str(text or "")
    # A hedged direction is not a direction. The glosses are written by a model asked to describe
    # a measure it may not recognise, and it hedges: "lower is better IF it is an attack-success
    # measure", "higher OR lower is better DEPENDING ON the paper's definition". Such a sentence
    # declines to give a direction and must not be read as an assertion.
    if re.search(r'\b(?:if|depending|unless|though|may|might|could|when it is|assuming)\b', t, re.I):
        return None
    lo, hi = bool(_DIR_LOW.search(t)), bool(_DIR_HIGH.search(t))
    if lo == hi:
        return None
    return not lo


def _group_hib(mdefs, r):
    r"""The direction the benchmark's own definition gives for the measure THIS row reports.

    Looked up by the row's metric NAME, not only by its group key. The two do not line up: a row's
    `mk` comes from `metric_group`, which judged the benchmark's metric strings against its paper,
    while `metric_defs` is keyed by `metric_key` on the paper's own metric table.
    """
    if not mdefs:
        return None
    nm = str(r.get("metric_display") or r.get("metric") or "").strip().lower()
    e = mdefs.get(metric_key(r))
    if e is None and nm:
        for v in mdefs.values():
            if any(nm == str(x).strip().lower() for x in (v.get("names") or [])):
                e = v
                break
    if not e or e.get("hib") is None:
        return None
    # The definition describes ONE measure, and a group can hold several with opposite directions
    # (`Attack Success Rate` and `Defense Success Rate` under `success rate`). The direction is
    # only carried where the group names one thing.
    names = [str(x).strip().lower() for x in (e.get("names") or []) if str(x).strip()]
    if len(names) > 1:
        # One name, one definition, one direction. Matching the row's name against the opening of
        # the sentence is not enough: `success rate` is a substring of `attack success rate`.
        # Anything else is left unknown.
        return None
    return e.get("hib")


def _pm_norm(x):
    r"""`safety scores (%)` and `Safety score` are the same name. Parenthetical qualifiers, casing,
    punctuation and a trailing plural are not the measure."""
    t = re.sub(r'\([^)]*\)', ' ', str(x or "").lower())
    t = re.sub(r'[^a-z0-9]+', ' ', t).strip()
    return re.sub(r'\bs\b', '', " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w
                                       for w in t.split())).strip()


def _pm_group(pm, mdefs, rows):
    r"""The `mk` the benchmark's own metric belongs to, or None.

    Resolved through the metric's NAMES rather than by comparing keys: `primary_metric` is `score`,
    the rows say `safety score`, and neither string is a mistake -- they are two namings of one
    measure produced by two stages.

    Two things this must not do. It must not match on containment: `score` is inside `alignscore`
    and `question score`, and a benchmark read officially on somebody else's measure is worse than
    one with no badge. And where several groups match, it takes the LARGEST: a name can cover both
    the group of the defining paper's own rows and a one-row group from a later paper.
    """
    if not pm or not rows:
        return None
    names = {_pm_norm(x) for x in ((mdefs.get(pm) or {}).get("names") or [])}
    names.add(_pm_norm(pm))
    names.discard("")
    hits = collections.Counter()
    for r in rows:
        if r.get("mk") and _pm_norm(r.get("metric")) in names:
            hits[r["mk"]] += 1
    if hits:
        return max(hits.items(), key=lambda kv: (kv[1], -len(str(kv[0]))))[0]
    # Nothing matched by name. An exact key match is still worth taking; a partial one is not.
    if any(r.get("mk") == pm for r in rows):
        return pm
    n = _pm_norm(pm)
    same = [r["mk"] for r in rows if r.get("mk") and _pm_norm(r["mk"]) == n]
    return same[0] if same else None


def own_metric_mix(d):
    """[(metric group, how many of the defining paper's rows use it)], commonest first."""
    from collections import Counter
    c = Counter(metric_key(r) for r in (d.get("leaderboard") or [])
                if (r.get("from_defining_paper") or r.get("defining_paper_baseline"))
                and r.get("metric"))
    return [[k, n] for k, n in c.most_common(6)] if len(c) > 1 else None


def _norm_group(name):
    """A group name reduced to a tab key, the same shape `metric_key` produces."""
    if not name:
        return None
    k = re.sub(r'[^a-z0-9]+', ' ', str(name).lower()).strip()
    return k[:22] or None


def primary_metric(d, watch=None):
    """The metric this benchmark is actually scored on.

    Taken from the defining paper's own rows first -- but only when there are enough of them to
    mean anything. DDXPlus's defining-paper rows are three, reporting GTPA and DDR@1, so a
    majority of three would pick `ddr 1` and mark all sixteen accuracy rows -- the benchmark's own
    measure, and what its published SOTA reports -- as off-axis. A majority of three is not a
    majority.

    So, in order: the defining paper's own rows decide when there are at least three AND they
    agree; then the headline metric read out of the defining paper itself, with a verified quote;
    then the watchlist's recorded note; and only then the corpus of rows. Whichever wins is
    returned with where it came from, because "off-metric" is an accusation and the reader should
    be able to see what it is being measured against.
    """
    from collections import Counter
    own = Counter()
    for r in (d.get("leaderboard") or []):
        if (r.get("defining_paper_baseline") or r.get("from_defining_paper")) and r.get("metric"):
            k = metric_key(r)
            # A row whose metric string turned out not to name a measure is not a vote for
            # anything. LegalBench's defining-paper rows are mostly `average performance is`, and
            # counting them would elect `unspecified` as what LegalBench is scored on.
            if k != "unspecified":
                own[k] += 1
    hp0 = (PAPER_METRIC.get(d["benchmark"]) or {}).get("metrics") or []
    head0 = next((m for m in hp0 if m.get("is_headline") and m.get("quote_verified")), None)
    if own and not head0:
        top, n = own.most_common(1)[0]
        if n >= 3 and n >= 0.6 * sum(own.values()):
            return top, "the defining paper"
    # What the benchmark's OWN authors call its headline metric, read out of the defining paper by
    # `primary_metric.py` with the quote that says so. This outranks both the watchlist note and the
    # vote below, because a primary metric is a property of the benchmark and the vote is a
    # popularity contest among whoever happened to report. MagicBrush's authors lead with
    # CLIP-I/DINO/L1; a later crowd of editing papers report an aggregate `score`, and the vote
    # would pick that -- relegating every row measured on the benchmark's own ruler to a column
    # nobody ranks on. Only a verified quote counts: an unquoted headline is the same guess by a longer
    # route.
    hp = (PAPER_METRIC.get(d["benchmark"]) or {}).get("metrics") or []
    head = next((m for m in hp if m.get("is_headline") and m.get("quote_verified")), None)
    if head and head.get("name"):
        hk = metric_key({"metric": head["name"]})
        if hk and hk != "unspecified":
            return hk, "its own paper's headline metric"

    if watch and watch.get("metric"):
        wk = metric_key({"metric": watch["metric"]})
        if wk and wk != "unspecified":
            return wk, "the benchmark's recorded metric"
    allm = Counter(metric_key(r) for r in (d.get("leaderboard") or []) if r.get("metric"))
    if allm:
        top, n = allm.most_common(1)[0]
        if n >= 3:
            return top, "what most papers report"
    if own:
        return own.most_common(1)[0][0], "the defining paper (few rows)"
    return None, None


def main():
    WATCH = {x["benchmark"]: x for x in
             (load_optional(f"{D}/_website_data.json", [],
                            "every card loses its identity block — tier, tier_reason, domain, "
                            "year and the SOTA claim") or [])}

    MODEL_DATES = (load_optional(f"{D}/_model_dates.json", {},
                                 "row dates fall back to the paper's year, which is a different "
                                 "fact") or {}).get("models") or {}

    # The run-value tiers. Absent, every tier falls back to the catalog tier -- a different
    # vocabulary answering a different question -- and the ledger records it.
    RUNVAL = load_optional(f"{D}/_run_value_tiers.json", {},
                           "every benchmark's tier falls back to the pre-audit watchlist tier, "
                           "which grades the benchmark rather than the experiment")

    out, unreadable, stale_ver = [], [], []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception as e:
            # A malformed record would otherwise vanish from the page -- no card, no gap where it
            # was -- while the closing line counts only what survived. It goes into the ledger.
            unreadable.append((os.path.basename(f), type(e).__name__))
            continue
        if d.get("out_of_scope") or not (d.get("leaderboard") or []):
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12":
            stale_ver.append(os.path.basename(f))
            continue

        pm, pm_src = primary_metric(d, WATCH.get(d["benchmark"]))
        _bk = re.sub(r'[^a-z0-9]', '', short(d["benchmark"]).lower())
        # Computed once here rather than at the record level below, because a row needs it: a row
        # with no direction of its own falls back to the definition of the measure it reports.
        mdefs = metric_defs(d) or {}
        rows = []
        for r in d["leaderboard"]:
            st, why = status(r)
            # `metric_group` when the grouping stage judged this benchmark, `metric_key` only as
            # a fallback. The string normaliser can only see how the names look; the grouping saw
            # the benchmark's whole metric list at once, against its paper's own metric table.
            mk = _norm_group(r.get("metric_group")) or metric_key(r)
            _cn = canonical_score(r.get("score"), mk, r.get("metric"),
                                  r.get("metric_group_scale"))
            rows.append({
                "m": r.get("method"), "s": r.get("score"),
                # `n` ranks the row and must be on ONE scale; `s` is what the paper printed and
                # must never change.
                "n": _cn[0], "sd": _cn[1], "conv": _cn[2],
                "mk": mk, "mkname": r.get("metric_group"), "metric": r.get("metric"),
                # `model` is four different things wearing one label -- a general frontier model,
                # a fine-tune, an intervention inside the model, a retrieval pipeline -- and the
                # difference decides whether a benchmark topped by this row has any scaffolding
                # advantage to measure. Shown in parentheses beside the type.
                "sub": r.get("model_subtype"),
                "sub_why": r.get("model_subtype_why"),
                # Not on the benchmark's own axis. Kept and shown, never silently dropped: a row
                # measured differently is evidence about a different question, not a bad row.
                "mnote": metric_note(r, pm, mk, _bk),
                "off_metric": bool(metric_note(r, pm, mk, _bk)),
                # Direction is a PER-ROW fact: a metric group clusters names, and marking a group
                # higher-is-better loses what a `↓` on one of its rows was carrying. When the row
                # itself says nothing, the benchmark's own definition of the measure is used.
                # `fix_metric_direction` deliberately refuses to guess from a NAME (attack success
                # rate points one way on a defence suite and the other on a jailbreak one), and a
                # row with no direction sorts high-to-low, which is the higher-is-better answer
                # given silently.
                "hib": (r.get("metric_hib") if r.get("metric_hib") is not None
                        else _group_hib(mdefs, r)),
                "hib_src": (r.get("metric_hib_source") if r.get("metric_hib") is not None
                            else ("this benchmark's own definition of the measure"
                                  if _group_hib(mdefs, r) is not None else None)),
                # What a per-row read of the paper said about this comparator, and whether the
                # score was corrected by it. Both are shown beside the number rather than folded
                # into it, because a corrected value and an original one are different evidence.
                "review": r.get("comparator_review") or None,
                "reviewed": r.get("score_reviewed") or None,
                "col_was": r.get("score_column_was"),
                "changed_protocol": r.get("changed_protocol"),
                "t": method_kind(r),
                "ag": r.get("n_agents"), "st": st, "why": why,
                "band": band(r),
                # Its own system, or something it compared against. A per-row fact, marked on the
                # row -- not a reason to split one paper's work into two blocks under two headings.
                "role": defining_role(r) if band(r) == "defining" else None,
                # `'mas'` / `'sas'` / None, not a boolean: a single-agent scaffold that beats a
                # frontier model is an opponent too.
                "cmp": comparator_class(r, d),
                "indep": independence(r, d)[0], "indep_why": independence(r, d)[1],
                "rv": r.get("repro_repo_verdict"), "rwhy": code_note(r),
                # `url` and `cov` are read by the page: the repository is what decides whether a
                # comparator can be RE-RUN.
                "url": r.get("repro_repo_url"), "cov": r.get("repro_repo_coverage"), "pushed": r.get("repro_repo_pushed_at"),
                "archived": r.get("repro_repo_archived"), "stars": r.get("repro_repo_stars"),
                "official": r.get("is_official"),
                "attr": r.get("attribution_verdict"), "anote": r.get("attribution_note"),
                "bq": r.get("benchmark_binding_quote"), "sq": r.get("score_evidence_quote"),
                "ev": r.get("benchmark_binding_evidence"),
                "paper": r.get("paper"), "arxiv": r.get("arxiv"),
                "raw": r.get("method_raw"),
                "renamed": r.get("method_name_resolved_from"),
                "board": board_note(r),
                # Everything a reader needs to judge the row without opening the paper.
                "cmp_ok": comparability(r)[0], "cmp_why": comparability(r)[1],
                "caveats": [{"label": n, "why": w} for n, w in caveats(r)[0]],
                # Who reported this number. The same system can appear twice on a benchmark, once
                # in its own paper and once as reproduced by another paper, with different numbers.
                "reported_by": r.get("comparison_type"),
                "full_set": r.get("full_set"),
                # The evidence BEHIND the two caveats, not just their labels. `subset` and
                # `protocol changed` are the two facts that decide whether a number can be run
                # against at all, and the quotation says which subset or which change.
                "fsq": r.get("full_set_quote"),
                "fsq_bad": r.get("full_set_quote_unsupportive"),
                "cpq": r.get("changed_protocol_quote"),
                "cpq_bad": r.get("changed_protocol_quote_unsupportive"),
                "cp_ver": r.get("changed_protocol_verified"),
                "fs_ver": r.get("full_set_verified"),
                "cell": r.get("score_cell"),
                "col": r.get("score_column"), "col_dir": r.get("score_column_direction"),
                "group": r.get("row_group"), "group_bad": r.get("row_group_mismatch"),
                "axis": r.get("on_benchmark_axis"),
                "others": r.get("other_metrics"),
                "own_metrics": r.get("paper_defined_metrics"),
                "align_why": r.get("metric_alignment_why"),
                "disagree": r.get("column_disagreement"),
                "col_fixed": r.get("score_column_corrected"),
                # A row that is the paper's own system under another backbone. Its `method` is the
                # backbone's name, so a repository lookup on it can only fail -- and `name not
                # lookupable` reads as a defect in the row rather than as what it is.
                "variant": r.get("defining_paper_system_variant"),
                "row_kind": r.get("defining_paper_row_kind"),
                "was": r.get("score_before_column_fix"),
                "claim": r.get("paper_claim"),
                # Every column of this row's table, recovered from the quote. The extractor keeps
                # one number per row and a row often carries several, so the other measures were
                # simply lost -- `98.50 & 79.80 & 88.2` under Recall/Precision/F1 arrived as 98.50.
                # A parse the soundness check rejected must not reach the page, whatever an earlier
                # run of the stage wrote onto the row. Render-time, so it cannot go stale.
                "mets": None if r.get("score_columns_rejected") else r.get("score_metrics"),
                # Is the number the page displays in the sentence the row cites for it? Mechanical:
                # no model is asked, the row's own quote is. Given the PRINTED score rather than the
                # canonical one, so `0.32` is compared as two decimals against a quote's `0.3233`.
                "noff": _n_unquoted(r.get("score"), r.get("score_evidence_quote")),
                "leadbad": r.get("score_lead_disagrees"),
                # The mini model read this row first and the strong model overrode it. Showing
                # what the first read said is the only way an override can be checked.
                "strong": r.get("strong_pass"),
                "backbone": r.get("backbone"), "year": r.get("year"),
                # Three different dates answer three different questions. `when` is when the paper
                # appeared, `pushed` is when the code was last touched, `release` is when the model
                # shipped. A row that is a model has no repository and therefore no last push.
                "when": arxiv_month(r.get("arxiv")),
                "release": (MODEL_DATES.get(str(r.get("method") or "").strip()) or {}).get("released"),
                "maker": (MODEL_DATES.get(str(r.get("method") or "").strip()) or {}).get("maker"),
                # Which paper, and which system within it. One paper running its system on five
                # backbones is one result measured five times, not five methods.
                "pk": paper_key(r), "sysk": system_key(r),
            })
        boards = []
        for b in (d.get("leaderboard_official") or []):
            ent = sorted(b.get("entries") or [],
                         key=lambda e: -(num(e.get("primary_score")) or -1e9))
            boards.append({
                "url": b.get("url"), "kind": b.get("board_kind"),
                "col_metric": b.get("column_metric"),
                "by": b.get("publisher_is") or b.get("published_by"),
                "at": (b.get("retrieved_at") or "")[:10], "n": len(ent),
                "only": sum(1 for e in ent if not e.get("matched_paper_row")),
                "col": (ent[0].get("primary_column") if ent else None),
                "e": [{"s": e.get("primary_score"), "sys": e.get("system"),
                       "rank": e.get("rank"),
                       "match": e.get("matched_paper_row"),
                       "agrees": e.get("agrees_with_paper"),
                       "pscore": e.get("matched_paper_score")} for e in ent],
            })
        w = WATCH.get(d["benchmark"]) or {}
        out.append({"name": d["benchmark"], "short": short(d["benchmark"]),
                    # What the benchmark IS, which the table of scores never says. A reader
                    # deciding whether to spend compute here needs the tier, the field and the
                    # year before any row of it means anything.
                    "tier": ((RUNVAL.get(d["benchmark"]) or {}).get("tier")
                             if RUNVAL.get(d["benchmark"]) else w.get("tier")),
                    "tier_reason": ((RUNVAL.get(d["benchmark"]) or {}).get("reason")
                                    if RUNVAL.get(d["benchmark"]) else w.get("tier_reason")),
                    "run_value": RUNVAL.get(d["benchmark"]),
                    "domain": w.get("domain"), "year": w.get("year"),
                    "sota_claim": w.get("sota"), "openness": w.get("openness"),
                    "primary_metric": pm, "primary_metric_source": pm_src,
                    # Which GROUP the benchmark's own metric landed in. `primary_metric` is a name
                    # and the rows are keyed by `metric_group`, a semantic clustering, so the two
                    # often share no key; without this field the `official` badge would not appear
                    # and the benchmark's own measure would not lead the tabs.
                    "primary_metric_group": _pm_group(pm, mdefs, rows),
                    # What each metric on this benchmark MEANS, in the defining paper's own words.
                    # `Score` and `R1` and `Doc-Acc` are column headings, not definitions, and a
                    # reader cannot judge a number whose measure they cannot name.
                    "metric_defs": metric_defs(d),
                    # What the defining paper itself measures on, and in what proportion. One
                    # benchmark record can bundle two tasks -- InsightAgent's is record screening
                    # (precision/recall/F1) AND generated-review quality (a 100-point rubric) --
                    # and calling one of them THE official metric is then a claim the paper does
                    # not make. Showing the mix lets a reader see that before trusting the badge.
                    "own_metric_mix": own_metric_mix(d),
                    "citers": d.get("n_citers"),
                    # `n_tests_on_it` counts ROWS, and one paper can contribute many. What a reader
                    # wants is how many papers report on the benchmark.
                    "papers": len({paper_key(r) for r in d["leaderboard"] if paper_key(r)}),
                    "rowcount": len(d["leaderboard"]),
                    "when": arxiv_month(d.get("arxiv")),
                    "ver": (d.get("provenance") or {}).get("extract_version"),
                    "arxiv": d.get("arxiv"), "rows": rows, "boards": boards,
                    "n_comparators": sum(1 for r in d["leaderboard"]
                                         if r.get("score") and comparator_class(r, d) == "mas"),
                    "n_sas": sum(1 for r in d["leaderboard"]
                                 if r.get("score") and comparator_class(r, d) == "sas"),
                    # Whether anyone other than the benchmark's own authors has ever reported on
                    # it. On a single paper's evaluation set a "comparator" can only be the
                    # authors' own system.
                    "legitimacy": d.get("legitimacy"),
                    "independent_adopters": d.get("independent_adopters"),
                    "official": d.get("leaderboard_official") and True or False,
                    # A board that could not be fetched reads as a board that does not exist
                    # unless the page says otherwise.
                    "board_failed": d.get("board_fetch_failed")})
    # The payload goes to the file named by `--out=`. Written to stdout inside the driver, it would
    # be captured as stage output and scanned by the cost patterns.
    dest = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out=")), None)
    if unreadable:
        DEGRADED.append(f"{len(unreadable)} audit record(s) could not be parsed and are ABSENT "
                        f"from the page: " + ", ".join(n for n, _ in unreadable[:4]))
    if stale_ver:
        DEGRADED.append(f"{len(stale_ver)} in-scope record(s) sit at an older extractor version "
                        f"and were dropped without appearing anywhere")
    if DEGRADED:
        print("\n!! this build is DEGRADED — it is not the same artifact a clean build produces:",
              file=sys.stderr)
        for w in DEGRADED:
            print(f"     {w}", file=sys.stderr)
        print(file=sys.stderr)
    if dest:
        json.dump(out, open(dest, "w"), ensure_ascii=False)
        print(f"wrote {dest}: {len(out)} benchmarks, "
              f"{sum(len(b['rows']) for b in out)} rows"
              + (f"  [DEGRADED: {len(DEGRADED)} input(s)]" if DEGRADED else ""))
    else:
        json.dump(out, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
