#!/usr/bin/env python3
"""Benchmark audit: the `resolve` and `extract` stages, and the helpers other audit scripts import.

Design principles:
  - Every SEMANTIC judgment is a model call. Code is used only for mechanical facts
    (HTTP, caching, pagination, set overlap, counting, string slicing).
  - One input -> many outputs. All questions about one context are answered by a
    SINGLE structured call. Context is never re-sent per sub-question.
  - The one remaining heuristic (full-text name pre-filter for recall) is declared
    in the output record as `declared_heuristics`.

Stages:
  A. resolve  (1 STRONG call/benchmark): given candidate papers (title+abstract), decide
     which one DEFINES the benchmark, plus canonical name, aliases, domain, coding-scope.
  B. extract  (1 MINI call/citing paper): all fields at once. Escalates to STRONG in one
     pass for low-confidence or score-setting rows.
  C. assemble (pure code): leaderboard, adoption via author-id overlap, legitimacy thresholds.
"""
import os
import json, re, os, sys, time, threading, hashlib, datetime, glob, urllib.request, urllib.parse, urllib.error, html
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config
litellm.drop_params = True

# ---- stage versions: bump ONLY the stage you changed; other stages stay cached ----
RESOLVE_VERSION = "r1"     # bump when RESOLVE_P / resolution logic changes
EXTRACT_MAXTOK = 8000
# The defining paper's own table is read by one call per benchmark, on a prompt that changes
# independently of the per-citer extractor. It has its own version so that changing it does not
# invalidate every cached per-citer extraction.
SELFTABLE_VERSION = "s2"   # s2: the paper's whole results table, not only the system it proposes
# The retry answers one question with a short JSON object that carries an evidence quote, and a
# quote from a wide results row is long.
RETRY_MAXTOK = 4000
# A whole baseline table with a quote per row needs this much. The cap is in the cache key below
# so that raising it never serves truncated answers back.
SELFTABLE_MAXTOK = 4000      # one row carries an evidence array
EXTRACT_VERSION = "e12"    # e12: binding may be a chain of individually-verified spans, not one sentence
PIPELINE_VERSION = "v3"
# Prior extract versions, newest first. For a paper that a previous extractor judged NOT to test
# the benchmark, a newer version asks the same question, over the same context, of the same model,
# so those negative answers are carried forward and marked instead of being asked again.
# e11 is deliberately absent: carry-forward is sound only if the prior judgment was made on sound
# input, and e11 judged a truncated context (the first characters of the paper instead of the
# name-centred windows).
PRIOR_EXTRACT_VERSIONS = ("e10", "e9", "e8", "e7", "e6", "e5", "e3", "e2")
TESTABILITY_VERSION = "t3"  # blockers-based, full-text extraction (aligned with patch_testability.py)

# ---------------- config (mechanical) ----------------
# The data root, the endpoint, the model names and the keys are decided in config.py.
D = config.D
OUT, CIT, FT = f"{D}/_v3_audit", f"{D}/_p2_citers", f"{D}/_p2_fulltext"   # reuse warm caches
REC_OUT = f"{D}/_v3_recovery"     # where --only-dropped writes; never the live record
LLMC = f"{D}/_llm_cache"        # per-stage LLM result cache (survives prompt/rule changes elsewhere)
for d in (OUT, REC_OUT, CIT, FT, LLMC): os.makedirs(d, exist_ok=True)

def _ck(*parts):
    """Cache key over (stage, version, model, inputs) — mechanical."""
    return hashlib.sha1("||".join(str(p) for p in parts).encode()).hexdigest()[:20]
def cache_get(k):
    p = f"{LLMC}/{k}.json"
    if os.path.exists(p):
        try: return json.load(open(p))
        except Exception: return None
    return None
def cache_put(k, v):
    try: json.dump(v, open(f"{LLMC}/{k}.json", 'w'), ensure_ascii=False)
    except Exception: pass
GW_KEYS = config.api_keys()        # used in rotation, one key per call
S2KEYS = [k.strip() for k in config.semantic_scholar_key().split(",") if k.strip()]
BASE = config.BASE
MINI, STRONG = config.MODEL_SMALL, config.MODEL
S2_GAP, LLMW, FTW = 1.5, 10, 20   # seconds between Semantic Scholar calls per key; model workers; full-text workers
# Prices are looked up, not remembered: litellm's table first because it is maintained, the literal
# table below as a dated fallback for machines without it. The resolved rates and their source go
# into each record's provenance, so a printed cost stays checkable after a price change.
PRICE_FALLBACK_DATE = "2026-07-31"
_PRICE_FALLBACK = {MINI: (0.75, 4.50), STRONG: (2.50, 15.00)}


def _prices():
    out, src = {}, {}
    for m, fb in _PRICE_FALLBACK.items():
        bare = m.split("/")[-1]
        got = None
        try:
            import litellm as _ll
            for k in (m, bare, f"azure_ai/{bare}", f"azure/{bare}"):
                d = _ll.model_cost.get(k)
                if d and d.get("input_cost_per_token"):
                    got = (d["input_cost_per_token"] * 1e6,
                           (d.get("output_cost_per_token") or 0) * 1e6)
                    src[m] = f"litellm:{k}"
                    break
        except Exception:
            pass
        out[m] = got or fb
        src.setdefault(m, f"builtin@{PRICE_FALLBACK_DATE}")
    return out, src


PRICE, PRICE_SRC = _prices()
ONLY = None
TIERS = ("T1",)
_av = sys.argv[1:]
if "--tier" in _av:
    TIERS = tuple(t.strip() for t in _av[_av.index("--tier") + 1].split(",") if t.strip())
    _av = [x for i, x in enumerate(_av) if i not in (_av.index("--tier"), _av.index("--tier") + 1)]
# --force re-runs a named benchmark even when its record is already at the current version, so a
# fix can be tested on one benchmark without bumping the version stamp for every record.
FORCE = "--force" in _av
_av = [x for x in _av if x != "--force"]
# --sample N: run a spread of N benchmarks instead of all of them, to validate a change. Taken at
# a fixed stride over the sorted list rather than the first N, because the list is alphabetical
# and the first N share nothing but their initial letter.
# --redo-evidenced: re-run only the benchmarks whose record already carries the evidence fields.
# After a prompt change these are the records that must be rebuilt to stay consistent with each
# other; re-running the older records is a separate decision.
REDO_EVIDENCED = "--redo-evidenced" in _av
_av = [x for x in _av if x != "--redo-evidenced"]
# --only-dropped: extract ONLY the papers already listed in each record's `dropped_rows`, and write
# the result to `_v3_recovery/` instead of `_v3_audit/`. The live record is read (for the list) and
# never written, so a recovery pass cannot move a verdict that is already on the page; merging the
# rows it finds is a separate, explicit step (`merge_recovered_rows.py`).
ONLY_DROPPED = "--only-dropped" in _av
_av = [x for x in _av if x != "--only-dropped"]
SAMPLE = 0
if "--sample" in _av:
    _i = _av.index("--sample"); SAMPLE = int(_av[_i + 1])
    _av = [x for j, x in enumerate(_av) if j not in (_i, _i + 1)]
STAGE_MODE = "all"
if "--stage" in _av:
    _i = _av.index("--stage"); STAGE_MODE = _av[_i + 1]
    _av = [x for j, x in enumerate(_av) if j not in (_i, _i + 1)]
if _av and not _av[0].startswith("-"):
    ONLY = _av[0]
_lock = threading.Lock(); usage = {MINI: [0, 0], STRONG: [0, 0]}; _gk = [0]

# ---------------- mechanical helpers ----------------
def llm(model, prompt, maxtok=1400):
    config.require_endpoint()
    last = None
    for att in range(6):
        with _lock: key = config.api_key(_gk[0]); _gk[0] += 1
        try:
            r = litellm.completion(model=model, api_key=key, api_base=BASE, timeout=120,
                                   messages=[{"role": "user", "content": prompt}], max_tokens=maxtok)
            u = r.usage
            with _lock: usage[model][0] += u.prompt_tokens; usage[model][1] += u.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            last = str(e)
            if '429' in last or 'rate' in last.lower(): time.sleep(min(2 ** att, 30)); continue
            time.sleep(1.5)
    raise RuntimeError(f"LLM failed: {last[:120]}")

def jparse(s):
    m = re.search(r'\{.*\}', s or "", re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None

def _http(url, timeout=40, headers=None):
    h = {"User-Agent": "audit/3.0"}
    if headers: h.update(headers)
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout)

_s2lock = threading.Lock(); _s2next = {}
def _pick_key():
    if not S2KEYS: return None, 0.0
    with _s2lock:
        now = time.time()
        k = min(S2KEYS, key=lambda kk: _s2next.get(kk, 0.0))
        t = _s2next.get(k, 0.0); wait = max(0.0, t - now)
        _s2next[k] = max(now, t) + S2_GAP
    return k, wait

def s2_get(url, timeout=55):
    for att in range(20):
        k, wait = _pick_key()
        if wait > 0: time.sleep(wait)
        try:
            return json.load(_http(url, timeout, headers={"x-api-key": k} if k else None))
        except urllib.error.HTTPError as e:
            if e.code == 429: time.sleep(1.2 + att * 0.4); continue
            if att >= 3: raise
            time.sleep(1.5)
        except Exception:
            if att >= 3: raise
            time.sleep(1.5)
    raise RuntimeError("s2 exhausted")

REFETCHED = set()
try:
    REFETCHED = {os.path.basename(_p)[:-4].replace('_', '/')
                 for _p in json.load(open(f"{D}/_bad_fulltext.json"))}
except Exception:
    pass

from fulltext_lib import fulltext, source_of, is_latex, split_bib  # shared channel: LaTeX -> PDF -> ar5iv

# What `snippets` can compose, at its own limits: name windows + experimental setup + appendix,
# plus their separators. The extraction calls cut the composed context to this length. The cap is
# derived from the composer's own parameters, so widening the composer cannot leave a smaller cap
# behind in a consumer (a smaller cap cuts the appendix, which is concatenated last).
CTX_CAP = 9000 + 9000 + 6000 + 200


def snippets(text, names, width=800, cap=9000, setup_chars=9000, appendix_chars=6000):
    r"""Context for one paper.

    Two questions are asked of this text and they want different evidence. "Does this paper
    evaluate on benchmark X" is answered where X is named, so name-centred windows are right.
    "How was this number sampled" is answered in Experimental Setup and often only in the
    appendix, where X is usually not named at all.

    What goes in, and why:

      name windows       the only place the benchmark is discussed as such
      experimental setup where most papers that state a sampling regime state it
      appendix           where some papers state it, and nowhere else
      related work       EXCLUDED. A sampling regime stated there is somebody else's method;
                         feeding it invites reading another paper's facts as this one's.
      bibliography       EXCLUDED. `citation_anchor` reads \cite keys and bibliography entries
                         directly; it is a mechanical match, and the model never needs to see
                         references.

    The whole paper is not sent: it costs several times more and brings in exactly the two
    sections excluded above.

    This one input feeds one call that answers every extraction field, so what it omits is
    omitted from all of them at once.
    """
    body = _strip_related_work(strip_latex_comments(text))
    low = body.lower()
    # Every mention gets a window, not only the first few: a paper can name the benchmark dozens of
    # times and state its result mid-paper. Overlapping windows are merged; the first stays first
    # (where the paper introduces the benchmark), then the windows that carry two or more decimal
    # numbers, which is where results are, then the rest. Ordering is mechanical: it decides what
    # fits under the cut, not what it means.
    spans = []
    for a in names:
        i = 0
        while True:
            j = low.find(a.lower(), i)
            if j < 0: break
            spans.append((max(0, j - width), j + len(a) + width)); i = j + len(a)
    spans.sort(); merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    out = [body[s:e] for s, e in merged]
    if out:
        _num = [w for w in out[1:] if len(re.findall(r'\d+\.\d+', w)) >= 2]
        out = out[:1] + _num + [w for w in out[1:] if w not in _num]
    # Budget by structure, not by slicing the concatenation: a blind cut of the joined text always
    # takes the appendix first, because it is concatenated last. So each part is taken whole, and
    # if the total is over budget the NAME WINDOWS give way. They are highly redundant (the
    # benchmark is discussed the same way in each), while the setup section and the appendix are
    # each said once.
    win = " … ".join(dict.fromkeys(out))[:cap]
    clean_text = strip_latex_comments(text)
    setup = setup_section(clean_text, setup_chars)
    appx = appendix_section(clean_text, appendix_chars)
    # `appendix_scope` (windows around sampling cues instead of the whole section) is kept below
    # and NOT used. The extractor does not read the appendix only for scope; it reads the whole
    # context as one paper, and a narrower appendix loses verified rows elsewhere.
    over = (len(win) + len(setup) + len(appx)) - CTX_CAP
    if over > 0:
        # Never below a third of its budget: name windows are the only place the benchmark is
        # discussed AS the benchmark, so starving them entirely would answer a different question.
        win = win[:max(cap // 3, len(win) - over)]
    return win + setup + appx


_REL_HEAD = re.compile(r'\\(?:sub)*section\*?\{[^}]{0,40}related\s+work[^}]{0,20}\}', re.I)
_SETUP_HEAD = re.compile(
    r'\\(?:sub)*section\*?\{[^}]{0,80}?'
    r'(experimental?\s+(setup|setting|detail|protocol)|implementation\s+detail|'
    r'evaluation\s+(setup|setting|protocol|detail)|setup)'
    r'[^}]{0,40}\}', re.I)
# Cues for the appendix sentences that say how much of the benchmark a paper evaluated on (used by
# `appendix_scope`).
_SCOPE_CUE = re.compile(
    r'\b(we (?:randomly )?(?:sample|select|subsample|use|evaluate)|'
    r'randomly (?:sampled|selected|chosen)|a (?:random )?subset|subset of|out of (?:the )?\d|'
    r'first \d+|\d+ (?:instances?|examples?|questions?|tasks?|samples?|problems?)|'
    r'due to (?:the )?(?:cost|budget|compute|time|API)|full (?:test )?set|entire (?:test )?set|'
    r'test split|evaluation set|held-?out)\b', re.I)

# `\appendix` and a section titled "Appendix" catch most appendices. `\begin{appendices}` and the
# bare `\appendices` are the IEEE template's way of saying the same thing.
_APPX_HEAD = re.compile(
    r'\\appendix\b|\\appendices\b|\\begin\{appendices\}|'
    r'\\(?:sub)*section\*?\{\s*appendi[^}]{0,30}\}', re.I)


_COMMENT = re.compile(r'(?<!\\)%.*$', re.M)


def strip_latex_comments(text):
    r"""Remove what the authors deleted.

    A `%` starts a comment in LaTeX, and a table an author cut but did not delete stays in the
    source with every line commented out. Read as content, a row of such a table becomes a result
    the paper never reported.

    `\%` is an escaped literal percent and is left alone -- it is how every paper writes "82.1\%",
    so treating it as a comment would truncate the numbers this pipeline exists to read.
    """
    return _COMMENT.sub("", text or "")


def _strip_related_work(text):
    r"""Drop the related-work section. Its sampling regimes belong to other people's methods.

    The section ends at the next heading AT THE SAME LEVEL OR HIGHER, not at the next heading of
    any level. `\(?:sub)*section` matches `\subsection` too, so a related-work section organised
    into subsections would otherwise end at its first subsection heading: the title would go and
    the whole body, with other people's results, would stay.

    Level-aware rather than section-only: a paper that files related work as a subsection of
    Background would otherwise lose every sibling subsection that follows it.
    """
    m = _REL_HEAD.search(text or "")
    if not m:
        return text or ""
    depth = m.group(0).count("sub")
    nxt = re.search(r'\\(?:sub){0,%d}section\*?\{' % depth, text[m.end():])
    end = m.end() + (nxt.start() if nxt else 4000)
    return text[:m.start()] + text[end:]


# A reference list naming a benchmark says the paper CITED it, which is the one thing already known
# about every paper here -- they were found by following citations. `split_bib` handles the .bib and
# .bbl that `_latex` appends under a marker; it does nothing for a bibliography written inline in
# the main .tex (a `thebibliography` environment or `@inproceedings{...}` entries), which is what
# this removes.
_BIB_ENV = re.compile(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', re.S)
_BIB_ENTRY = re.compile(r'@(?:inproceedings|article|misc|book|incollection|techreport|phdthesis|'
                        r'inbook|proceedings|unpublished)\s*\{', re.I)


def strip_bibliography(text):
    r"""Remove the reference list, in both forms a cached paper carries it."""
    if not text:
        return text or ""
    t = _BIB_ENV.sub(" ", text)
    m = _BIB_ENTRY.search(t)
    if m:
        # Entries run to the end of the file in every source seen; cutting at the first is right
        # and is also the conservative direction -- a body sentence never follows the bibliography.
        t = t[:m.start()]
    return t


def _section_from(text, head, cap, label):
    if not text:
        return ""
    m = head.search(text)
    if not m:
        return ""
    return f"\n\n=== {label} ===\n" + text[m.start(): m.start() + cap]


def setup_section(text, cap=9000):
    """The experimental-setup section. Section-bound, not a positional proxy for it."""
    return _section_from(text, _SETUP_HEAD, cap, "EXPERIMENTAL SETUP")


def appendix_scope(text, cap=6000, width=350, most=6):
    """The parts of the appendix that say how much of the benchmark was evaluated on.

    Windows around the cue, exactly like the name windows, rather than the section wholesale.
    Returns empty when the appendix says nothing about scope, which is the majority case -- and an
    empty return is the right answer there, not a failure.
    """
    whole = appendix_section(text, 60000)
    body = whole.split("\n", 1)[1] if "\n" in whole else whole
    if not body.strip():
        return ""
    hits = [body[max(0, x.start() - width): x.end() + width] for x in _SCOPE_CUE.finditer(body)]
    if not hits:
        return ""
    return "\n\n=== APPENDIX (evaluation scope) ===\n" + \
           " … ".join(dict.fromkeys(hits[:most]))[:cap]


def appendix_section(text, cap=6000):
    """The head of the appendix, where some papers state their sampling regime and nowhere else."""
    return _section_from(text, _APPX_HEAD, cap, "APPENDIX")


def citers(pid):
    cf = f"{CIT}/{pid}.json"
    if os.path.exists(cf): return json.load(open(cf))
    fields = "paperId,title,abstract,year,externalIds,isInfluential,authors"; out = []; off = 0
    try:
        while off < 10000:
            d = s2_get(f"https://api.semanticscholar.org/graph/v1/paper/{pid}/citations?fields={fields}&limit=1000&offset={off}", 60)
            page = d.get("data", []); out += [x for x in page if x.get("citingPaper")]
            if len(page) < 1000: break
            off += 1000
    except Exception: pass
    json.dump(out, open(cf, 'w')); return out

# ---------------- STAGE A: resolution (LLM judgment, 1 call) ----------------
RESOLVE_P = """You are auditing evaluation benchmarks for a research paper. Be strict and literal.

BENCHMARK AS LISTED: "{bench}"
Extra context: domain="{dom}" curated_paper_url="{url}"

CANDIDATE PAPERS (from a literature search):
{cands}

Decide, reading the titles and abstracts:
1. Which candidate is the paper that **INTRODUCES/DEFINES** this benchmark or dataset?
   A paper that merely *evaluates on* or *uses* the benchmark is NOT the defining paper.
   If none of the candidates defines it, return defining_index = -1.
2. What names/aliases do papers actually use to refer to this benchmark in their text?
   Give the distinctive strings only (no generic words like "multi-hop" or "benchmark").
3. Classify its domain, and whether it is a CODING/software-engineering benchmark.
4. Does this look like a standalone benchmark, or an evaluation set defined inside one
   paper for that paper's own experiments?
5. VARIANT CHECK: is the entity named above a VARIANT/SUBSET/TRACK of a larger parent
   benchmark (e.g. "AgentBench FC" is the function-calling track of AgentBench; "Seal-0" is a
   split of SealQA)? If so, name the parent. Note whether the defining paper you picked
   defines the VARIANT itself or only the PARENT - these are different things, and a paper
   that defines only the parent does NOT define the variant.

Return ONLY JSON:
{{"defining_index": int,
  "defining_reason": string,
  "canonical_name": string,
  "aliases": [string],
  "domain": string,
  "is_coding_domain": bool,
  "looks_like_single_paper_evalset": bool,
  "is_variant": bool,
  "parent_benchmark": string|null,
  "defining_paper_defines": "variant|parent_only|both",
  "confidence": number}}"""

# ---------------- STAGE B: extraction (LLM judgment, 1 call, ALL fields) ----------------
VARIANT_CLAUSE = """
IMPORTANT - THIS ENTRY IS A VARIANT: the audit target is "{bench}", which is a
{scope} of the parent benchmark "{parent}". The paper that defines it defines the PARENT, not
this variant. Many papers evaluate on the PARENT without touching this variant.
You MUST distinguish them:
  evaluated_target = "variant" : the paper evaluates on THIS specific variant/subset/task
  evaluated_target = "parent"  : the paper evaluates on the parent benchmark generally
  evaluated_target = "neither" : the paper only mentions it
Set tests_on_benchmark = true ONLY when evaluated_target == "variant".
Also report parent results separately in parent_score when evaluated_target == "parent".
"""

EXTRACT_P = """Benchmark under audit: "{bench}" (aliases: {aliases})
{variant_clause}

Excerpts from a citing paper (context around every mention of the benchmark):
{ctx}

Answer ALL of the following from these excerpts in ONE JSON object. Be faithful; if the
excerpts do not support a field, use null rather than guessing.

Return ONLY JSON:
{{"tests_on_benchmark": bool,      // did THIS paper run its own method on the benchmark and report a result?
  "method_name": string|null,
  "backbone": string|null,          // the underlying LLM/model the method runs on
  "backbone_quote": string|null,    // REQUIRED if backbone non-null: the exact text naming it.
                                    // Which model a method ran on decides whether two rows are
                                    // comparable, so it is gated like the rest, not asserted.
  "method_type": "model|single_agent|multi_agent",   // model=plain LLM/prompting; single_agent=one agent w/ tools/CoT; multi_agent=>=2 agents w/ inter-agent communication
  "method_type_reason": string,     // WHY this type. Say plainly whether the named thing is a
                                    // SOLVER -- a system that attempts the benchmark's tasks --
                                    // or the ENVIRONMENT/harness the tasks run in, or the
                                    // benchmark's own reference implementation. A row reporting an
                                    // environment is not a competitor, however many agents it
                                    // contains, and this field is the only place that distinction
                                    // can be read back.
  "absolute_score": string|null,    // ABSOLUTE headline number on this benchmark, not a relative
                                    // delta. When the paper reports several settings and no
                                    // overall figure, leave this null and fill score_settings --
                                    // do NOT promote one setting to stand for the whole.
  "score_settings": [                 // EVERY setting this paper reports for this method on this
                                      // benchmark, when it reports more than one. A benchmark is
                                      // often split by domain, split, or interaction mode, and a
                                      // paper reports a number for each: tau-bench is Retail and
                                      // Airline, each non-interactive and interactive, four numbers
                                      // on one line. Listing only the first silently reports the
                                      // easiest of them. Leave empty when a single number is given.
    {{"setting": string,              // e.g. "Retail, non-interactive", "test split", "hard subset"
      "score": string,
      "quote": string}}               // the exact text this number came from
  ],
  "score_evidence_quote": string|null,  // REQUIRED whenever absolute_score is non-null: copy the
                                        // EXACT sentence or table line from the text above that
                                        // contains this number. Do not paraphrase. If you cannot
                                        // find such a line, set absolute_score to null instead.
  "benchmark_binding_quote": string|null,  // REQUIRED whenever tests_on_benchmark is true: the
                                        // exact text that ties this measurement to THIS benchmark
                                        // and NAMES it. Copy it verbatim. When one sentence does
                                        // all of it, this is enough and you may leave the list
                                        // below empty.
  "benchmark_binding_evidence": [       // Use this when NO single sentence carries the binding --
                                        // which is the common case in a comparison table. The
                                        // caption says "four multi-hop QA datasets", the column
                                        // header says "Bamb.", and the setup section says what
                                        // "Bamb." stands for: three separate spans, each verbatim
                                        // in the paper, which together establish that this number
                                        // is this benchmark's. Give each span and what it does.
                                        // Do NOT paraphrase or merge them into one sentence: each
                                        // is checked against the source on its own.
    {{"quote": string,                  // verbatim from the text above
      "roles": ["locates_score" | "names_benchmark" | "links_abbreviation"]}}
                                        // locates_score      -- the row/cell/sentence carrying
                                        //                       THIS number
                                        // names_benchmark    -- writes the benchmark's name
                                        // links_abbreviation -- ties a short form or macro used
                                        //                       near the number to that name
                                        //                       ("Bamb.", "\\qegca")
  ],
  "metric": string|null,
  "metric_quote": string|null,      // REQUIRED if metric non-null: the exact text naming the metric
  "evaluated_full_set": bool|null,  // full official set/split, or a subset?
  "full_set_quote": string|null,    // REQUIRED if evaluated_full_set non-null: the exact text saying
                                    // how much of the set was used (e.g. "we sample 200 instances")
  "changed_protocol": bool|null,    // Did the paper alter the BENCHMARK'S OWN evaluation
                                    // protocol: a different metric, modified/rewritten inputs,
                                    // a relabelled or filtered split, oracle tools, a different
                                    // judge? Training a model is NOT a protocol change.
  "changed_protocol_quote": string|null,  // REQUIRED if changed_protocol is true: the exact text
                                    // that STATES the change. Not a sentence that merely mentions
                                    // the benchmark -- if no sentence states a change, answer false.
  "trained_on_benchmark": bool|null,  // Was the method fine-tuned / RL-trained on this benchmark's
                                    // data? Reported separately because it changes how a
                                    // comparison reads without making the number incomparable.
  "trained_on_benchmark_quote": string|null,
  "sampling": "single|mean_of_k|best_of_k|not_stated",
                                    // How many times was this measured and how were the runs
                                    // combined? single = one run / greedy / pass@1;
                                    // mean_of_k = averaged over k runs (avg@k, mean of 3 seeds);
                                    // best_of_k = the best of k (best-of-n, pass@k for k>1,
                                    // majority vote / self-consistency over k samples).
                                    // Recorded, never disqualifying: a best-of-5 number is a real
                                    // result and stays on the board, labelled. Answer not_stated
                                    // unless the paper says -- do not infer from the metric name.
  "sampling_quote": string|null,    // the exact sentence stating it; null when not_stated
  "reproducible_harness": "R0|R1|R2",  // R2=public runnable code+detail; R1=partial; R0=claims only
  "repro_evidence": string,
  "evaluated_target": "variant|parent|neither|na",
  "parent_score": string|null,
  "confidence": number}}"""

PAPERCLIP = config.PAPERCLIP      # optional external full-text search command; empty = not installed
PC_PY = sys.executable
_pc_skip_said = [False]
def paperclip_search(query, source="arxiv", limit=4):
    """Escalation step 3: paperclip full-text search. Returns arXiv ids (mechanical)."""
    import subprocess
    if not PAPERCLIP:
        if not _pc_skip_said[0]:
            _pc_skip_said[0] = True
            print("  [paperclip] PAPERCLIP_BIN is not set: the full-text search fallback is skipped", flush=True)
        return []
    try:
        r = subprocess.run([PC_PY, PAPERCLIP, "search", "-s", source, query, "--limit", str(limit)],
                           capture_output=True, text=True, timeout=45)
        return list(dict.fromkeys(re.findall(r'arx_(\d{4}\.\d{4,5})', r.stdout)))
    except Exception:
        return []

TESTABILITY_P = """Benchmark under audit: "{bench}"
Defining paper: {paper}

FULL TEXT (or abstract if full text unavailable):
{body}

We want to know whether an EXTERNAL TEAM can practically RUN this benchmark once. Large token
counts, paid APIs, live web access and GPU compute are ACCEPTABLE (they are just cost).
Only three things make it unrunnable for us:
  - human_judging_at_scale : scoring needs human raters beyond a small spot-check
  - long_horizon_simulation: one rollout spans a very long simulated horizon (e.g. a full
                             simulated year, thousands of sequential tool calls per episode)
  - proprietary_access     : closed-source benchmark, gated/private data, access we cannot get

Extract FACTS from the text (use null when the text does not say; do not guess), and quote the
sentence you relied on.

Return ONLY JSON:
{{"blockers": [string],
  "blocker_evidence": string,
  "n_instances": int|null,
  "steps_per_episode": int|null,
  "est_tokens_per_instance": int|null,
  "needs_simulator": bool, "simulator_is_open_source": bool|null,
  "needs_live_web": bool, "needs_paid_api": bool,
  "needs_human_judge": bool, "human_judge_scale": "none|spot_check|large_scale",
  "access": "open|gated|proprietary",
  "evidence_quote": string, "confidence": number}}"""

VALID_BLOCKERS = {"human_judging_at_scale", "long_horizon_simulation", "proprietary_access"}

def assess_testability(name, dp):
    """LLM extracts facts from the defining paper's FULL TEXT; code derives the verdict."""
    ck = _ck("testability", TESTABILITY_VERSION, MINI, name, dp.get("paperId"))
    o = cache_get(ck)
    if o is None:
        ax = (dp.get("externalIds") or {}).get("ArXiv")
        body = (fulltext(ax) if ax else None) or dp.get("abstract") or "(not available)"
        try:
            o = jparse(llm(MINI, TESTABILITY_P.format(
                # One call per benchmark: the whole paper is sent.
                bench=name, paper=dp.get("title"), body=body[:200000]), 700)) or {}
        except Exception:
            o = {}
        cache_put(ck, o)
    o = dict(o)
    # ---- derived by code, not by the model ----
    blockers = [b for b in (o.get("blockers") or []) if b in VALID_BLOCKERS]
    if o.get("human_judge_scale") == "large_scale" and "human_judging_at_scale" not in blockers:
        blockers.append("human_judging_at_scale")
    if o.get("access") == "proprietary" and "proprietary_access" not in blockers:
        blockers.append("proprietary_access")
    n, st, tp = o.get("n_instances"), o.get("steps_per_episode"), o.get("est_tokens_per_instance")
    est = None
    if isinstance(n, int) and isinstance(tp, int): est = n * tp
    elif isinstance(n, int) and isinstance(st, int): est = n * st * 2000     # rough default/step
    o["blockers"] = blockers
    o["testable"] = (len(blockers) == 0)
    o["est_total_tokens"] = est
    o["full_text_used"] = bool((dp.get("externalIds") or {}).get("ArXiv"))
    return o

def _norm(t):
    """Collapse LaTeX/PDF noise so a quote can be matched against source text."""
    return re.sub(r'[^a-z0-9.]+', ' ', (t or '').lower()).strip()

def _lead_num(s):
    m = re.match(r'\s*([0-9]+\.?[0-9]*)', str(s or ''))
    return m.group(1) if m else None


def quote_in(q, body):
    """Does this quote actually occur in the source? Mechanical, tolerant of LaTeX/PDF spacing."""
    if not q or not body: return False
    nq, nb = _norm(q), _norm(body)
    if len(nq) < 12: return False
    if nq in nb: return True
    # A long quote spanning a line break or a stripped macro may not match end-to-end; require a
    # substantial contiguous run of it instead of falling back to "some words appear somewhere".
    # Every span length is tried in turn, so one stray character (markdown emphasis around a
    # benchmark name, for instance) does not fail a true quote. Every quote gate in the pipeline
    # runs through here.
    w = nq.split()
    for span in (14, 10, 7):
        if len(w) < span:
            continue
        if any(" ".join(w[i:i + span]) in nb for i in range(0, len(w) - span + 1)):
            return True
    return False


# A name found inside a longer name is a different benchmark. `EB-ALFRED` is EmbodiedBench's
# ALFRED subset, and a substring test would put its rows on ALFRED's leaderboard with both identity
# checks passing: the table header really does contain "ALFRED", and the paper really does cite
# ALFRED. Only the boundary distinguishes them.
_TOKEN_CHAR = re.compile(r'[A-Za-z0-9]')


def distinctive(name):
    """The part of a name that identifies it, or None when nothing does.

    `tau-bench` normalises to `bench`, and `bench` is a substring of most benchmark names in
    existence. Every place that matches names on their normalised form uses this one rule.
    """
    n = re.sub(r'[^a-z0-9]', '', (name or "").lower())
    return None if (not n or n in _GENERIC_COINED or len(n) <= 4) else n


def alias_hit(text, alias):
    """Does this alias occur as its own name, not as part of a longer one? Mechanical."""
    if not text or not alias:
        return False
    low, a = text.lower(), alias.lower()
    i = low.find(a)
    while i >= 0:
        before, after = low[i - 1: i], low[i + len(a): i + len(a) + 1]
        pre2 = low[i - 2: i - 1]
        post2 = low[i + len(a) + 1: i + len(a) + 2]
        glued = (bool(_TOKEN_CHAR.match(before or " "))
                 or (before in "-_" and bool(_TOKEN_CHAR.match(pre2 or " ")))
                 or bool(_TOKEN_CHAR.match(after or " "))
                 or (after in "-_" and bool(_TOKEN_CHAR.match(post2 or " "))))
        if not glued:
            return True
        i = low.find(a, i + 1)
    return False


def _has_alias(t, aliases):
    return any(alias_hit(t, a) for a in (aliases or []) if a)


# ---- citation anchor (MECHANICAL) -------------------------------------------------------------
# A paper citing benchmark B is not evidence that it measured on B; and a table row carrying a
# number is not evidence of WHICH benchmark the column belongs to. What can be checked mechanically
# is narrower and still useful: where this paper writes the benchmark's name, which \cite key does
# it attach, and does the bibliography entry for that key name the paper that DEFINES our
# benchmark? A key that resolves to a different paper is decisive negative evidence: two groups
# can publish different benchmarks that happen to share a name.
_CITE_RE = re.compile(r'\\(?:cite|citep|citet|autocite|parencite)\*?(?:\[[^\]]*\])*\{([^}]*)\}')
_STOP = {"the", "a", "an", "of", "for", "and", "on", "in", "to", "with", "via", "using",
         "benchmark", "benchmarks", "evaluating", "evaluation", "towards", "dataset"}


def _title_key(title, n=5):
    """The distinctive words of a title, for matching a bibliography entry."""
    w = [x for x in re.findall(r'[a-z0-9]+', (title or "").lower()) if x not in _STOP and len(x) > 2]
    return w[:n]


def bib_entry(bib, key):
    """The bibliography entry for a \\cite key, from either a .bbl (\\bibitem) or a .bib (@type{)."""
    if not bib or not key: return None
    m = re.search(r'\\bibitem(?:\[[^\]]*\])?\{' + re.escape(key) + r'\}', bib)
    if m:
        nxt = bib.find("\\bibitem", m.end())
        return bib[m.end(): nxt if nxt > 0 else m.end() + 1200][:1200]
    m = re.search(r'@\w+\s*\{\s*' + re.escape(key) + r'\s*,', bib)
    if m:
        nxt = bib.find("\n@", m.end())
        return bib[m.end(): nxt if nxt > 0 else m.end() + 1200][:1200]
    return None


# Words that appear in hundreds of unrelated titles. A key matching only these matches nothing: a
# survey whose key contains "language" is not a citation of a paper titled "... Large Language
# Model". A false anchor is worse than no anchor -- it manufactures confirmation -- so the match
# must rest on a name that is distinctive to this paper.
_GENERIC = {"language", "model", "models", "large", "benchmark", "benchmarks", "evaluation",
            "evaluating", "reasoning", "agent", "agents", "learning", "chemical", "multimodal",
            "understanding", "generation", "survey", "framework", "dataset", "datasets", "task",
            "tasks", "general", "knowledge", "question", "answering", "instruction"}


_GENERIC_COINED = {"bench", "benchmark", "eval", "evalbench", "test", "testbench", "arena",
                   "world", "agent", "agents", "suite", "gym", "task", "tasks", "data",
                   "dataset", "corpus", "llm", "llms", "gpt", "model", "toolbench"}


def coined_name(title):
    """The name a paper gives its own artifact: the short segment before the colon, when there is
    one. "ChemLLM: A Chemical Large Language Model" -> chemllm. A title with no such segment
    ("Measuring and Narrowing the Compositionality Gap...") has no coined name, and returns None
    rather than a guess."""
    head = (title or "").split(":")[0].strip()
    if not head or len(head.split()) > 3:
        return None
    n = re.sub(r'[^a-z0-9]', '', head.lower())
    # A fragment that names a genre rather than an artifact matches everything. "τ-bench" loses its
    # Greek letter to the normaliser and becomes "bench", which is a substring of a large share of
    # all citation keys.
    if n in _GENERIC_COINED or len(n) <= 4:
        return None
    return n


def key_names_defining(key, def_title, def_author, aliases=()):
    r"""Does the \cite key itself name the defining paper? Mechanical, and free.

    Authors write semantic keys (first author, year, artifact name) far more often than opaque
    ones, and such a key identifies the cited work without needing the bibliography, which most
    cached sources do not include. Keys like `ref36` carry no information and correctly return
    False, leaving them to the bib lookup.
    """
    k = re.sub(r'[^a-z0-9]', '', (key or "").lower())
    if not k or re.fullmatch(r'(ref|bib|cite|c)?\d+', k):
        return False                                  # numeric/opaque key: says nothing
    sur = ""
    if def_author:
        parts = re.sub(r'[^a-z ]', '', str(def_author).lower()).split()
        sur = parts[-1] if parts else ""
    # An `authorYEARword` key names its first author. When that author is not ours, the key cites a
    # different paper however familiar the rest of it looks: another group's benchmark can carry
    # the same name.
    m = re.match(r'^([a-z]+)(\d{2,4})', k)
    if m and sur and len(m.group(1)) > 3 and len(sur) > 3:
        pre = m.group(1)
        if not (pre.startswith(sur) or sur.startswith(pre)):
            return False
    coined = coined_name(def_title)
    if coined and coined in k:
        return True                                   # the artifact's own name is in the key
    for a in (re.sub(r'[^a-z0-9]', '', str(x).lower()) for x in (aliases or [])):
        if a in _GENERIC_COINED:
            # An alias that survives normalisation only as a genre word ("τ-bench" becomes
            # "bench") identifies nothing.
            continue
        # Short names are common (BIRD, LVIS, hERG) and are exactly the ones a title-derived rule
        # misses when the title coins nothing before a colon. Four characters are allowed, but only
        # at the end of the key or as the whole key, so a name is not matched inside an unrelated
        # word.
        if len(a) >= 5 and a in k:
            return True
        if len(a) == 4 and (k == a or k.endswith(a)):
            return True
    tw = [w for w in _title_key(def_title, 6) if len(w) > 5 and w not in _GENERIC]
    if sur and len(sur) > 3 and sur in k and any(w in k for w in tw):
        return True                                   # author AND a distinctive title word
    return False


def citation_anchor(body, bib, aliases, def_title, def_arxiv, def_author=None, window=400):
    """Which reference does this paper attach to the benchmark's name, and is it OUR benchmark?

    Returns a record, never a verdict: `matches_defining` is corroborating evidence when true and
    decisive against when every resolved key points elsewhere. `null` simply means the paper cites
    by a scheme we cannot resolve here (numeric-only .bbl, no source), which is not evidence.
    """
    out = {"alias_mentions": 0, "keys": [], "resolved": 0, "matches_defining": None,
           "entry_snippet": None, "matched_key": None}
    if not body or not aliases: return out
    low = body.lower()
    scored, hits = {}, 0
    for a in aliases:
        if not a: continue
        for mm in re.finditer(re.escape(a.lower()), low):
            # Same boundary rule: a mention inside a longer benchmark name is not a mention of
            # this benchmark, and anchoring on the citation next to it attributes another
            # benchmark's results here.
            if not alias_hit(body[max(0, mm.start() - 2): mm.end() + 2], a):
                continue
            hits += 1
            seg_start = max(0, mm.start() - window)
            seg = body[seg_start: mm.end() + window]
            for cm in _CITE_RE.finditer(seg):
                # Distance from the benchmark's name to this citation. A mention often sits near
                # several references, and only the nearest is plausibly the one attached to the
                # name. Treating them as an unordered set would let a single unrelated neighbour,
                # resolved while the real key was not, produce a confident "this cites a different
                # paper".
                d = abs((seg_start + cm.start()) - mm.start())
                for k in (x.strip() for x in cm.group(1).split(",")):
                    if k and d < scored.get(k, 10 ** 9):
                        scored[k] = d
            if hits > 40: break
    out["alias_mentions"] = hits
    out["keys"] = [k for k, _ in sorted(scored.items(), key=lambda kv: kv[1])][:12]

    # The key string itself, before any bibliography lookup.
    kmatch = [k for k in out["keys"] if key_names_defining(k, def_title, def_author, aliases)]
    if kmatch:
        out["matched_key"], out["matches_defining"], out["anchor_via"] = kmatch[0], True, "cite_key"
        return out
    if not out["keys"] or not bib:
        # Keys exist but none names the defining paper and no bibliography is available: unknown,
        # not negative. Saying "does not match" here would turn a missing lookup into a finding.
        out["anchor_via"] = "unresolved"
        return out
    tkey = _title_key(def_title)
    ax = str(def_arxiv or "").strip()
    matched, any_resolved, nearest_other = False, 0, None
    for k in out["keys"]:                        # already ordered nearest-first
        e = bib_entry(bib, k)
        if not e: continue
        any_resolved += 1
        el = e.lower()
        ok = bool(ax and ax in e)
        if not ok and tkey:
            ok = sum(1 for w in tkey if w in el) >= max(2, len(tkey) - 1)
        if ok:
            matched = True
            out["matched_key"], out["entry_snippet"] = k, re.sub(r'\s+', ' ', e)[:300]
            break
        if nearest_other is None:
            nearest_other = (k, re.sub(r'\s+', ' ', e)[:300])
    out["resolved"] = any_resolved
    if matched:
        out["matches_defining"] = True
    elif any_resolved and any_resolved >= max(1, len(out["keys"]) - 1):
        # Negative only when nearly every key in the window was resolved and none is ours. A
        # partial resolution cannot support "it cites something else": the unresolved remainder
        # may hold the real one.
        out["matches_defining"] = False
        out["matched_key"], out["entry_snippet"] = (nearest_other or (None, None))
    else:
        out["matches_defining"] = None
        if nearest_other: out["entry_snippet"] = nearest_other[1]
    out["anchor_via"] = "bib_entry" if any_resolved else "unresolved"
    return out


# ---- evidence gates for the non-score fields (MECHANICAL) -------------------------------------
# `metric`, `evaluated_full_set` and `changed_protocol` decide whether a row is comparable at all.
# Each carries a quote, validated the same way a score's is: the quote must occur in the source.
# A field whose quote does not check out keeps its value but is marked unverified, so excluding
# it stays a reporting decision rather than a silent deletion here.
_EV_FIELDS = (("metric", "metric_quote"),
              ("sampling", "sampling_quote"),
              ("evaluated_full_set", "full_set_quote"),
              ("changed_protocol", "changed_protocol_quote"),
              ("trained_on_benchmark", "trained_on_benchmark_quote"),
              ("backbone", "backbone_quote"))

# A quote gate checks provenance: the text is really in the paper. For a NUMBER that is nearly
# enough, because the number itself must appear in the quote. For a boolean it is not: a real
# sentence that merely mentions the benchmark states no change at all. So a boolean's quote must
# also contain language of the kind the claim is about. Crude, and it only rejects the clearly
# unsupported.
_ENTAILS = {
    "evaluated_full_set": re.compile(
        r'\b(all|full|entire|complete|whole|every|sample[ds]?|subset|randomly|'
        r'we (?:use|select|take|evaluate on)|\d{2,})\b', re.I),
    "changed_protocol": re.compile(
        r'\b(modif|replac|adapt|instead of|rather than|our own|re-?annotat|re-?label|'
        r'filter|exclude|remov|rewrit|refin|oracle|custom|variant|different (?:metric|split|'
        r'protocol|judge)|we (?:change|adjust|redefine))', re.I),
    "trained_on_benchmark": re.compile(
        r'\b(fine-?tun|train|sft|rl(?:hf|vr|oo)?|post-?train|distill|lora|checkpoint)', re.I),
    # A sampling quote has to talk about repetition. "We evaluate on the full test set" is a real
    # sentence that says nothing about how many times anything was run.
    "sampling": re.compile(
        r'\b(pass@\d|pass\^\d|avg@\d|best.of.\d|mean of \d|average[d]? (over|across)|'
        r'\d+\s*(runs?|seeds?|trials?|rollouts?|samples?|attempts?)|self.consisten|'
        r'majority vot|greedy|single run|one run|temperature\s*=?\s*0|k\s*=\s*\d)', re.I),
}


# Metrics are abbreviated in tables and spelled out in prose, so a term-overlap test needs to know
# the pairs. Only unambiguous ones: `sr` for success rate, not `s` for score.
_METRIC_ABBREV = {
    "accuracy": ("acc",), "success": ("sr", "sar"), "exact": ("em",),
    "f1": ("f-1", "f 1"), "precision": ("prec",), "recall": ("rec",),
    "intersection": ("iou",), "mean": ("avg", "average"), "average": ("avg", "mean"),
    "reward": ("rew",), "score": ("scr",), "rate": (),
}
# Words that carry no identifying force on their own -- a quote sharing only these with the claimed
# metric has not named it.
_METRIC_STOP = {"the", "of", "on", "in", "for", "and", "per", "by", "with", "over", "all",
                "total", "overall", "final", "our", "based", "using", "metric", "metrics",
                "value", "values", "result", "results", "performance", "unspecified"}


def _metric_named(metric, quote):
    """Does this quote actually name the metric the row claims? None when either is missing.

    The quote gate proves the sentence is in the paper; it does not prove the sentence names the
    metric ("increasing performance" is a real sentence that names none).

    Deliberately permissive: one shared term is enough, because papers name a metric in many
    shapes ("Acc.", "accuracy", "exact-match accuracy"). It rejects the case that matters, a quote
    with no term in common with the metric at all.
    """
    if not metric or not quote:
        return None
    nq = _norm(str(quote)).lower()
    toks = [t for t in re.split(r'[^a-z0-9@.]+', str(metric).lower())
            if len(t) >= 2 and t not in _METRIC_STOP]
    if not toks:
        return None                       # nothing identifying to look for; not a failure
    for t in toks:
        if t in nq:
            return True
        for ab in _METRIC_ABBREV.get(t, ()):
            if re.search(r'\b' + re.escape(ab) + r'\b', nq):
                return True
        # Prose spells out what a table abbreviates: "acc" should match "accuracy".
        if len(t) >= 5 and t[:4] in nq:
            return True
    return False


_TAB_ENV = re.compile(r'\\begin\{(table\*?|tabularx|longtable|tabular)\}')


def _score_table_caption(sq, body):
    r"""The caption of the table the SCORE was read out of, or None.

    `_colocated` asks whether a prose sentence sits near the number, which is a proxy for "does
    this sentence describe this number". A results table carries the real answer in its own
    caption, and the proxy fails on any paper whose layout separates the two: a binding sentence
    in Experimental Setup and a results table thousands of characters later, or a table defined
    as a macro body and invoked elsewhere, so nothing near the number in SOURCE order belongs to
    it.

    Reading the caption of the enclosing environment is strictly stronger evidence than proximity:
    "Retrieval performance on STaRK synthetic test sets" names the benchmark FOR this table. It
    also refuses the case proximity exists for: a number that came out of a different table has
    a different caption.
    """
    if not sq or not body:
        return None
    i = body.find(sq[:80].strip()) if len(sq.strip()) >= 12 else -1
    if i < 0:
        n = _norm(sq)[:60]
        if len(n) < 12:
            return None
        j = _norm(body).find(n)
        if j < 0:
            return None
        i = j                                  # normalised offsets drift; close enough to locate
    starts = [m.start() for m in _TAB_ENV.finditer(body, max(0, i - 40000), i + 1)]
    if not starts:
        return None
    blk = body[starts[0]: i + 20000]
    m = re.search(r'\\caption\*?\{(.{0,400})', blk, re.S)
    return m.group(1) if m else None


def _colocated(q1, q2, body, window=4000):
    """Do these two quotes come from the same region of the paper? None when either is missing."""
    if not q1 or not q2 or not body:
        return None
    nb = _norm(body)
    n1, n2 = _norm(q1)[:60], _norm(q2)[:60]
    if len(n1) < 12 or len(n2) < 12:
        return None
    i, j = nb.find(n1), nb.find(n2)
    if i < 0 or j < 0:
        return None
    return abs(i - j) <= window


def _validate_evidence(row, body, aliases, excluded=(), subsets=()):
    """Check the binding quote and the per-field quotes against the source. Mechanical."""
    src = body or ""
    bq = row.get("benchmark_binding_quote")
    row["binding_quote_in_source"] = quote_in(bq, src)
    row["binding_quote_names_benchmark"] = _has_alias(bq, aliases)

    # The SCORE quote gets the same check. `_validate_score` checks that the quote contains the
    # number and that the number occurs in the paper, not that the quote itself does.
    #
    # Recorded because the provenance of a quote carrying a number is worth establishing on its own
    # terms. NOT used to bind: a score quote often names several benchmarks ("... scores of 75.4
    # and 57.6 on Spider and BIRD") without saying which of them the recorded number belongs to,
    # and filtering such sentences out would need a list of every benchmark name in existence.
    sq = row.get("score_evidence_quote")
    row["score_quote_in_source"] = quote_in(sq, src)
    row["score_quote_names_benchmark"] = _has_alias(sq, aliases)
    # A binding is often not one sentence. In a comparison table the caption says "four multi-hop
    # QA datasets", the column header says "Bamb.", and the setup section says what "Bamb." means:
    # three spans, none of which satisfies the single-quote rule, which together settle it.
    #
    # Each span is checked on its own, verbatim, by the same gate a single quote gets. What is
    # mechanical here is only the checking: deciding WHICH spans bind a number to a benchmark is
    # reading a table's structure, and that stays with the model. Proximity cannot stand in for it,
    # because in a comparison table several benchmarks' names sit close to the number.
    ev = [e for e in (row.get("benchmark_binding_evidence") or []) if isinstance(e, dict)]
    for e in ev:
        e["in_source"] = quote_in(e.get("quote"), src)
        e["names_benchmark"] = _has_alias(e.get("quote"), aliases)
    row["benchmark_binding_evidence"] = ev
    good = [e for e in ev if e.get("in_source")]
    roles = set()
    for e in good:
        rs = e.get("roles") or []
        roles |= set(rs if isinstance(rs, list) else [rs])
        if e.get("names_benchmark"):
            roles.add("names_benchmark")
    row["binding_roles_covered"] = sorted(roles)
    row["n_binding_evidence"] = len(ev)
    row["n_binding_evidence_verified"] = len(good)
    # The chain binds when something locates this number and something names the benchmark, each
    # verbatim in the source. `links_abbreviation` is what usually joins them, but a chain that
    # covers the two ends without it is still a chain.
    row["binding_chain_verified"] = bool(
        {"locates_score", "names_benchmark"} <= roles)
    # The binding has to bind THIS number. "We conduct online agentic evaluation using OSWorld" can
    # be a true sentence from one place in a paper while the score came from a different table. A
    # quote that is merely somewhere in the same paper proves the paper used the benchmark, not
    # that this cell belongs to it, so the two must be near each other in the source.
    sq = row.get("score_evidence_quote")
    row["binding_colocated"] = _colocated(bq, sq, src)
    # Each reported setting is checked the same way a headline score is: its quote must be in the
    # source and must contain its number. A settings list is data, not decoration.
    st = [x for x in (row.get("score_settings") or []) if isinstance(x, dict) and x.get("score")]
    for x in st:
        nq = _lead_num(x.get("score"))
        x["verified"] = bool(quote_in(x.get("quote"), src)
                             and nq and nq in _norm(x.get("quote") or "").replace(" ", ""))
    row["score_settings"] = st
    row["n_settings"] = len(st)
    row["n_settings_verified"] = sum(1 for x in st if x.get("verified"))
    # The binding is what answers "which benchmark is this number FOR". A bare table row cannot
    # answer it; the caption or column header can, which is why the quote must both occur in the
    # source and contain the benchmark's name.
    # A binding that names an excluded sibling is evidence AGAINST this row, not for it.
    hit_excluded = next((a for a in excluded if alias_hit(bq, a)), None)
    hit_subset = next((a for a in subsets if alias_hit(bq, a)), None)
    row["binding_names_excluded_sibling"] = hit_excluded
    row["binding_names_subset"] = hit_subset
    # Proximity is a proxy for "this sentence is about this number", and the caption of the table
    # the number came out of is the thing itself. It stands in for proximity, and only for
    # proximity: the binding quote must still be in the source and still name the benchmark, so
    # this widens nothing about what counts as a binding, it only stops the layout of a paper
    # deciding the verdict.
    _cap = _score_table_caption(row.get("score_evidence_quote"), src)
    row["binding_table_caption_names_benchmark"] = _has_alias(_cap, aliases) if _cap else None
    _near = (row["binding_colocated"] is not False
             or row["binding_table_caption_names_benchmark"] is True)
    single_ok = (row["binding_quote_in_source"] and row["binding_quote_names_benchmark"] and _near)
    row["binding_established_by"] = (
        ("single_quote" if row["binding_colocated"] is not False else "score_table_caption")
        if single_ok else ("evidence_chain" if row["binding_chain_verified"] else None))
    row["benchmark_binding_verified"] = bool((single_ok or row["binding_chain_verified"])
                                             and not hit_excluded)
    for fld, qf in _EV_FIELDS:
        if row.get(fld) is None:
            row[f"{fld}_verified"] = None
            continue
        # Clear last pass's verdict first. `_validate_evidence` runs again after the strong
        # escalation, and a flag that is only ever set would keep a rejection that a later, cleaner
        # answer already superseded.
        row.pop(f"{fld}_quote_unsupportive", None)
        q = row.get(qf)
        ok = quote_in(q, src)
        pat = _ENTAILS.get(fld)
        # `sampling` is a string, and `not_stated` carries no quote by design, so the entailment
        # applies to a stated regime rather than to a boolean True.
        _claims = (row.get(fld) is True
                   or (fld == "sampling" and row.get(fld) not in (None, "not_stated")))
        if ok and pat and _claims and not pat.search(str(q or "")):
            ok = False
            row[f"{fld}_quote_unsupportive"] = True
        # `metric` is a string, so the boolean entailment above never applied to it. Its quote has
        # to name the metric, or it is evidence of nothing.
        if ok and fld == "metric" and _metric_named(row.get(fld), q) is False:
            ok = False
            row["metric_quote_unsupportive"] = True
        row[f"{fld}_verified"] = ok
    return row

HEADLINE_VERSION = "hl2"
HEADLINE_P = """Benchmark under audit: "{bench}" (also written: {aliases}).
A paper reports these results for the system "{method}" on this benchmark. Each line gives the
setting, the score, and the exact text the score was read from.

{settings}

Is one of these the system's overall result on the benchmark's standard evaluation split?
- Settings that differ only by split (for example dev and test): choose the test split's overall
  figure; if no test figure is given, choose the overall figure on the split the paper evaluates.
- Settings that are parts of one split with a total (for example in-table, in-passage and total, or
  per-domain columns and their average): choose the total.
- Settings that are different configurations of the system (backbones, model sizes, prompting or
  training variants, input formats): choose one only if the text above marks it as the paper's main
  or reported result; otherwise answer null.
- Never choose a number for another dataset, a measure that is not a score on the benchmark (for
  example the recall of a retrieval step), or a sample of the benchmark when a full-split figure is
  listed.

When the overall result is given as several metrics of the same split (for example EM and F1), take all of
them, in the order the paper gives them.

Reply with JSON only:
{{"indices": [<the line numbers that make up the overall result; empty if none>],
  "headline": "<those scores as one string with their metric names, e.g. 59.0 EM / 68.4 F1; null if none>",
  "why": "<one sentence>"}}"""


def _headline_from_settings(o, bench, aliases, settings, src):
    """A row whose extraction lists verified per-setting numbers and names no overall figure has no
    headline number. Which setting, if any, is the overall result is a judgment, so the strong model
    makes it over the settings and their quotes, and the chosen number then passes the same mechanical
    gate as every score. Alternatives of the method stay without a headline unless the paper marks
    one: the rule against promoting a setting still holds there."""
    lines = "\n".join(f"[{i}] {x.get('setting')} | {x.get('score')} | {str(x.get('quote'))[:400]}"
                      for i, x in enumerate(settings))
    k = _ck("headline", HEADLINE_VERSION, STRONG, bench, o.get("method_name"),
            hashlib.sha1(lines.encode()).hexdigest()[:12])
    got = cache_get(k)
    if got is None:
        got = jparse(llm(STRONG, HEADLINE_P.format(bench=bench, aliases=", ".join(aliases[:6]),
                                                   method=o.get("method_name"), settings=lines),
                         600)) or {}
        if got:
            cache_put(k, got)
    idx = [i for i in (got.get("indices") or []) if isinstance(i, int) and 0 <= i < len(settings)]
    head = got.get("headline")
    if not idx or not head:
        o["headline_from_settings"] = {"index": None, "why": got.get("why"), "version": HEADLINE_VERSION}
        return o
    chosen = [settings[i] for i in idx]
    # Every number in the composed headline must be one of the chosen settings' scores: the model
    # writes the string, so it is checked number by number before the gate reads its first one.
    # A digit inside a metric's name (F1, Hits@1) is not a number.
    _nums = lambda s: set(re.findall(r'(?<![A-Za-z@])\d+(?:\.\d+)?(?![A-Za-z])', str(s)))
    have = {n for x in chosen for n in _nums(x.get("score"))}
    if not _nums(head) <= have:
        o["headline_from_settings"] = {"index": idx, "headline": head, "rejected": "headline_not_in_settings",
                                       "why": got.get("why"), "version": HEADLINE_VERSION}
        return o
    quote = " … ".join(dict.fromkeys(str(x.get("quote")) for x in chosen))
    cand = {**o, "absolute_score": head, "score_evidence_quote": quote}
    cand.pop("score_rejected", None); cand.pop("score_claimed_but_unverified", None)
    cand = _validate_score(cand, src)
    info = {"index": idx, "setting": "; ".join(str(x.get("setting")) for x in chosen), "why": got.get("why"),
            "model": STRONG, "version": HEADLINE_VERSION}
    if cand.get("score_verified"):
        cand["headline_from_settings"] = info
        return cand
    o["headline_from_settings"] = {**info, "rejected_by_gate": cand.get("score_rejected")}
    return o


def _validate_score(row, body):
    """MECHANICAL anti-fabrication gate. A score survives only if:
       1. the model supplied an evidence quote, AND
       2. that quote actually contains the score number, AND
       3. the score number actually occurs in the source text.
    Otherwise the score is dropped (row kept, flagged) - the model may not invent numbers."""
    score = row.get("absolute_score")
    # `\%` is LaTeX's escape for a literal percent sign, and the extractor reads LaTeX source, so
    # it arrives in the field as two characters. Undoing a source encoding is not a judgment about
    # the number, so it happens here rather than being carried and displayed.
    if isinstance(score, str) and "\\%" in score:
        score = score.replace("\\%", "%")
        row["absolute_score"] = score
        row["score_delatexed"] = True
    if not score: return row
    if not re.search(r'\d', str(score)):
        # A score with no digit in it is a sentence, not a measurement -- "not reported", "N/A",
        # "ranked second in the overall competition". Every check below is conditioned on having
        # parsed a number out of the string, so without this test a string with no number would
        # be vacuously valid.
        row["absolute_score"] = None
        row["score_rejected"] = ["not_a_number"]
        row["score_claimed_but_unverified"] = score
        return row
    # A score string holding several numbers is several results, and taking the first silently
    # picks one: for a benchmark reported per domain and per interaction mode, the first of four
    # settings. The row is kept and flagged; which of the numbers is comparable is not something
    # this gate can decide.
    if len(set(re.findall(r'\d+\.\d+', str(score)))) > 1:
        row["score_multivalued"] = True
    n = _lead_num(score)
    q = row.get("score_evidence_quote") or ""
    nb, nq = _norm(body), _norm(q)
    reasons = []
    if not q.strip(): reasons.append("no_quote")
    elif n and n not in nq.replace(' ', '') and n not in nq: reasons.append("quote_lacks_number")
    if n:
        flat = nb.replace(' ', '')
        if n not in nb and n not in flat: reasons.append("number_absent_from_source")
    if reasons:
        row["absolute_score"] = None
        row["score_rejected"] = reasons
        row["score_claimed_but_unverified"] = score
    else:
        row["score_verified"] = True
    return row

def _expand_macros(body):
    r"""Delegates to `fulltext_lib.expand_macros`, which every stage reads through.

    One shared implementation gives one answer per paper: extraction and the later checks see the
    same expanded names, so a macro such as `\tool` and the method name it stands for are never
    judged as two things. Kept as a name because callers below use it on text they already hold.
    """
    from fulltext_lib import expand_macros
    return expand_macros(body)


def extract_evidence(body, aliases, method=None, cap=28000):
    """MECHANICAL evidence harvest - scores are not only in tables. Collects, in priority order:
       1. LaTeX tabular/table blocks (method<->number association preserved)
       2. the abstract (headline numbers often live only there)
       3. any sentence containing a NUMBER and (a benchmark alias OR the method name)
          -> catches results stated in running prose and in the appendix
    Purely string slicing; the judgment stays with the model."""
    if not body: return ""
    # Commented-out lines are not the paper: without this the table retry would read tables the
    # authors commented out.
    body = strip_latex_comments(_expand_macros(body))
    parts, seen = [], set()
    def add(x):
        x = x.strip()
        if x and x[:120] not in seen:
            seen.add(x[:120]); parts.append(x)
    # 1. tables, RESULTS-FIRST rather than in document order.
    #    The cap is a budget, and document order spends it on whatever appears earliest: a paper
    #    with dozens of tables may open with the LaTeX template's example tables, and the results
    #    tables would never reach the judge.
    #    Ranking is mechanical (caption wording, numeric density, does the benchmark appear);
    #    which number is the score remains the judge's call.
    _al = [a for a in (aliases or []) if a]
    _keys = [a.lower() for a in _al] + ([method.lower()] if method else [])
    def _tscore(b):
        low = b.lower()
        cap_m = re.search(r'\\caption\{(.{0,400})', b, re.S)
        capt = (cap_m.group(1) if cap_m else "").lower()
        s = 0.0
        if re.search(r'result|performance|comparison|main|accuracy|score|evaluation|'
                     r'ablation|sota|state-of-the-art|f1|precision|recall|success', capt): s += 6
        # Boundary-aware, because a substring match ranks another benchmark's tables as this one's:
        # in a paper with five OSWorld-G tables and one OSWorld table, the five would crowd the real
        # one out of the budget.
        if any(alias_hit(b, a) for a in _al) or (method and method.lower() in low): s += 4
        if any(alias_hit(capt, a) for a in _al): s += 8      # named in the caption: this is it
        if _al and not any(alias_hit(b, a) for a in _al) and any(a.lower() in low for a in _al):
            s -= 6                                            # only a longer name matched
        s += min(len(re.findall(r'\d+\.\d+|\d+\s*\\?%', b)), 25) * 0.3
        # template/style-guide artefacts: symbol tables, notation keys, hyperparameter dumps
        if re.search(r'\\verb\||\\textbackslash|accent|diacritic|symbol|notation', low): s -= 12
        return -s                                   # sort ascending -> best first
    # Match an environment to its OWN end, via a backreference. A pattern that accepts any closing
    # tag stops `\begin{table}` at the inner `\end{tabular}`, and in LaTeX the caption is
    # conventionally written AFTER the tabular, so the captured block would exclude the caption.
    tabs = [m.group(0) for m in
            re.finditer(r'\\begin\{(table\*?|tabularx|longtable|tabular)\}.{0,8000}?\\end\{\1\}',
                        body, re.S)]
    # A `table` environment already contains its `tabular`; keep the outer one and drop the duplicate inner
    # match so the budget is not spent twice on the same numbers.
    tabs = [t for t in tabs if not any(t != u and t in u for u in tabs)]
    for b in sorted(tabs, key=_tscore):
        add(b)
    # 2. abstract
    m = re.search(r'\\begin\{abstract\}(.{0,3000}?)\\end\{abstract\}', body, re.S)
    if m: add("ABSTRACT: " + m.group(1))
    elif body[:2500]: add("HEAD: " + body[:2500])
    # 3. number-bearing sentences that mention the benchmark or the method
    keys = [a.lower() for a in (aliases or []) if a] + ([method.lower()] if method else [])
    for sent in re.split(r'(?<=[.;])\s+', body):
        if len(sent) > 700 or not re.search(r'\d', sent): continue
        low = sent.lower()
        if any(k in low for k in keys) and re.search(r'\d+\.?\d*\s*%|\d+\.\d', sent):
            add(sent)
        if len(" ".join(parts)) > cap: break
    return (" \n---\n ".join(parts))[:cap]

SELF_TABLE_P = """This is the paper that INTRODUCES the benchmark "{bench}".
A paper describing its OWN system separates prose from numbers - the narrative says
"our system outperforms all baselines" while the actual figure sits in a results table.
So read the TABLES, not the prose.

EVIDENCE from the paper's LaTeX source (result tables keep their "&" separators, plus the
abstract and any sentence carrying a number):

{tables}

Report EVERY system this paper scores on THIS benchmark, not only its own.

A benchmark's defining paper publishes the reference frame everyone else is later measured
against: the baselines it ran, the models it prompted, and -- when it has one -- human
performance. Those rows are the most authoritative numbers this benchmark has, because they were
produced by the people who built the evaluation. Asking only for "the score this paper's own
system achieves" collected one row per paper and left the rest of the table on the floor; BIRD's
"Human Performance 92.96" is in its defining paper and was nowhere in our record.

Use the paper's headline/primary metric on the full set. If several backbones or settings are
shown, take the paper's own best/headline configuration per system and say which one.

Return ONLY JSON:
{{"method_name": string|null,        // the system this paper proposes, if it proposes one
  "baselines": [                     // every OTHER system scored in the paper's own tables:
                                     // baselines it ran, models it prompted, human performance.
                                     // Leave empty only if the paper reports no other number.
    {{"method": string,              // as the table names it ("GPT-4", "Human Performance")
      "score": string,
      "metric": string|null,
      "is_human": bool,              // a human-performance row is a ceiling, not a competitor
      "quote": string}}              // the exact table line this number came from
  ],
  "absolute_score": string|null,      // the OVERALL figure; null when only per-setting numbers exist
  "score_settings": [                 // EVERY setting this paper reports for this method on this
                                      // benchmark, when it reports more than one. A benchmark is
                                      // often split by domain, split, or interaction mode, and a
                                      // paper reports a number for each: tau-bench is Retail and
                                      // Airline, each non-interactive and interactive, four numbers
                                      // on one line. Listing only the first silently reports the
                                      // easiest of them. Leave empty when a single number is given.
    {{"setting": string,              // e.g. "Retail, non-interactive", "test split", "hard subset"
      "score": string,
      "quote": string}}               // the exact text this number came from
  ],
  "score_evidence_quote": string|null,  // REQUIRED: the exact table line containing the number
  "benchmark_binding_quote": string|null,  // REQUIRED whenever tests_on_benchmark is true: the
                                        // exact text that ties this measurement to THIS benchmark
                                        // and NAMES it. Copy it verbatim. When one sentence does
                                        // all of it, this is enough and you may leave the list
                                        // below empty.
  "benchmark_binding_evidence": [       // Use this when NO single sentence carries the binding --
                                        // which is the common case in a comparison table. The
                                        // caption says "four multi-hop QA datasets", the column
                                        // header says "Bamb.", and the setup section says what
                                        // "Bamb." stands for: three separate spans, each verbatim
                                        // in the paper, which together establish that this number
                                        // is this benchmark's. Give each span and what it does.
                                        // Do NOT paraphrase or merge them into one sentence: each
                                        // is checked against the source on its own.
    {{"quote": string,                  // verbatim from the text above
      "roles": ["locates_score" | "names_benchmark" | "links_abbreviation"]}}
                                        // locates_score      -- the row/cell/sentence carrying
                                        //                       THIS number
                                        // names_benchmark    -- writes the benchmark's name
                                        // links_abbreviation -- ties a short form or macro used
                                        //                       near the number to that name
                                        //                       ("Bamb.", "\\qegca")
  ],
  "metric": string|null,
  "metric_quote": string|null,        // the exact text naming the metric
  "backbone": string|null,
  "method_type": "model|single_agent|multi_agent",
  "reproducible_harness": "R0|R1|R2",
  "not_reported": bool,
  "confidence": number}}"""

RETRY_TABLE_P = """Benchmark: "{bench}" (aliases: {aliases})
Method we are looking for: "{method}" (backbone: {backbone})

Below is EVIDENCE harvested from the paper's LaTeX source: result tables (rows keep their
original "&" separators), the abstract, and any sentence that mentions this benchmark or
method together with a number. The score may be in a table OR stated in running text.

{tables}

Find the score this paper reports for THAT method on THAT benchmark.

If this evidence genuinely does not report a score for this method on this benchmark, say so -
returning null is the CORRECT answer in that case. Never invent a plausible number.
Note: some papers report a number only inside a FIGURE image; that text is not extractable,
so set not_reported=false and score=null with note "figure_only" if you can tell that is the case.

A table ROW shows a number; it does not show which benchmark the column belongs to. So also copy
the CAPTION or the COLUMN HEADER that names the benchmark - without it the row could belong to any
of the benchmarks in the table. If no caption or header in this evidence names the benchmark, say
so with a null binding rather than supplying the row twice.

Return ONLY JSON:
{{"absolute_score": string|null,       // the OVERALL figure; null when the paper gives only
                                       // per-setting numbers -- put those in score_settings
  "score_settings": [                 // EVERY setting this paper reports for this method on this
                                      // benchmark, when it reports more than one. A benchmark is
                                      // often split by domain, split, or interaction mode, and a
                                      // paper reports a number for each: tau-bench is Retail and
                                      // Airline, each non-interactive and interactive, four numbers
                                      // on one line. Listing only the first silently reports the
                                      // easiest of them. Leave empty when a single number is given.
    {{"setting": string,              // e.g. "Retail, non-interactive", "test split", "hard subset"
      "score": string,
      "quote": string}}               // the exact text this number came from
  ],
  "score_evidence_quote": string|null,   // REQUIRED if score non-null: the exact table line
  "benchmark_binding_quote": string|null,  // REQUIRED whenever tests_on_benchmark is true: the
                                        // exact text that ties this measurement to THIS benchmark
                                        // and NAMES it. Copy it verbatim. When one sentence does
                                        // all of it, this is enough and you may leave the list
                                        // below empty.
  "benchmark_binding_evidence": [       // Use this when NO single sentence carries the binding --
                                        // which is the common case in a comparison table. The
                                        // caption says "four multi-hop QA datasets", the column
                                        // header says "Bamb.", and the setup section says what
                                        // "Bamb." stands for: three separate spans, each verbatim
                                        // in the paper, which together establish that this number
                                        // is this benchmark's. Give each span and what it does.
                                        // Do NOT paraphrase or merge them into one sentence: each
                                        // is checked against the source on its own.
    {{"quote": string,                  // verbatim from the text above
      "roles": ["locates_score" | "names_benchmark" | "links_abbreviation"]}}
                                        // locates_score      -- the row/cell/sentence carrying
                                        //                       THIS number
                                        // names_benchmark    -- writes the benchmark's name
                                        // links_abbreviation -- ties a short form or macro used
                                        //                       near the number to that name
                                        //                       ("Bamb.", "\\qegca")
  ],
  "metric": string|null,
  "metric_quote": string|null,           // the exact text naming the metric, if present
  "not_reported": bool,                  // true = the paper really does not report it
  "note": string|null,                   // e.g. "figure_only"
  "confidence": number}}"""

def build_cands(name, wd_rec):
    """Mechanical: gather candidate papers. Judgment about them happens in the LLM call."""
    cands = []; seen = set()
    def add(p):
        if p and p.get("paperId") and p["paperId"] not in seen:
            seen.add(p["paperId"]); cands.append(p)
    F = "paperId,externalIds,title,abstract,authors,citationCount,year"
    blob = f"{wd_rec.get('paper','')} {wd_rec.get('sota_url','')} {wd_rec.get('sources','')}"
    for ax in dict.fromkeys(re.findall(r'arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})', blob)):
        try: add(s2_get(f"https://api.semanticscholar.org/graph/v1/paper/ARXIV:{ax}?fields={F}"))
        except Exception: pass
    if wd_rec.get('arxiv_id'):
        try: add(s2_get(f"https://api.semanticscholar.org/graph/v1/paper/ARXIV:{wd_rec['arxiv_id']}?fields={F}"))
        except Exception: pass
    short = re.split(r'[(:,—]', name)[0].strip()
    q = urllib.parse.quote(short[:120])
    try:
        for p in (s2_get(f"https://api.semanticscholar.org/graph/v1/paper/search?query={q}&fields={F}&limit=8").get("data") or []):
            add(p)
    except Exception: pass
    if len(cands) < 3:                      # escalation step 3: paperclip full-text search
        for src in ("arxiv", "abstracts"):
            for ax in paperclip_search(f"{short} benchmark", src):
                try: add(s2_get(f"https://api.semanticscholar.org/graph/v1/paper/ARXIV:{ax}?fields={F}"))
                except Exception: pass
            if len(cands) >= 3: break
    return cands


# ---- carrying later stages' annotations across a re-extraction ---------------------------------
# Extraction rebuilds `leaderboard` from scratch. The record-level fields already carry
# `duplicate_of` and `identity_provenance` forward; the rows need the same, or every judgment a
# later stage attached to a row (attribution, method type and reproducibility, repository
# verification, macro expansion) is lost on each rebuild.
#
# The two groups are carried on different conditions, because they are about different things.
_CARRY_METHOD = (          # about the METHOD -- unchanged by re-reading the paper
    "repro_repo_verdict", "repro_repo_why", "repro_repo_url",
    "repro_repo_coverage", "repro_repo_evidence",
    "method_type_verified", "method_type_evidence", "method_type_rejected",
    "method_name_is_real_system", "n_agents",
    "repro_verified", "repro_evidence", "repro_rejected", "code_url",
    "method_raw", "method_name_macro_expanded", "method_name_unresolved_macro",
    # What the paper says it wins at. About the method and the paper, not about the number, so it
    # survives a score changing -- and it must survive at all, because a re-extraction that drops
    # it looks exactly like a paper that made no claim.
    "paper_claim",
)
_CARRY_SCORE = (           # about THIS NUMBER -- only valid while the number is the same
    "attribution_verdict", "attribution_ok", "attribution_belongs_to",
    "attribution_corrected_score", "attribution_note",
    # Where this method sits on the benchmark's official board, and whether the two numbers
    # agree. Tied to the number: a re-extraction that changes the score invalidates the
    # comparison, which is exactly what _CARRY_SCORE means.
    "on_official_board",
    # The number's coordinates in its table, and everything derived from them. All tied to the
    # number: if a re-extraction produces a different score, the cell it came from is a different
    # cell and none of this describes it. Carrying them keeps a re-run from destroying the column
    # work.
    "score_cell", "score_column", "score_column_direction", "row_group", "row_group_mismatch",
    "on_benchmark_axis", "other_metrics", "paper_defined_metrics", "metric_alignment_why",
    "column_disagreement", "score_before_column_fix", "score_column_corrected",
    "score_from_column", "wrong_column_suspected", "alignment_reverted",
)
# Deliberately absent: `changed_setting`. It was split into `changed_protocol` +
# `trained_on_benchmark`, so carrying it would resurrect a retired field.


def _row_key(r, name=None):
    """Identify a row across a rebuild: which paper, which method."""
    n = name if name is not None else (r.get("method") or r.get("method_name") or "")
    return (str(r.get("paperId") or r.get("_paperId") or ""),
            re.sub(r'[^a-z0-9]', '', str(n).lower()))


def carry_annotations(new_rows, old_rows):
    """Copy earlier stages' row annotations onto the rebuilt rows. Mechanical.

    Method-level annotations are copied whenever the (paper, method) pair reappears.
    Score-level ones are copied only if the score string is identical as well: an attribution
    correction is a statement about one number, and re-extraction can legitimately produce a
    different number for the same method -- carrying the old correction onto it would attach a
    verdict to a value it was never computed against.
    """
    if not old_rows:
        return 0, 0
    # Indexed under BOTH names, because one of the enrichment stages rewrites the very field the
    # key is built from: macro expansion turns `\name` into the method's real name and files the
    # original under `method_raw`; re-extraction produces `\name` again, so a key built only from
    # `method` would miss, and the row would lose its restored name and every annotation it had.
    old = {}
    for r in old_rows:
        old.setdefault(_row_key(r), r)
        if r.get("method_raw"):
            old.setdefault(_row_key(r, r["method_raw"]), r)
    nm = ns = 0
    for r in new_rows:
        o = old.get(_row_key(r))
        if not o:
            continue
        # The expansion is mechanical and was derived from this paper's own source, so restoring it
        # is restoring a fact, not overriding the extractor: the extractor emitted the macro
        # precisely because it could not resolve it.
        if o.get("method_name_macro_expanded") and str(r.get("method")) == str(o.get("method_raw")):
            r["method"] = o["method"]
        got = False
        # The test is whether the new row HAS a value, not whether it has the key. The output
        # allowlist writes every one of its keys unconditionally, `None` included, so a test on
        # key presence would never fire for a field the allowlist emits.
        for f in _CARRY_METHOD:
            if f in o and o[f] is not None and r.get(f) is None:
                r[f] = o[f]; got = True
        if got:
            nm += 1
            r["annotations_carried"] = True
        if str(o.get("score")) == str(r.get("score")):
            for f in _CARRY_SCORE:
                if f in o and o[f] is not None and r.get(f) is None:
                    r[f] = o[f]; ns += 1
        elif any(f in o for f in _CARRY_SCORE):
            # Visible, not silent: this row lost its attribution verdict because its number moved.
            r["attribution_stale_score_changed"] = {"was": o.get("score"), "now": r.get("score")}
    return nm, ns



def rerun_decision(existing, stage_mode, force, current_version):
    """Should this existing record be rebuilt? Returns (rerun, note_for_the_skip_line).

    A separate function so that the decision can be tested.

    --force is an explicit instruction and holds in EVERY stage mode. Version staleness
    deliberately does NOT auto-trigger -- recomputing every record whose extractor moved on would
    turn a default run into a full-corpus re-extraction nobody asked for -- but the skip says so,
    because a skip that cannot be seen is the same defect as a fix that does not fire.
    """
    rec_ver = (existing.get("provenance") or {}).get("extract_version")
    stale = rec_ver != current_version
    # in extract mode a `resolved_only` record is INPUT, not a finished result
    input_only = stage_mode == "extract" and existing.get("stage") == "resolved_only"
    # Staleness alone does not rebuild in any stage mode. The driver's own `extract` stage runs in
    # extract mode, so rebuilding on staleness there would re-extract every stale record of the
    # corpus on a default run. Staleness is REPORTED; rebuilding it takes --force.
    if force or input_only:
        return True, ""
    return False, (f" (stale {rec_ver}, current {current_version}; "
                   f"--force or --stage extract to rebuild)" if stale else "")


def process(rec, wd):
    name = rec['benchmark']; safe = re.sub(r'[^A-Za-z0-9]+', '_', name)[:60]
    inf = f"{OUT}/{safe}.json"
    # Read the live record, write wherever this mode writes. In recovery mode those differ, which
    # is the whole guarantee: the pass cannot overwrite what it is reading.
    outf = f"{REC_OUT}/{safe}.json" if ONLY_DROPPED else inf
    _ex = {}
    if os.path.exists(inf):
        try: _ex = json.load(open(inf))
        except Exception: _ex = {}
        if not ONLY_DROPPED:
            _rerun, _skip_note = rerun_decision(_ex, STAGE_MODE, FORCE, EXTRACT_VERSION)
            if not _rerun:
                return ("skip" + _skip_note, name)
    elif ONLY_DROPPED:
        return ("no_record", name[:40])
    # Asked BEFORE resolution and before the citer list is fetched: for a record that has nothing
    # to recover, those Semantic Scholar round-trips would be the whole cost.
    if ONLY_DROPPED and not any(r.get("arxiv") for r in (_ex.get("dropped_rows") or [])):
        return ("no_dropped_rows", name[:40])
    w = wd.get(name, {})
    # Honour curated flags from prior review. Aggregators collect OTHER benchmarks, so sweeping
    # them double-counts constituents. Flag + deprioritise, do not sweep.
    if w.get('benchmark_type') == 'aggregator':
        json.dump({"benchmark": name, "flag": "aggregator", "benchmark_type": "aggregator",
                   "off_thesis": bool(w.get('off_thesis')), "priority": "deprioritized",
                   "aggregator_note": w.get('aggregator_note'),
                   "reason": ("Aggregator of other benchmarks (curated flag). Not resolved or swept: "
                              "its instances are drawn from other benchmarks, so auditing it would "
                              "double-count constituent benchmarks. See AUDIT_PRINCIPLES D(b2)."),
                   "leaderboard": []}, open(outf, 'w'), ensure_ascii=False, indent=1)
        return ("aggregator_skipped", f"{name[:38]} off_thesis={bool(w.get('off_thesis'))}")
    dp = rv = None
    # Consume the frozen identity registry; do NOT re-derive identity if already verified.
    _rf = f"{D}/_benchmark_identity.json"
    if os.path.exists(_rf):
        try: _reg = json.load(open(_rf)).get(name) or {}
        except Exception: _reg = {}
        if _reg.get("status") == "resolved" and _reg.get("paperId"):
            dp = {"paperId": _reg["paperId"], "title": _reg.get("defining_paper_title"),
                  "citationCount": _reg.get("defining_paper_citations"),
                  "externalIds": {"ArXiv": _reg.get("arxiv")}, "authors": []}
            # The registry stores no author list, and the citation anchor needs the first author's
            # surname to tell one `authorYEARname` key from another. One cheap lookup.
            try:
                _a = s2_get(f"https://api.semanticscholar.org/graph/v1/paper/{_reg['paperId']}?fields=authors")
                dp["authors"] = _a.get("authors") or []
            except Exception:
                pass
            rv = {"defining_reason": _reg.get("reason"), "confidence": _reg.get("confidence"),
                  "canonical_name": _reg.get("canonical_name"),
                  "aliases": _reg.get("aliases") or [], "domain": _reg.get("domain"),
                  "is_coding_domain": _reg.get("scope") == "out_coding",
                  "looks_like_single_paper_evalset": None, "from_registry": True,
                  "is_variant": _reg.get("is_variant"), "parent_benchmark": _reg.get("parent_benchmark"),
                  "variant_scope": _reg.get("variant_scope"),
                  "defining_paper_defines": _reg.get("defining_paper_defines")}
    if dp is None:
        cands = build_cands(name, w)
        if not cands:
            json.dump({"benchmark": name, "flag": "no_candidates"}, open(outf, 'w')); return ("no_candidates", name)
        ctxt = "\n".join(f"[{i}] {c.get('title')} ({c.get('year')}, {c.get('citationCount')} citations)\n"
                         f"    {(c.get('abstract') or '(no abstract)')[:700]}" for i, c in enumerate(cands))
        rk = _ck("resolve", RESOLVE_VERSION, STRONG, name)
        rv = cache_get(rk)
        if rv is None:
            rv = jparse(llm(STRONG, RESOLVE_P.format(bench=name, dom=w.get('domain', ''),
                                                     url=(w.get('paper') or '')[:120], cands=ctxt))) or {}
            cache_put(rk, rv)
        idx = rv.get("defining_index", -1)
        if not isinstance(idx, int) or idx < 0 or idx >= len(cands):
            json.dump({"benchmark": name, "flag": "no_defining_paper", "resolution": rv,
                       "resolved_via": "none", "needs_web_confirmation": True,
                       "candidates": [c.get("title") for c in cands]}, open(outf, 'w'))
            try:
                qf = f"{D}/_needs_web_confirmation.json"
                q = json.load(open(qf)) if os.path.exists(qf) else {}
                q[name] = {"candidates_seen": [c.get("title") for c in cands][:8],
                           "reason": rv.get("defining_reason"), "queued_at": datetime.datetime.now().isoformat(timespec="seconds")}
                json.dump(q, open(qf, 'w'), ensure_ascii=False, indent=1)
            except Exception: pass
            return ("no_defining_paper", name)
        dp = cands[idx]
    if STAGE_MODE == "resolve":
        json.dump({"benchmark": name, "stage": "resolved_only",
                   "benchmark_type": w.get('benchmark_type') or 'atomic',
                   "off_thesis": w.get('off_thesis'),
                   "paperId": dp.get("paperId"), "resolved_paper": dp.get("title"),
                   "arxiv": (dp.get("externalIds") or {}).get("ArXiv"),
                   "resolved_citations": dp.get("citationCount"),
                   "resolution_reason": rv.get("defining_reason"),
                   "resolution_confidence": rv.get("confidence"),
                   "canonical_name": rv.get("canonical_name"), "aliases": rv.get("aliases"),
                   "domain": rv.get("domain"),
                   "scope": "out_coding" if rv.get("is_coding_domain") else "in",
                   "is_variant": rv.get("is_variant"), "parent_benchmark": rv.get("parent_benchmark"),
                   "defining_paper_defines": rv.get("defining_paper_defines")},
                  open(outf, 'w'), ensure_ascii=False, indent=1)
        return ("resolved", f"{name[:34]} -> '{str(dp.get('title'))[:30]}'")
    aliases = [a for a in (rv.get("aliases") or []) if isinstance(a, str) and len(a) >= 3] or [name.split('(')[0].strip()]
    # Aliases serve two different jobs. Finding candidate papers wants breadth; deciding "this
    # number is for THIS benchmark" wants a name the defining paper actually uses. Many listed
    # aliases never appear in their own defining paper (`OSWorld-Verified` or `OSWorld-MCP` listed
    # as aliases of OSWorld, for instance). So the full set is still used for recall, while identity
    # binding accepts only attested names. Purely mechanical: a substring test over the paper.
    # Names externally verified to mean a DIFFERENT benchmark. Attestation cannot catch these:
    # `tau^2-BENCH` and `OSWorld-G` are attested in their own papers, just not in ours. A row whose
    # binding quote names one of them is measuring somebody else's task set, and must not count as
    # ours however cleanly it is quoted.
    excluded_names = [a for a in (_ex.get("aliases_excluded") or []) if a]
    subset_names = [a for a in (_ex.get("subsets") or []) if a]
    _dtext = fulltext((dp.get("externalIds") or {}).get("ArXiv")) or ""
    _dn = re.sub(r'[^a-z0-9]', '', _dtext.lower())
    attested = [a for a in aliases
                if not _dn or re.sub(r'[^a-z0-9]', '', a.lower()) in _dn] or list(aliases)
    # An externally verified revision of the same task set belongs in the identity set even though
    # the defining paper predates it and therefore cannot attest it (OSWorld-Verified against the
    # original OSWorld paper).
    for a in (_ex.get("aliases_attested") or []):
        if a and a not in attested and a not in excluded_names:
            attested.append(a)
    aliases_unattested = [a for a in aliases if a not in attested]
    # variant-aware extraction: only when the defining paper defines the PARENT only
    _vinfo = {}
    try: _vinfo = (json.load(open(f"{D}/_benchmark_identity.json")).get(name) or {})
    except Exception: pass
    VAR_MODE = bool(_vinfo.get("is_variant")) and _vinfo.get("defining_paper_defines") == "parent_only"
    VAR_TAG = "_var1" if VAR_MODE else ""
    VAR_TXT = (VARIANT_CLAUSE.format(bench=name, parent=_vinfo.get("parent_benchmark") or "(parent)",
                                     scope=_vinfo.get("variant_scope") or "subset/track") if VAR_MODE else "")
    def_auth = {a.get("authorId") for a in (dp.get("authors") or []) if a.get("authorId")}
    cs = citers(dp["paperId"])
    # SELF_ROW: the sweep only reads papers that CITE the defining paper, so the defining paper's
    # own results would never be extracted. For a benchmark whose only result lives in its own
    # paper (a single-paper eval set), that means zero rows by construction. It is injected as a
    # pseudo-citer so its own method is extracted like any other row.
    _self = {"citingPaper": {"paperId": dp.get("paperId"), "title": dp.get("title"),
                             "abstract": dp.get("abstract"), "year": dp.get("year"),
                             "externalIds": dp.get("externalIds") or {},
                             "authors": dp.get("authors") or [], "_is_defining_paper": True}}
    cs = [_self] + list(cs)

    # RECOVERY MODE. `--only-dropped` keeps only the papers this record already lists in
    # `dropped_rows` -- the ones the extractor read and got no usable number out of.
    #
    # The extractor cannot be pointed at one paper, so without this mode recovering a row costs a
    # rebuild of the whole record, and a rebuild re-judges (and can change) rows that were fine.
    if ONLY_DROPPED:
        _want = {str(r.get("arxiv") or "").strip()
                 for r in (_ex.get("dropped_rows") or []) if r.get("arxiv")}
        if not _want:
            return ("no_dropped_rows", name[:40])
        cs = [p for p in cs
              if str(((p.get("citingPaper") or {}).get("externalIds") or {}).get("ArXiv") or "")
              in _want]
        if not cs:
            return ("no_dropped_rows", f"{name[:34]} (none of {len(_want)} is in the citer list)")

    # recall pre-filter (DECLARED heuristic): mechanical string match on LLM-provided aliases
    def enrich(p):
        cp = p["citingPaper"]; ax = (cp.get("externalIds") or {}).get("ArXiv")
        ft = fulltext(ax) if ax else None
        # Related work is stripped BEFORE the paper is admitted, not only when the context is
        # built. A paper that names the benchmark nowhere except in a list of other people's work
        # would otherwise be admitted, and the extractor would then find numbers in the paper's
        # OWN results table and record them against a benchmark it never ran.
        #
        # Commented-out LaTeX goes with it. A table an author cut but did not delete stays in the
        # source with every line behind a `%`.
        # Macros are expanded HERE, once, at the point the paper enters -- not inside whichever
        # reader happens to need it. Otherwise the first pass names a method by its macro, from
        # the unexpanded windows, and the retry looks that name up in a table that was expanded.
        ft = _expand_macros(ft) if ft else ft
        body_all = ft or ((cp.get("title") or "") + " " + (cp.get("abstract") or ""))
        body = _strip_related_work(strip_latex_comments(body_all))
        if any(a.lower() in body.lower() for a in aliases):
            cp["_ctx"] = snippets(ft, aliases) if ft else (cp.get("abstract") or "")[:2500]
            return cp
        return None
    with ThreadPoolExecutor(max_workers=FTW) as ex:
        matched = [f.result() for f in as_completed([ex.submit(enrich, p) for p in cs])]
    matched = [m for m in matched if m]

    # STAGE B: one call per paper, all fields
    def do_extract(cp):
        pid_k = cp.get("paperId") or (cp.get("externalIds") or {}).get("ArXiv") or (cp.get("title") or "")[:60]
        # SELF-ROW: the defining paper gets a table-first pass. Its own numbers live in tables
        # while the prose only claims superiority, so a prose quote fails the evidence gate.
        if cp.get("_is_defining_paper"):
            _ax = (cp.get("externalIds") or {}).get("ArXiv")
            _body = _expand_macros(fulltext(_ax) or "") if _ax else None
            _ev = extract_evidence(_body, aliases) if _body else ""
            if _ev:
                sk = _ck("selftable", EXTRACT_VERSION + SELFTABLE_VERSION + str(SELFTABLE_MAXTOK) + VAR_TAG,
                         MINI, name, pid_k)
                so = cache_get(sk)
                if so is None:
                    # RETRY, and do not cache an empty answer. On identical evidence this call
                    # sometimes returns nothing, and caching the miss would freeze "the paper
                    # reports no result" into the record. A found score is evidence; not finding
                    # one on a single sample is not evidence of absence. Only a `not_reported`
                    # verdict -- the model positively saying the paper has no number -- is an
                    # answer worth keeping.
                    so = {}
                    for _try in range(3):
                        so = jparse(llm(MINI, SELF_TABLE_P.format(bench=name, tables=_ev), SELFTABLE_MAXTOK)) or {}
                        if so.get("absolute_score") or so.get("not_reported"): break
                    if so.get("absolute_score") or so.get("not_reported"):
                        cache_put(sk, so)
                # The defining paper's OTHER rows -- its baselines, the models it prompted, human
                # performance -- become rows of their own, marked as coming from the paper that
                # defines the benchmark. They are the reference frame every later number is
                # implicitly compared against.
                _extra = []
                for _b in (so.get("baselines") or []):
                    if not isinstance(_b, dict) or not _b.get("score") or not _b.get("method"):
                        continue
                    _r = {"tests_on_benchmark": True, "method_name": _b.get("method"),
                          "absolute_score": _b.get("score"), "metric": _b.get("metric"),
                          "score_evidence_quote": _b.get("quote"),
                          "benchmark_binding_quote": _b.get("quote"),
                          "method_type": "model" if _b.get("is_human") else None,
                          "confidence": 0.8}
                    _r = _validate_score(_r, _body or _ev)
                    if not _r.get("absolute_score"):
                        # Rejected, and recorded as rejected, which keeps the gate auditable. `lb`
                        # takes only rows WITH a score and `dropped` takes the rest, so keeping the
                        # row costs nothing on the page.
                        _r["score_rejected"] = True
                        _r["_title"] = (cp.get("title") or "")[:80]; _r["_year"] = cp.get("year")
                        _r["_paperId"] = cp.get("paperId"); _r["_arxiv"] = _ax
                        _r["_from_defining_paper"] = True
                        _r["_defining_paper_baseline"] = True
                        _r["_auth"] = set(); _r["_ctx"] = ""
                        _extra.append(_r)
                        continue
                    _r = _validate_evidence(_r, _body or _ev, attested, excluded_names, subset_names)
                    _r["citation_anchor"] = {"self": True, "matches_defining": True}
                    _r["_title"] = (cp.get("title") or "")[:80]; _r["_year"] = cp.get("year")
                    _r["_paperId"] = cp.get("paperId"); _r["_arxiv"] = _ax
                    _r["_from_defining_paper"] = True
                    _r["_defining_paper_baseline"] = True
                    _r["_is_human_performance"] = bool(_b.get("is_human"))
                    _r["_ctx"] = _ev[:9000]
                    _r["_auth"] = set()
                    _extra.append(_r)
                # The baselines must not depend on the paper ALSO scoring a system of its own. A
                # defining paper may report a table of models it prompted and no system it calls
                # its own; that is precisely the case this stage exists for, so it gets a carrier
                # that holds the baselines and is never itself a row.
                if not so.get("absolute_score") and _extra:
                    return {"tests_on_benchmark": True, "_defining_paper_extra": _extra,
                            "_carrier_only": True, "_auth": set(), "_ctx": "",
                            "_paperId": cp.get("paperId"), "_title": (cp.get("title") or "")[:80]}
                if so.get("absolute_score"):
                    o = {"tests_on_benchmark": True, **so}
                    o["_defining_paper_extra"] = _extra
                    o = _validate_score(o, _body or _ev)
                    o = _validate_evidence(o, _body or _ev, attested, excluded_names, subset_names)
                    o["citation_anchor"] = {"self": True, "matches_defining": True}
                    o["_title"] = (cp.get("title") or "")[:80]; o["_year"] = cp.get("year")
                    o["_paperId"] = cp.get("paperId"); o["_arxiv"] = _ax
                    o["_from_defining_paper"] = True; o["_ctx"] = _ev[:9000] + setup_section(_ev)
                    o["_auth"] = set(a.get("authorId") for a in (cp.get("authors") or []) if a.get("authorId"))
                    return o
        _cax = (cp.get("externalIds") or {}).get("ArXiv")
        # A cache key has to name every input that reaches the model, not just the ones that are
        # easy to hash. The context itself is part of the key (a fingerprint of the actual input,
        # not only a version stamp), so changing what the judge is SHOWN invalidates the entry.
        # maxtok belongs in the key: answers truncated under a lower cap must not be served back
        # after the cap is raised. CTX_CAP belongs in the key: it decides how much of `_ctx` the
        # model is actually shown.
        ck = _ck("extract", EXTRACT_VERSION + VAR_TAG, MINI, name, pid_k, EXTRACT_MAXTOK, CTX_CAP,
                 hashlib.sha1((cp.get("_ctx") or "").encode()).hexdigest()[:12])
        o = cache_get(ck)
        if o is None and _cax not in REFETCHED:
            # Carried forward only for a negative, and only when the paper's text has not changed
            # underneath it. The prior versions' cache key hashes the paper id, not the context, so
            # a re-fetched full text does NOT invalidate the entry -- reusing one of those would
            # re-freeze a judgment made about a landing page or a PDF binary.
            # Only the MOST RECENT prior answer counts. Looping until a negative turns up would be
            # a search that stops when it finds the answer it wants to reuse.
            # And only for an answer that SAYS no. `not _po.get(...)` is true of three different
            # things: the model said false, the model left the field out, and the call returned
            # nothing parseable and `{}` was stored. Two of those are silence, and silence carried
            # forward would become a verdict that no later version revisits.
            for _pv in PRIOR_EXTRACT_VERSIONS:
                _po = cache_get(_ck("extract", _pv + VAR_TAG, MINI, name, pid_k))
                if _po is None:
                    continue
                if _po.get("tests_on_benchmark") is False:
                    o = dict(_po); o["_carried_from"] = _pv
                    cache_put(ck, o)
                break
        if o is None:
            for _try in range(3):
                o = jparse(llm(MINI, EXTRACT_P.format(bench=name, aliases=", ".join(aliases[:6]),
                                                      variant_clause=VAR_TXT,
                                                      # The answer carries a per-row evidence
                                                      # array, so the output cap must be large
                                                      # enough not to truncate the JSON mid-array.
                                                      ctx=cp["_ctx"][:CTX_CAP]), EXTRACT_MAXTOK))
                if o: break
            # Never cache a failed parse. Caching `{}` would record "this paper reports nothing" as
            # a finding about the paper, when it is a fact about a truncated response.
            if o: cache_put(ck, o)
            else: o = {}
        o = dict(o)
        # A paper judged not to test the benchmark needs none of what follows: it cannot reach the
        # leaderboard, so there is no score to gate, no binding to check and no citation to anchor.
        # Every one of those steps would read the paper's full text to produce fields that are
        # then discarded.
        if not o.get("tests_on_benchmark"):
            o["_title"] = (cp.get("title") or "")[:80]; o["_year"] = cp.get("year")
            o["_paperId"] = cp.get("paperId"); o["_arxiv"] = _cax
            o["_from_defining_paper"] = bool(cp.get("_is_defining_paper"))
            o["_auth"] = {a.get("authorId") for a in (cp.get("authors") or []) if a.get("authorId")}
            o["_ctx"] = cp["_ctx"]
            return o
        # The paper's own source, fetched once: the retry harvests tables from it, the evidence
        # gates check every quote against it, and the citation anchor needs its bibliography. It is
        # a cache hit -- the name pre-filter already fetched this paper.
        _full = fulltext(_cax) if _cax else None
        _body, _bib = split_bib(_full) if _full else ("", "")
        # Same text the context was built from (`enrich` expands at the door). The retry reads its
        # table out of `_body` and `_validate_score` checks the number against it, so `_body` is
        # expanded as well.
        _body = _expand_macros(_body) if _body else _body
        # The gates check every quote against what the paper prints, so commented-out lines are not evidence.
        _body = strip_latex_comments(_body) if _body else _body
        o = _validate_score(o, _body or cp.get("_ctx") or "")
        # Correction pass against the LaTeX result tables. Fires in TWO cases, both of which mean
        # "this paper tests on the benchmark but we do not have a usable number yet":
        #   - the gate rejected a score (the number quoted was not verifiable), and
        #   - no score came back at all: the judge saw enough context to identify the experiment
        #     and not enough to see the number, which is exactly what a table lookup fixes.
        _need_retry = o.get("tests_on_benchmark") and (
            o.get("score_rejected") or (not o.get("absolute_score") and not o.get("not_reported")))
        if _need_retry:
            _tabs = extract_evidence(_body, aliases, o.get("method_name"))
            if _tabs:
                # The tables ARE the input to this call, so they belong in its key, as the context
                # does in the extract key: expanding a macro rewrites the table, and the retry must
                # not serve back the answer computed from the unexpanded one. `maxtok` is in the
                # key for the same reason: a truncated answer must not survive a raised ceiling.
                rk2 = _ck("retry_table", EXTRACT_VERSION + VAR_TAG, MINI, name,
                          cp.get("paperId") or _cax, o.get("method_name"), RETRY_MAXTOK,
                          hashlib.sha1(_tabs.encode()).hexdigest()[:12])
                o2 = cache_get(rk2)
                if o2 is None:
                    o2 = jparse(llm(MINI, RETRY_TABLE_P.format(
                        bench=name, aliases=", ".join(aliases[:6]), method=o.get("method_name"),
                        backbone=o.get("backbone"), tables=_tabs), RETRY_MAXTOK)) or {}
                    # Never cache a failed parse: an empty answer is not a finding, and a cached
                    # `{}` would stand as a permanent "this table holds no number".
                    if o2:
                        cache_put(rk2, o2)
                if o2.get("absolute_score"):
                    cand = {**o, "absolute_score": o2.get("absolute_score"),
                            "score_evidence_quote": o2.get("score_evidence_quote"),
                            "metric": o2.get("metric") or o.get("metric")}
                    cand.pop("score_rejected", None); cand.pop("score_claimed_but_unverified", None)
                    cand = _validate_score(cand, _body or _tabs)
                    if cand.get("score_verified"):
                        cand["score_corrected_by_table_retry"] = True
                        o = cand
                elif o2.get("not_reported"):
                    o["score_not_reported_confirmed"] = True
                elif (o2.get("score_settings") or []) and not (o.get("score_settings") or []):
                    # The retry read the table and listed the paper's numbers per setting without
                    # naming an overall figure. The settings are kept for the headline step below.
                    o["score_settings"] = o2["score_settings"]
                    o["_settings_from_table_retry"] = True
        # A row with verified per-setting numbers and no overall figure. Whether one setting IS
        # the overall figure is a judgment, so the strong model makes it; see
        # _headline_from_settings.
        if o.get("tests_on_benchmark") and not o.get("absolute_score") and not o.get("not_reported"):
            _src_h = _body or cp.get("_ctx") or ""
            _st = [x for x in (o.get("score_settings") or []) if isinstance(x, dict) and x.get("score")
                   and quote_in(x.get("quote"), _src_h)]
            if _st:
                o = _headline_from_settings(o, name, aliases, _st, _src_h)
        # Keep the source the row was validated against: the escalation below sees only a prose
        # window, and re-checking a table-derived binding quote against that window would mark a
        # correctly verified binding as unverified.
        o["_src"] = _body or cp.get("_ctx") or ""
        o = _validate_evidence(o, o["_src"], attested, excluded_names, subset_names)
        _dauth = ((dp.get("authors") or [{}])[0] or {}).get("name")
        o["citation_anchor"] = citation_anchor(_body, _bib, aliases, dp.get("title"),
                                               (dp.get("externalIds") or {}).get("ArXiv"), _dauth)
        o["_title"] = (cp.get("title") or "")[:80]; o["_year"] = cp.get("year")
        o["_paperId"] = cp.get("paperId"); o["_arxiv"] = _cax
        o["_from_defining_paper"] = bool(cp.get("_is_defining_paper"))
        o["_auth"] = {a.get("authorId") for a in (cp.get("authors") or []) if a.get("authorId")}
        o["_ctx"] = cp["_ctx"]; return o
    with ThreadPoolExecutor(max_workers=LLMW) as ex:
        rows = [f.result() for f in as_completed([ex.submit(do_extract, m) for m in matched])]
    testers = [r for r in rows if r.get("tests_on_benchmark")]
    # escalation: re-judge low-confidence / score-setting rows with STRONG, one pass, all fields.
    # Self-rows already went through the table-first pass; re-running the generic prompt on them
    # would overwrite a verified table quote with a prose quote and fail the gate.
    # A row whose score came from the table retry is excluded for the same reason: the generic
    # prompt over the prose snippets finds no number there, and `r.update(...)` would write that
    # null over the verified score.
    esc = [r for r in testers
           if not r.get("_from_defining_paper") and not r.get("score_corrected_by_table_retry")
           # A headline chosen from verified settings came from more text than the prose
           # window the re-read sees; re-reading would put the null back.
           and not (r.get("headline_from_settings") or {}).get("setting")
           and ((r.get("confidence") or 0) < 0.7 or r.get("absolute_score"))]
    def do_strong(r):
        ck = _ck("extract", EXTRACT_VERSION + VAR_TAG, STRONG, name, r.get("_title", ""),
                 EXTRACT_MAXTOK, CTX_CAP,
                 hashlib.sha1((r.get("_ctx") or "").encode()).hexdigest()[:12])
        o = cache_get(ck)
        if o is None:
            for _try in range(3):
                o = jparse(llm(STRONG, EXTRACT_P.format(bench=name, aliases=", ".join(aliases[:6]),
                                                        variant_clause=VAR_TXT,
                                                        ctx=r["_ctx"][:CTX_CAP]), EXTRACT_MAXTOK))
                if o: break
            if o: cache_put(ck, o)
            else: o = {}
        if o:
            o = _validate_score(o, r.get("_ctx") or "")
            if r.get("score_verified") and not o.get("absolute_score"):
                # The escalation sees a prose window; a number that lives only in a table is
                # not in it. Absence there is not evidence against a score already verified
                # against the source, so the strong pass may refine the other fields but never
                # retract the number.
                for _k in ("absolute_score", "score_evidence_quote", "metric", "score_verified"):
                    o.pop(_k, None)
                o.pop("score_rejected", None); o.pop("score_claimed_but_unverified", None)
            # The second read re-sends the SAME prompt over the SAME context the small model
            # already read, changing only which model reads it, and its result is merged over the
            # first answer. Every overwritten value is kept, so each override can be checked.
            #
            # Every overwritten value, not an allowlist of interesting fields: diffing the dict
            # covers fields that do not exist yet.
            _upd = {k: v for k, v in o.items() if not k.startswith('_')}
            _was = {k: r.get(k) for k, v in _upd.items() if r.get(k) != v}
            r.update(_upd)
            r["strong_pass"] = {
                "ran": True,
                "why": "low confidence" if (r.get("confidence") or 0) < 0.7 else "row carries a score",
                # What mini said, for every field the strong model disagreed with. The new value is
                # the row's own value, so this is the whole before-and-after.
                "mini_said": _was or None,
                "n_changed": len(_was),
            }
            _validate_evidence(r, r.get("_src") or r.get("_ctx") or "", attested, excluded_names, subset_names)
        return r
    with ThreadPoolExecutor(max_workers=LLMW) as ex:
        [f.result() for f in as_completed([ex.submit(do_strong, r) for r in esc])]

    # STAGE C: assemble (mechanical)
    # Baseline rows the defining paper reported, promoted to rows of their own.
    _base = []
    for r in testers:
        _base += (r.pop("_defining_paper_extra", None) or [])
    testers = testers + _base
    indep = [r for r in testers if not r.get("_from_defining_paper") and not (r["_auth"] & def_auth)]
    lb = [{"method": r.get("method_name"), "backbone": r.get("backbone"), "method_type": r.get("method_type"),
           "score": r.get("absolute_score"), "metric": r.get("metric"), "full_set": r.get("evaluated_full_set"),
           "changed_protocol": r.get("changed_protocol"),
           "trained_on_benchmark": r.get("trained_on_benchmark"), "repro": r.get("reproducible_harness"),
           "paper": r.get("_title"), "year": r.get("_year"), "confidence": r.get("confidence"),
           "evaluated_target": r.get("evaluated_target"), "parent_score": r.get("parent_score"),
           "paperId": r.get("_paperId"), "arxiv": r.get("_arxiv"),
           "score_evidence_quote": r.get("score_evidence_quote"),
           "benchmark_binding_quote": r.get("benchmark_binding_quote"),
           "benchmark_binding_evidence": r.get("benchmark_binding_evidence"),
           "binding_roles_covered": r.get("binding_roles_covered"),
           "n_binding_evidence_verified": r.get("n_binding_evidence_verified"),
           "binding_chain_verified": r.get("binding_chain_verified"),
           "binding_established_by": r.get("binding_established_by"),
           # The quotes themselves, not only the verdicts. A row carrying a verdict with no quote
           # in the record cannot be audited, and these fields decide whether a number is
           # comparable.
           # `method_type_reason` is the only place "is this a solver or the environment it runs
           # in" can be read back; the sampling fields are what makes a best-of-k number labelled
           # rather than silently pooled with single-run ones.
           "method_type_reason": r.get("method_type_reason"),
           "sampling": r.get("sampling"),
           "sampling_quote": r.get("sampling_quote"),
           "sampling_verified": r.get("sampling_verified"),
           "sampling_quote_unsupportive": r.get("sampling_quote_unsupportive"),
           "metric_quote": r.get("metric_quote"),
           "full_set_quote": r.get("full_set_quote"),
           "changed_protocol_quote": r.get("changed_protocol_quote"),
           "trained_on_benchmark_quote": r.get("trained_on_benchmark_quote"),
           "backbone_quote": r.get("backbone_quote"),
           # The three inputs to the verdict, not only the verdict. Without them a `false` cannot
           # be read: the fields the gate computes are as necessary to review it as the fields the
           # model returns.
           "binding_quote_in_source": r.get("binding_quote_in_source"),
           "binding_quote_names_benchmark": r.get("binding_quote_names_benchmark"),
           "benchmark_binding_verified": r.get("benchmark_binding_verified"),
           "binding_names_excluded_sibling": r.get("binding_names_excluded_sibling"),
           "binding_names_subset": r.get("binding_names_subset"),
           "metric_verified": r.get("metric_verified"),
           "full_set_verified": r.get("evaluated_full_set_verified"),
           "changed_protocol_verified": r.get("changed_protocol_verified"),
           # Why a quote failed matters: "not in the paper" is a fabrication, "in the paper but
           # says nothing about a change" is a misread. Every `*_quote_unsupportive` flag is
           # carried out, so no rejection reaches the record as an unexplained `false`.
           "changed_protocol_quote_unsupportive": r.get("changed_protocol_quote_unsupportive"),
           "full_set_quote_unsupportive": r.get("full_set_quote_unsupportive"),
           "trained_on_benchmark_quote_unsupportive": r.get("trained_on_benchmark_quote_unsupportive"),
           "metric_quote_unsupportive": r.get("metric_quote_unsupportive"),
           "trained_on_benchmark_verified": r.get("trained_on_benchmark_verified"),
           "backbone_verified": r.get("backbone_verified"),
           "citation_anchor": r.get("citation_anchor"),
           "score_verified": r.get("score_verified"), "score_rejected": r.get("score_rejected"),
           "score_multivalued": r.get("score_multivalued"),
           "score_settings": r.get("score_settings"),
           "n_settings_verified": r.get("n_settings_verified"),
           "binding_colocated": r.get("binding_colocated"),
           # The other half of the proximity test. Without it a row reads
           # `binding_colocated: false` next to `binding_established_by: score_table_caption`, and
           # no field says whether the caption named the benchmark.
           "binding_table_caption_names_benchmark": r.get("binding_table_caption_names_benchmark"),
           "score_claimed_but_unverified": r.get("score_claimed_but_unverified"),
           "score_corrected_by_table_retry": r.get("score_corrected_by_table_retry"),
           "score_not_reported_confirmed": r.get("score_not_reported_confirmed"),
           "on_official_board": r.get("on_official_board"),
           "score_cell": r.get("score_cell"), "score_column": r.get("score_column"),
           "score_column_direction": r.get("score_column_direction"),
           "row_group": r.get("row_group"), "row_group_mismatch": r.get("row_group_mismatch"),
           "on_benchmark_axis": r.get("on_benchmark_axis"),
           "other_metrics": r.get("other_metrics"),
           "paper_defined_metrics": r.get("paper_defined_metrics"),
           "metric_alignment_why": r.get("metric_alignment_why"),
           "column_disagreement": r.get("column_disagreement"),
           "paper_claim": r.get("paper_claim"),
           "strong_pass": r.get("strong_pass"),
           "from_defining_paper": r.get("_from_defining_paper"),
           "defining_paper_baseline": r.get("_defining_paper_baseline"),
           "is_human_performance": r.get("_is_human_performance"),
           "comparison_type": ("author_reported_only" if r.get("_from_defining_paper") else "independent")}
          for r in testers if r.get("absolute_score")]
    # Rows that were judged to test this benchmark but carry no score are recorded with why they
    # were dropped, so the gap between `n_tests_on_it` and `len(leaderboard)` is accountable
    # rather than assumed.
    dropped = [{"method": r.get("method_name"), "paper": r.get("_title"), "arxiv": r.get("_arxiv"),
                "confidence": r.get("confidence"), "metric": r.get("metric"),
                "reason": ("score_rejected_by_gate" if r.get("score_rejected") else
                           "author_says_not_reported" if r.get("not_reported") or r.get("score_not_reported_confirmed") else
                           "claimed_but_unverified" if r.get("score_claimed_but_unverified") else
                           "settings_without_overall_figure" if r.get("score_settings") else
                           "no_number_extracted")}
               for r in testers if not r.get("absolute_score") and not r.get("_carrier_only")]
    ma = [x for x in lb if x["method_type"] == "multi_agent" and x["repro"] in ("R1", "R2")]
    _t = assess_testability(name, dp)
    res = {"benchmark": name, "benchmark_type": w.get('benchmark_type') or 'atomic',
           "testable": _t.get("testable"), "blockers": _t.get("blockers"),
           "blocker_evidence": _t.get("blocker_evidence"), "testability_facts": _t,
           "resolved_via": "registry" if (rv or {}).get("from_registry") else "curated_or_s2_or_paperclip",
           "is_variant": rv.get("is_variant"), "parent_benchmark": rv.get("parent_benchmark"),
           "defining_paper_defines": rv.get("defining_paper_defines"),
           "off_thesis": w.get('off_thesis'),
           "paperId": dp["paperId"], "resolved_paper": dp.get("title"),
           "arxiv": (dp.get("externalIds") or {}).get("ArXiv"),
           "resolved_citations": dp.get("citationCount"), "resolution_reason": rv.get("defining_reason"),
           "resolution_confidence": rv.get("confidence"), "canonical_name": rv.get("canonical_name"),
           # A duplicate marking is an adjudication over the whole corpus, made outside this
           # per-benchmark pass; rewriting the record must not silently discard it. Both records
           # are still extracted -- their leaderboards were built independently, so the union has
           # rows neither has alone -- and folding them is left to the downstream merge.
           # Record-level fields other stages add (`leaderboard_official`, read from the official
           # boards) are carried the same way.
           "leaderboard_official": _ex.get("leaderboard_official"),
           "duplicate_of": _ex.get("duplicate_of"),
           "duplicate_reason": _ex.get("duplicate_reason"),
           "aliases": aliases, "aliases_attested": attested,
           "aliases_excluded": excluded_names, "subsets": subset_names,
           "identity_provenance": _ex.get("identity_provenance"),
           "aliases_unattested": aliases_unattested, "domain": rv.get("domain"),
           "scope": "out_coding" if rv.get("is_coding_domain") else "in",
           "llm_flags_single_paper_evalset": rv.get("looks_like_single_paper_evalset"),
           "n_citers": len(cs), "n_name_match": len(matched), "n_tests_on_it": len(testers),
           "independent_adopters": len(indep),
           "legitimacy": "single_paper_evalset" if len(indep) == 0 else ("emerging" if len(indep) == 1 else "ok"),
           "leaderboard": lb, "dropped_rows": dropped,
           "method_type_counts": {t: sum(1 for x in lb if x["method_type"] == t) for t in ("model", "single_agent", "multi_agent")},
           "has_multiagent_reproducible_comparator": bool(ma),
           "declared_heuristics": ["full_text_name_prefilter(aliases from LLM)", "legitimacy thresholds 0/1/>=2"],
           "provenance": {"pipeline": PIPELINE_VERSION, "resolve_version": RESOLVE_VERSION,
                          "extract_version": EXTRACT_VERSION,
                          "extract_patches": ["hq2 context: every mention, merged windows, first then numbered windows",
                                              "hq2 table retry keeps per-setting numbers",
                                              "hq2 headline from verified settings by the main model (" + HEADLINE_VERSION + ")"],
                          # What the defining paper was asked for. It decides whether the record
                          # holds that paper's whole results table or only the system it proposes,
                          # and it moves independently of the extractor -- so two records can carry
                          # the same extract version and contain different things.
                          "selftable_version": SELFTABLE_VERSION, "models": {"resolve": STRONG, "extract": MINI, "escalate": STRONG},
                          "prices_usd_per_mtok": {k: list(v) for k, v in PRICE.items()},
                          "price_source": PRICE_SRC,
                          "generated_at": datetime.datetime.now().isoformat(timespec="seconds")}}
    # Carry earlier stages' row annotations onto the rebuilt rows, and keep their version stamps
    # so a later run can tell what has been judged and what has not.
    _nm, _ns = carry_annotations(lb, _ex.get("leaderboard") or [])
    # Every stage stamp the old record carried, not a hand-written list of stages: an enumerated
    # list silently omits the stamps of stages added later, and the omission looks like the stage
    # never ran.
    for _k, _v in (_ex.get("provenance") or {}).items():
        if _v is not None and (_k.endswith("_version") or _k == "stale_fulltext_refresh") \
                and _k not in ("extract_version", "resolve_version"):
            res["provenance"][_k] = _v
    res["annotations_carried_rows"] = _nm
    json.dump(res, open(outf, 'w'), ensure_ascii=False, indent=1)
    return ("done", f"{name[:26]} | '{(dp.get('title') or '')[:26]}'({dp.get('citationCount')}c) "
                    f"citers={len(cs)} tests={len(testers)} methods={len(lb)} ma={len(ma)}"
                    + (f" carried={_nm}" if _nm else ""))

def main():
    wd = {x['benchmark']: x for x in json.load(open(f'{D}/_website_data.json'))}
    recs = [{"benchmark": x['benchmark'], "arxiv_id": x.get('arxiv_id')}
            for x in wd.values() if any(str(x.get('tier', '')).startswith(t) for t in TIERS)]
    if ONLY: recs = [r for r in recs if ONLY.lower() in r['benchmark'].lower()]
    if REDO_EVIDENCED:
        _ev_names = set()
        for _f in glob.glob(f"{OUT}/*.json"):
            try: _d = json.load(open(_f))
            except Exception: continue
            _lb = _d.get("leaderboard") or []
            if _lb and "citation_anchor" in _lb[0]:
                _ev_names.add(_d["benchmark"])
        recs = [r for r in recs if r["benchmark"] in _ev_names]
    if SAMPLE and SAMPLE < len(recs):
        _stride = len(recs) / SAMPLE
        recs = [recs[int(i * _stride)] for i in range(SAMPLE)]
    print(f"[start] v3 stage={STAGE_MODE} | {len(recs)} {'/'.join(TIERS)} | s2_keys={len(S2KEYS)} | LLM-judged resolution", flush=True)
    if recs:
        config.require_endpoint(); config.api_key()
    t0 = time.time()
    for i, rec in enumerate(recs):
        try: st, msg = process(rec, wd)
        except Exception as e: st, msg = "ERROR", f"{rec['benchmark'][:26]}: {str(e)[:90]}"
        c = sum(usage[m][0] / 1e6 * PRICE[m][0] + usage[m][1] / 1e6 * PRICE[m][1] for m in PRICE)
        print(f"[{i+1}/{len(recs)}] {st}: {msg} | ${c:.2f} | {time.time()-t0:.0f}s", flush=True)
    c = sum(usage[m][0] / 1e6 * PRICE[m][0] + usage[m][1] / 1e6 * PRICE[m][1] for m in PRICE)
    print(f"[DONE] cost=${c:.2f} mini={usage[MINI]} strong={usage[STRONG]} time={time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__": main()
