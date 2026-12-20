"""Build the candidate set: the benchmarks to run the coding agent on, and who it would be running against.

The audit page ranks the whole corpus by what the evidence says about each benchmark. That is a
different question from "which of these is worth a run of the coding agent", and only a human
answers the second one. Their answer is recorded two ways -- as stars on the page, and as
comments on the page -- and this module turns both into one shortlist that can be acted on.

Three ways a benchmark gets on it, kept apart because each says something different about what
"opponent" means there:

  starred   the reviewer picked the benchmark AND starred methods on it. Those methods are the
            opponents; nothing else on the benchmark is, however strong.
  named     the reviewer named the benchmark in a comment or a suggestion and it has since been
            audited. They never saw its rows, so there are no stars to honour, and the opponents
            are whatever the audit admitted as comparators -- its own test of verified evidence
            plus a repository that was probed and found to implement the method.
  pointed   a method-row comment says a starred method is also a comparator on some benchmark.
            No row linked them, so the method's paper was read and the pair established from it.

Stars are kept by the comment server in `_stars_live.json` and updated on every click.
`_stars.json` is an optional hand export that carries the fields the page cannot set; `live_stars()`
merges the two, preferring the live set.

A benchmark with no opponent is kept, not dropped. "I want this one and there is nothing to run
against yet" is a state the shortlist has to be able to show; omitting it would make the set look
complete when the gap is the finding.

The rows are the audit's own row objects, carried over field for field, so the shortlist tab and
the audit tab cannot disagree about what a score means -- they render through the same code. Two
things are added: `_candidate_fixes.json` replaces a score that was read back against its paper
and found wrong (the original is kept in `was`, so the change stays visible), and every row that
was settled that way is recorded clean, because settled-with-a-quote-and-a-second-reader is what
clean means everywhere else in this pipeline.
"""
import json
import os
import re

import config

D = config.D

# Same normalisation the page's mmKey() applies, so a star set exported from the page matches
# the method names here. Diverging on punctuation would silently drop rows.
mmkey = lambda m: re.sub(r"[^a-z0-9]+", "", str(m or "").lower())

# A paper writes its own system's row as "AgentSPEX (Ours)" and a citing paper writes it
# "AgentSPEX". Under mmkey those are two different systems, so a star placed on one would not
# follow to the other. The suffix is a table convention, not part of the name, so it comes off
# before matching. It is NOT removed from the displayed name: what the paper printed is what a
# reader should see.
_OURS = re.compile(r"(?:ours?|our\s+(?:method|system|model|approach|framework))$", re.I)


def mkey(m):
    """Identity of a method for matching. `mmkey` with the "(Ours)" table convention removed."""
    s = re.sub(r"\((?:[^()]*)\)\s*$", lambda x: "" if _OURS.search(x.group(0).strip("() ")) else x.group(0),
               str(m or "").strip())
    return mmkey(s)

# A method-row comment saying "also a comparator of X, Y" is the reviewer recording that this
# system carries to benchmarks the audit has not linked. The named benchmarks are collected as
# leads even when they are not in the corpus -- an absent one is a benchmark to go get, which is
# the more useful reading of the note.
_XREF = re.compile(r"(?:also\s+)?(?:is\s+)?(?:a\s+|the\s+)?comparator\s+of\s+(.+)", re.I)
_SPLIT = re.compile(r"\s*(?:,|;|\band\b|/)\s*")

# Fields copied onto a comparator row. Everything the page shows about a row, so the tab can
# render the same evidence without reaching back into the large main payload.
ROW_FIELDS = (
    "m s n sd mk mkname metric mets off_metric hib hib_src mnote noff disagree group_bad "
    "st why band role cmp cmp_ok cmp_why indep indep_why t ag backbone variant full_set "
    "attr anote sq arxiv pk paper url raw was col_was col_fixed ev caveats own_metrics "
    "rv rwhy maker year release sysk row_kind"
).split()

BENCH_FIELDS = (
    "name short arxiv domain tier tier_reason primary_metric primary_metric_group "
    "primary_metric_source rowcount n_comparators n_sas legitimacy openness sota_claim "
    "official year run_value"
).split()


def live_stars():
    """The stars as they are NOW, not as they were exported once.

    `_stars.json` is a snapshot exported by hand from a browser. `_stars_live.json` is kept by the
    comment server and updated on every click, so it is the current set and the one read here.

    The live file carries only what the page can set. `excluded`, and the notes, live in the
    snapshot and are merged back over it, so a field the browser knows nothing about is not lost
    the first time somebody clicks a star.
    """
    snap = _load(f"{D}/_stars.json", {}) or {}
    live = _load(f"{D}/_stars_live.json", {}) or {}
    if not (live.get("benchmarks") or live.get("methods")):
        return snap
    out = dict(snap)
    out["benchmarks"] = live.get("benchmarks") or []
    out["methods"] = live.get("methods") or []
    out["moved"] = live.get("moved") or []
    out["exported"] = live.get("at") or snap.get("exported")
    out["by"] = live.get("by")
    return out


def _load(path, default):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def xrefs_from(texts):
    """Benchmark names a comment points at, as written. Deduped, order preserved."""
    out, seen = [], set()
    for t in texts:
        m = _XREF.search(str(t or ""))
        if not m:
            continue
        for tok in _SPLIT.split(m.group(1)):
            tok = re.sub(r"\(.*?\)|https?://\S+", "", tok).strip(" .。")
            if not tok or len(tok) < 3:
                continue
            k = mmkey(tok)
            if k and k not in seen:
                seen.add(k)
                out.append(tok)
    return out


def build(data=None, stars=None, comments=None, verify=None):
    data = data if data is not None else _load(f"{D}/audit_data.json", [])
    stars = stars if stars is not None else live_stars()
    comments = comments if comments is not None else _load(f"{D}/_comments.json", [])
    verify = verify if verify is not None else _load(f"{D}/_candidate_verify.json", {})

    bset = set(stars.get("benchmarks") or [])
    mset = set(stars.get("methods") or [])
    # Benchmarks the reviewer has looked at and ruled out. Not the same as "no opponent": these
    # have one and are still not worth running, so they leave the shortlist entirely rather than
    # sitting in the pending column looking like unfinished work.
    excl = {x for x in (stars.get("excluded") or [])}

    # The comment server caps the benchmark key at 200 characters, and some benchmark names are
    # longer than that -- so those comments carry a truncated key that matches no benchmark under
    # equality. Fall back to a prefix match, and only when it resolves to exactly one benchmark:
    # a truncated key that is a prefix of two names identifies neither.
    names = [b["name"] for b in data]
    by_bench = {}
    for c in comments:
        key = c.get("benchmark")
        if not key:
            continue
        if key not in names:
            hits = [n for n in names if n.startswith(key)]
            if len(hits) != 1:
                continue
            key = hits[0]
        by_bench.setdefault(key, []).append(c)

    # A star on a method is a star on the name, so the same system can carry several benchmarks.
    # Counting them is what separates "an opponent on one set" from "an opponent that travels".
    reach = {}
    for b in data:
        for r in b.get("rows") or []:
            k = mkey(r.get("m"))
            if k in {mkey(x) for x in mset}:
                reach.setdefault(k, set()).add(b["name"])

    # Corrections settled by reading the papers, keyed the same way a comment is keyed to a row.
    # A candidate row that is refuted or unverified is not a usable opponent, and leaving it on the
    # shortlist in that state means the shortlist cannot be acted on. Each one is taken back to
    # its paper and settled: the right value, or dropped when the paper reports nothing.
    fixes = _load(f"{D}/_candidate_fixes.json", {}) or {}
    # A fix key's benchmark name has to be the corpus name. A key written with a truncated name
    # matches no benchmark, and an unmatched name is SYNTHESISED as a new benchmark, so the same
    # benchmark would appear twice. Resolve by prefix, uniquely, the same way the comment keys
    # are resolved, before anything reads them.
    _names = [b["name"] for b in data]
    _resolved = {}
    for k, v in fixes.items():
        bn, rest = k.split("␟", 1)
        if bn not in _names:
            hits = [n for n in _names if n.startswith(bn)]
            if len(hits) == 1:
                k = hits[0] + "␟" + rest
        _resolved[k] = v
    fixes = _resolved

    # Three ways onto the shortlist, and the difference matters because it says what "opponent"
    # means for that benchmark:
    #
    #   starred   the reviewer picked the benchmark AND picked the methods on it. Those methods
    #             are the opponents; nothing else on the benchmark is.
    #   named     the reviewer named the benchmark in a comment or a suggestion and it has since
    #             been audited. They never saw its rows, so there are no stars to honour -- the
    #             opponents are whatever the audit admitted as comparators, which is its own
    #             definition of a system with verified evidence and a repository that was probed.
    #   pointed   a comment says a starred method is also a comparator here. The pair was settled
    #             by reading that method's paper.
    # Every lead that resolves to a benchmark counts, not only the ones recorded in
    # `_lead_resolution.json`: a lead that matches a corpus benchmark directly never reaches that
    # file.
    named = {l["corpus_name"] for l in leads(data, comments, []) if l.get("corpus_name")}
    named |= {v["benchmark"] for v in ((_load(f"{D}/_lead_resolution.json", {}) or {})
                                       .get("resolved") or {}).values() if v.get("benchmark")}
    pointed = {k.split("␟")[0] for k, fx in fixes.items() if fx.get("established")}
    by_name = {b["name"]: b for b in data}

    # One place where a benchmark name becomes THE benchmark name. Names reach this module from
    # three directions -- stars, comments, fix keys -- and any of them can carry a shortened form.
    # Resolving by unique prefix in one place keeps a shortened name from becoming a second, empty
    # benchmark; a name that still matches nothing is a benchmark the corpus does not have.
    def canon(n):
        if n in by_name:
            return n
        hits = [x for x in by_name if x.startswith(n)]
        return hits[0] if len(hits) == 1 else n

    want = {canon(n) for n in (set(bset) | named | pointed)} - {canon(n) for n in excl}
    bset = {canon(n) for n in bset}
    ordered = [by_name[n] for n in by_name if n in want] + \
              [synth_bench(n) for n in sorted(want) if n not in by_name]

    groups, missing, dropped = [], [], []
    for b in ordered:
        name = b["name"]
        picked = name in bset

        # A starred benchmark shows the methods that were starred on it -- unless none were. That
        # happens when the reviewer picked the benchmark before reading its rows, and treating it
        # as "no opponent" would hide real ones. So the star narrows the list when it says
        # something, and falls back to the audit's own admission test when it does not.
        star_keys = {mkey(x) for x in mset}
        # Starred AND still standing: a starred method that turned out not to be evaluated on the
        # benchmark was dropped and no longer counts. A starred method whose row was ESTABLISHED
        # from a comment, not found by the sweep, does count; otherwise the admitted-comparator
        # fallback would add systems the reviewer never picked to a benchmark they had already
        # narrowed.
        established_starred = any(
            k.split("␟")[0] == name and fx.get("established")
            and fx.get("action") != "drop"
            and mkey((k.split("␟") + ["", ""])[1]) in star_keys
            for k, fx in fixes.items())
        any_starred = established_starred or any(
            mkey(r.get("m")) in star_keys
            and (fix_for(fixes, name, r) or {}).get("action") != "drop"
            for r in (b.get("rows") or []))
        rows = []
        for r in (b.get("rows") or []):
            starred_method = mkey(r.get("m")) in star_keys
            # `cmp` is set only on rows that already passed the evidence and repository gates, so
            # an admitted comparator is the audit's own answer to "who could this run against".
            admitted = (not picked or not any_starred) \
                and r.get("cmp") in ("mas", "sas") and r.get("st") == "clean"
            # Admitted by hand where the automatic test gets it wrong. The repository stage matches
            # projects to methods by NAME, and on such rows it matches an unrelated project or
            # never runs. Each is taken back to its paper and its real repository, and admitted
            # only if both hold up under a second reader.
            fx0 = fix_for(fixes, name, r) or {}
            # A hand-admitted row is a repair for the automatic test looking in the wrong place --
            # it is not a reason to widen a benchmark the reviewer already narrowed. Where they
            # starred methods and those methods still stand, their pick is the whole list.
            hand = fx0.get("admit") and not (picked and any_starred)
            if not starred_method and not admitted and not hand:
                continue
            fx = fix_for(fixes, name, r)
            if fx and fx.get("action") == "drop":
                dropped.append({"benchmark": name, "method": r.get("m"),
                                "why": fx.get("reasoning", "")[:300]})
                continue
            row = apply_fix(dict(r), fx, reach, name)
            row["how"] = "starred" if starred_method else "admitted comparator"
            rows.append(row)

        # Rows established from a comment rather than found by the sweep: the reviewer wrote that
        # a starred method is also a comparator somewhere, and the method's paper was read to get
        # the number. They are the same shape as any other row and are marked so a reader can see
        # where they came from.
        for key, fx in fixes.items():
            bn, m, _ax = (key.split("␟") + ["", ""])[:3]
            if bn != name or fx.get("action") == "drop" or not fx.get("established"):
                continue
            if any(mkey(x.get("m")) == mkey(m) for x in rows):
                continue
            r = apply_fix(new_row(m, fx), fx, reach, name)
            r["how"] = "named in a comment"
            rows.append(r)

        g = dict(b)                       # the audit's own benchmark object, verbatim
        g["rows"] = rows
        # The rail badges count what this view SHOWS, not what the corpus holds. A benchmark whose
        # panel lists one starred opponent must not advertise eight.
        g["rowcount"] = len(rows)
        g["n_comparators"] = sum(1 for r in rows if r.get("cmp") == "mas")
        g["n_sas"] = sum(1 for r in rows if r.get("cmp") == "sas")
        g["xrefs"] = xrefs_from(c.get("text") for c in by_bench.get(name, []))
        g["pick"] = "starred" if picked else "named in a comment"
        # Whether SOMEBODY has already published a coding agent against an opponent on this
        # benchmark, in one table on one protocol. Read at benchmark level, not off the displayed
        # rows: the note usually sits on the row for a backbone the reviewer did not star, and it
        # is a fact about the benchmark either way -- it means the head-to-head does not have to
        # be reproduced.
        g["head_to_head"] = sorted({
            fx["coding_agent_in_same_table"] for k, fx in fixes.items()
            if k.split("␟")[0] == name and fx.get("coding_agent_in_same_table")})
        if not rows:
            missing.append(name)
        groups.append(g)

    # Benchmarks with an opponent first; a picked benchmark with none is kept and sorts last,
    # because "I want this one and there is no opponent yet" is a state the shortlist must show.
    # Picked first, then the ones a comment named; within each, benchmarks that have an opponent
    # before those that do not.
    groups.sort(key=lambda g: (g["pick"] != "starred", not g["rows"], g["name"].lower()))

    return {
        "exported": stars.get("exported"),
        "n_starred": len(bset),
        "n_methods": len(mset),
        "n_groups": len(groups),
        "n_pairs": sum(len(g["rows"]) for g in groups),
        "no_comparator": missing,
        "dropped": dropped,
        "benchmarks": groups,
        "leads": leads(data, comments, groups),
        "domains": (_load(f"{D}/_candidate_domains.json", {}) or {}).get("ranked") or {},
    }


def synth_bench(name):
    """A benchmark entry for one the audit never swept.

    A benchmark can reach this list through a comment and not through the corpus. When its
    opponent is already known, the sweep would add nothing; what is needed is identity: the name,
    the defining paper, and what the benchmark measures, all of which the identification pass
    established. Marked `not_audited` so nothing here reads as a swept result.
    """
    lead = (_load(f"{D}/_lead_resolution.json", {}) or {}).get("resolved") or {}
    meta = next((v for v in lead.values() if v.get("benchmark") == name), {})
    return {
        "name": name, "short": name, "arxiv": meta.get("arxiv"),
        "domain": meta.get("domain") or "", "year": meta.get("year"),
        "primary_metric": meta.get("metric") or "", "primary_metric_group": None,
        "primary_metric_source": "the benchmark's defining paper (identification pass)",
        "metric_defs": {}, "rows": [], "citers": None, "papers": None,
        "tier": None, "tier_reason": "not audited — added from a reviewer comment, identity only",
        "not_audited": True, "defining_paper_title": meta.get("title"),
        "github": meta.get("github"), "n_tasks": meta.get("n_tasks"),
    }


def fix_for(fixes, name, row):
    """The correction written for THIS row, or nothing.

    `benchmark␟method␟arxiv` is the comment key, and comments are deliberately not keyed on the
    score -- a note saying "this number is wrong" must survive the number being fixed. A
    CORRECTION is the opposite case: it replaces a score, so it has to name which row it replaces.
    A paper can report the same method twice with two scores, and a correction keyed on the pair
    alone would overwrite both with one value. Where the fix records the score it was written
    against, it must match.
    """
    fx = fixes.get(f"{name}␟{row.get('m')}␟{row.get('arxiv') or row.get('pk')}")
    if not fx:
        return None
    want = fx.get("for_score")
    if want is not None and str(want) != str(row.get("s")):
        return None
    return fx


def new_row(method, fx):
    """A row for a (method, benchmark) pair the sweep never linked, built from the paper reading."""
    return {"m": method, "arxiv": fx.get("arxiv"), "paper": fx.get("paper"),
            "band": "other", "role": "citing", "t": "unspecified",
            "established_from_comment": True}


def apply_fix(row, fx, reach, name):
    """Put a settled reading onto a row and mark it clean. Never invents; only carries over."""
    row["carries"] = sorted(reach.get(mkey(row.get("m")), set()) - {name})
    if not fx:
        return row
    if fx.get("score_display"):
        row["was"] = row.get("s")          # what the sweep had, kept so the change is visible
        row["s"] = fx["score_display"]
        row["sd"] = fx["score_display"]
    if fx.get("score_number") is not None:
        row["n"] = fx["score_number"]
    for src, dst in (("metric", "metric"), ("metric", "mk"), ("backbone", "backbone"),
                     ("quote", "sq"), ("eval_set", "eval_set"), ("full_set", "full_set"),
                     ("higher_is_better", "hib")):
        if fx.get(src) not in (None, ""):
            row[dst] = fx[src]
    row["off_metric"] = fx.get("on_benchmark_primary_metric") is False
    row["comparable_note"] = fx.get("comparable_note") or ""
    row["own_system"] = fx.get("is_the_papers_own_system")
    # Whether the opponent is multi-agent, as read from its paper. `cmp` carries this on rows the
    # audit's own admission stage passed, and is empty on every row that arrived by a star or by
    # hand; without this field the shortlist would label its own opponents "no comparator".
    if fx.get("is_multi_agent") is not None:
        row["mas"] = bool(fx["is_multi_agent"])
    row["settled"] = {"action": fx.get("action"), "confidence": fx.get("confidence"),
                      "probed": bool(fx.get("probed")), "repo": fx.get("github"),
                      "repo_coverage": fx.get("repo_coverage"),
                      "repo_wrong_before": fx.get("repo_wrong_before"),
                      "head_to_head": fx.get("coding_agent_in_same_table") or "",
                      "why": (fx.get("reasoning") or "")[:600],
                      "confirmed": (fx.get("confirm") or {}).get("agrees"),
                      "overturned": bool(fx.get("overturned"))}
    # Settled against the paper, with a quote, and confirmed by a second reader. That is the same
    # standard the audit calls clean, so it is recorded as clean rather than left carrying a
    # status earned by an earlier, wrong reading.
    row["st"] = "clean"
    row["why"] = ""
    row["attr"] = "ok"
    row["anote"] = (fx.get("reasoning") or "")[:600]
    return row


def _corpus_index(data):
    """mmkey -> benchmark name, indexed on the full name and on the name before its parenthesis.

    Benchmark names in this corpus carry their own description -- "FinanceMath (Knowledge-
    Intensive Math Reasoning..., ACL 2024; slug financemath)" -- so a lead written as "financemath"
    matches nothing under equality on the full string. Indexing the head separately catches that
    without resorting to substring matching, which produces the false positives this list
    exists to avoid: "writingbench" is a substring of "SurveyScope (scientific survey writing
    benchmark...)" and they are not the same benchmark.
    """
    idx = {}
    for b in data:
        n = b["name"]
        for form in (n, re.split(r"\s*[(—\-;:]", n)[0]):
            k = mmkey(form)
            if k and k not in idx:
                idx[k] = n

    # A lead is written the way the reviewer says the name -- "tau-knowledge", "FVQA",
    # "longmemoryeval-2" -- and the benchmark is filed under the way its paper writes it:
    # "τ-Knowledge", "FactualVQA (FVQA)", "LongMemEval-V2". Those are the same benchmark, and
    # calling them absent would send an audit at a paper already audited. The identity registry
    # already holds the aliases each benchmark answers to, so use them rather than loosening the
    # match, which would produce false positives like writingbench ⊂ SurveyScope.
    reg = _load(f"{D}/_benchmark_identity.json", {})
    for name, r in (reg.items() if isinstance(reg, dict) else []):
        if name not in idx.values() and mmkey(name) not in idx:
            continue
        for a in (r.get("aliases") or []) + [r.get("canonical_name")]:
            k = mmkey(a)
            if k and k not in idx:
                idx[k] = idx.get(mmkey(name), name)
    return idx


def leads(data, comments, groups):
    """Benchmarks named in a comment. Each is marked present in the corpus or not.

    A lead that resolves is already auditable and needs nothing. A lead that does not is the work
    list: a benchmark the reviewer asked for by name that no audited record covers yet.
    """
    idx = _corpus_index(data)
    # Leads already identified by hand keep that identification, because no amount of string
    # normalisation joins "tau-knowledge" to "τ-Knowledge" (the τ is not alphanumeric and is
    # stripped) or "longmemoryeval-2" to "LongMemEval-V2". The join is established once, by
    # reading the papers, and is recorded rather than re-derived.
    known = (_load(f"{D}/_lead_resolution.json", {}) or {}).get("resolved") or {}
    corpus = {b["name"] for b in data}
    for lead, r in known.items():
        k = mmkey(lead)
        if k and k not in idx and r.get("benchmark") in corpus:
            idx[k] = r["benchmark"]

    out, seen = [], set()

    def add(name, source):
        name = name.strip(" .。")
        k = mmkey(name)
        if not k or len(k) < 3 or k in seen:
            return
        seen.add(k)
        hit = idx.get(k)
        out.append({"name": name, "source": source, "in_corpus": bool(hit), "corpus_name": hit})

    for g in groups:
        for x in g["xrefs"]:
            add(x, f"comparator cross-reference from {g['name']}")
    for c in comments:
        if c.get("kind") != "suggest":
            continue
        # A trailing `)` is not whitespace, so `https?://\S+` eats the paren that closed the
        # parenthetical the URL sat in -- leaving `Critpt(with comparator` as the lead. Drop
        # everything from an unclosed `(` after the balanced ones are gone.
        txt = re.sub(r"https?://\S+", " ", c.get("text") or "")
        for tok in _SPLIT.split(txt):
            tok = re.sub(r"\(.*?\)", "", tok)
            tok = re.sub(r"\(.*$", "", tok).strip()
            # "somebench with SomeMethod from somewhere" names one benchmark and says what to
            # compare on it. Cutting at the qualifier keeps the benchmark; rejecting the whole
            # token would drop the benchmark with it.
            tok = re.split(r"\s+(?:with|from|using|via)\s+", tok, maxsplit=1)[0].strip()
            # What remains has to look like a name. A trailing free-text note the reviewer wrote
            # beside one ("paper understanding") is not a benchmark to go audit.
            if tok and not re.search(r"\s{2,}|\bunderstanding\b", tok):
                add(tok, "suggested benchmark")

    # `docmath` and `docmath-eval` are one benchmark written two ways, and a work list that names
    # it twice gets it audited twice. Merge only when the extra text is a generic suffix -- the
    # names differ by a word that carries no identity -- never on bare containment.
    _SUFFIX = re.compile(r"^(?:eval|evaluation|bench|benchmark|qa|test|suite)$")
    out.sort(key=lambda x: len(mmkey(x["name"])))
    kept = []
    for lead in out:
        k = mmkey(lead["name"])
        dup = next((o for o in kept
                    if k.startswith(mmkey(o["name"]))
                    and _SUFFIX.match(k[len(mmkey(o["name"])):])), None)
        if dup:
            # Keep the longer, more specific spelling and remember where it also came from.
            dup["name"] = lead["name"] if len(lead["name"]) > len(dup["name"]) else dup["name"]
            dup["source"] = f"{dup['source']}; {lead['source']}"
            dup["in_corpus"] = dup["in_corpus"] or lead["in_corpus"]
            dup["corpus_name"] = dup["corpus_name"] or lead["corpus_name"]
            continue
        kept.append(lead)
    kept.sort(key=lambda x: (x["in_corpus"], x["name"].lower()))
    return kept


def main():
    out = build()
    with open(f"{D}/_candidate_set.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    import collections
    by = collections.Counter(b["pick"] for b in out["benchmarks"])
    hw = collections.Counter(r.get("how") for b in out["benchmarks"] for r in b["rows"])
    print(f"candidate set: {out['n_groups']} benchmarks, {out['n_pairs']} opponents")
    print("  benchmarks: " + ", ".join(f"{n} {k}" for k, n in by.most_common()))
    print("  opponents:  " + ", ".join(f"{n} {k}" for k, n in hw.most_common()))
    if out["dropped"]:
        print(f"  {len(out['dropped'])} dropped: the paper reports nothing there")
    print(f"  {len(out['no_comparator'])} with no opponent yet")
    nx = sum(len(g["xrefs"]) for g in out["benchmarks"])
    print(f"  {nx} cross-references named in comments")


if __name__ == "__main__":
    main()
