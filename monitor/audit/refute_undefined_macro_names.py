#!/usr/bin/env python3
r"""Method names that are a LaTeX macro the paper never defines.

A method cell can hold macros such as `\nrr and \rr` for which the paper's source has no
`\newcommand`. The name shown is then a pair of backslash tokens. A reader cannot look it up, cite
it, or match it to a repository.

`resolve_method_macros.py` deliberately leaves these alone -- its business is expansion, and it
refuses to guess a name the paper does not state. That is right for expansion and wrong as an end
state for display: a row whose name is an undefined macro can still be `clean`, i.e. the audit
certifies a score for a method it cannot name. That is the same defect `refute_unnameable_rows.py`
refuses for empty cells and for `Ours`.

These rows are not one shape, and treating them as one would throw away real rows:

  the name IS the macro       `\method`, `\modelname`, `\qonly`, `\model`. Nothing is left when the
                              macro is removed. Refused -- it names no system.
  the macro is a SHORTHAND    `T5 Closed Book (\tfcb)`, `T5 Open Book 1 passage (\tob1)`,
                              `LoGU-DPO / \dpo`. The row names a real system and the macro is the
                              paper's internal label for it. Trimmed, not refused -- refusing these
                              would discard a perfectly nameable baseline over a parenthetical.

The split is decided by what survives removal, not by the macro's spelling. A remainder counts as a
name only if it holds at least three alphanumeric characters and a letter run of two or more, and
the `Ours` test is re-applied to it -- `\name{} (Ours)` trims to `(Ours)`, which names nothing
either and must not be rescued by the trim.

Nothing is deleted. A refused row keeps its number, its metric and its paper; it stops claiming to
be an attributable result. A trimmed row keeps everything and loses only the backslash token.

    python refute_undefined_macro_names.py            # dry run
    python refute_undefined_macro_names.py --apply
"""
import collections, glob, json, os, re, sys
import config

D = config.D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
VERSION = "undefmac1"

from resolve_method_macros import definitions, expand, clean   # noqa: E402
from refute_unnameable_rows import OURS                        # noqa: E402

MACRO = re.compile(r'\\[A-Za-z@]{2,}')

# Greek letters and math operators are not names and never had a `\newcommand` to find.
# `Search-R1-$\beta$-GRPO (ours)` is a real, lookupable name that happens to be typeset with one;
# stripping it would produce `Search-R1-$ $-GRPO`. A row whose only macros are these is not this
# stage's business at all.
MATHSYM = set("""alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa
 lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega Gamma
 Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega times div pm mp cdot circ star ast leq geq
 neq approx sim simeq equiv propto to rightarrow leftarrow Rightarrow leftrightarrow infty partial
 nabla sum prod int forall exists in notin subset supset cup cap emptyset angle degree perp
 dagger ddagger dag ddag prime ell hat bar vec tilde dot overline mathcal mathbb
 textsuperscript textsubscript sharp flat natural""".split())

# Trimming is allowed ONLY where the macro is punctuationally an aside: inside `(...)`/`[...]`,
# or a trailing `/ \macro`. That restriction is the whole safety of this branch. `\method-Qwen-7B`
# is "our method on a Qwen-7B backbone"; hyphen-joined, the macro is a COMPONENT of the name, and
# dropping it yields `Qwen-7B` -- a row that now reads as the plain base model's result. That is
# not a cleanup, it is a change of whose result the row claims to be. Same for `\nrr and \rr`,
# which trims to the word `and`. Both are refused instead.
ASIDE = re.compile(r'\s*[\(\[]\s*\\[A-Za-z@]{2,}(?:\s*\{[^{}]*\})*\s*[\)\]]'
                   r'|\s*[/,;]\s*\\[A-Za-z@]{2,}(?:\s*\{[^{}]*\})*\s*$')
# Only whitespace and a dangling separator the removed aside was attached to. A blanket `\W` trim
# would eat the closing bracket of a BALANCED pair: `Dynamic LR (\oursnn) (Ours)` would come out
# as `Dynamic LR (Ours`, a name with an unclosed paren.
EDGE = re.compile(r'^[\s/,;|·+-]+|[\s/,;|·+-]+$')

# A remainder made only of connectives names nothing, however many letters it has.
STOP = {"and", "or", "with", "w", "wo", "vs", "the", "a", "an", "of", "in", "on", "for", "plus"}


def strip_asides(name):
    """`name` with bracketed / trailing macro asides removed, or None if a macro survives."""
    s = name
    for _ in range(4):
        s2 = ASIDE.sub("", s)
        if s2 == s:
            break
        s = s2
    # Tested BEFORE the edge trim, and that order is the whole test. `EDGE` strips non-word
    # characters, so it strips a LEADING BACKSLASH: run the other way round, `\method` becomes
    # `method`, no longer matches `MACRO`, and a name that was nothing but an undefined macro is
    # trimmed into a bare word that looks like a system.
    if MACRO.search(s):
        return None
    return EDGE.sub("", re.sub(r'\s{2,}', " ", s))


def names_something(s):
    """Whether what survived the strip can be looked up.

    Three alphanumerics is the floor and a two-letter run is required on top of it, so a remainder
    that is only a size or a seed -- `7B`, `(3)` -- does not pass as a name. A remainder of pure
    connectives is rejected on top of that.
    """
    if not s or len(re.findall(r'[A-Za-z0-9]', s)) < 3:
        return False
    if not re.search(r'[A-Za-z]{2}', s):
        return False
    if all(w.lower().strip(".") in STOP for w in re.findall(r'[A-Za-z]+', s)):
        return False
    return not OURS.match(s)


def main():
    apply = "--apply" in sys.argv
    stat, files, refused, trimmed, cache = collections.Counter(), {}, [], [], {}
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        touched = False
        for r in d.get("leaderboard") or []:
            # `paper_claim.claims_to_beat` is printed verbatim on the candidate's line as
            # `beats: ...`, so an unexpanded macro reaches the page there too. It is the paper's
            # own sentence, not a name we assert, so it is only expanded, never refused: where the
            # definition exists the reader gets the expanded name, and where it does not the
            # clause is dropped rather than shown as a backslash token.
            pc = r.get("paper_claim")
            if isinstance(pc, dict) and MACRO.search(str(pc.get("claims_to_beat") or "")):
                v = str(pc["claims_to_beat"])
                if not all(x in MATHSYM for x in MACRO.findall(v)):
                    aid = r.get("arxiv")
                    if aid not in cache:
                        cache[aid] = definitions(aid)
                    got = clean(expand(v, cache[aid]))
                    pc["claims_to_beat_was"] = v
                    if MACRO.search(got) or len(re.findall(r'[A-Za-z0-9]', got)) < 3:
                        pc["claims_to_beat"] = None
                        stat["claims_to_beat held an undefined macro -> clause dropped"] += 1
                    else:
                        pc["claims_to_beat"] = got
                        stat["claims_to_beat expanded from the paper's definitions"] += 1
                    touched = True

            m = str(r.get("method") or "")
            if not MACRO.search(m):
                continue
            stat["method name holds a backslash macro"] += 1
            if all(x in MATHSYM for x in MACRO.findall(m)):
                stat["  only Greek/math symbols; the name itself is fine"] += 1
                continue
            aid = r.get("arxiv")
            if aid not in cache:
                cache[aid] = definitions(aid)
            # The paper's own definition wins wherever there is one -- that is the other stage's
            # job and it must not be pre-empted here.
            if not MACRO.search(clean(expand(m, cache[aid]))):
                stat["  the paper defines it; left to resolve_method_macros"] += 1
                continue
            rest = strip_asides(m)
            if rest is not None and rest != m and names_something(rest):
                r["method_macro_trimmed_from"] = m
                r["method"] = rest
                r["undefined_macro_version"] = VERSION
                stat["  a shorthand beside a real name -> macro trimmed, row kept"] += 1
                if len(trimmed) < 12:
                    trimmed.append((d.get("benchmark", "")[:24], m[:30], rest[:26]))
            else:
                if r.get("method_name_is_real_system") is False:
                    stat["  the name IS the macro; already refused"] += 1
                    continue
                r["method_name_was"] = m
                r["method_name_is_real_system"] = False
                r["method_name_note"] = (
                    f"the table cell reads {m!r}, and the paper defines no `\\newcommand` for it. "
                    f"The macro is part of the name rather than an aside beside it, so there is no "
                    f"remainder that names a system a reader could look up, cite or match to a "
                    f"repository")
                r["undefined_macro_version"] = VERSION
                stat["  the name IS the macro -> refused"] += 1
                if len(refused) < 12:
                    refused.append((d.get("benchmark", "")[:24], m[:26], str(r.get("score"))[:9]))
            touched = True
        if touched:
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:60} {v}")
    print("\n  refused — the name is only an undefined macro:")
    for b, m, s in refused:
        print(f"    {b:26}{m:28}{s:>10}")
    print("\n  trimmed — a real name was there, the macro was the paper's shorthand:")
    for b, m, rest in trimmed:
        print(f"    {b:26}{m:32} -> {rest}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["undefined_macro_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
