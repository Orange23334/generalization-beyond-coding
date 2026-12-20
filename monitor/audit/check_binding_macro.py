#!/usr/bin/env python3
r"""Bindings that rest on a macro, expanded to see which benchmark the macro actually names.

A binding can be marked verified on a sentence such as

    We evaluate \MYBENCH~ on nine frontier backbone models, ...

where `\MYBENCH` is the citing paper's OWN benchmark and the number is from that benchmark's
table. The binding judge sees a sentence that mentions *a* benchmark and accepts it; the macro
names nothing until it is expanded, so it can be read as naming anything.

So: for every verified binding whose quote does NOT name the benchmark in plain text, expand the
macros using the paper's own `\newcommand` (the same lookup `resolve_method_macros.py` does for
method names) and ask again. Three outcomes:

  the macro expands to THIS benchmark        the binding was right, the name was just written
                                             as a macro. Nothing changes.
  the macro expands to a DIFFERENT benchmark the row belongs to that one, not this one. Withdrawn.
  no definition, or it expands to nothing    the binding rests on a token that names nothing.
                                             Withdrawn as unproven, not as wrong.

Withdrawn means `benchmark_binding_verified: False` with the reason and the expansion recorded —
the row stays, and `status()` moves it to unverified where the page now folds it.

    python check_binding_macro.py            # dry run
    python check_binding_macro.py --apply
"""
import collections, glob, json, os, re, sys
import config

D = config.D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
VERSION = "bindmac1"

from resolve_method_macros import definitions, expand, clean   # noqa: E402

# Macros that format rather than name. A binding cannot rest on `\textbf`, and treating one as a
# candidate benchmark name gives false positives.
FORMAT = set("""textbf textit texttt textsc emph text mathrm mathbf mathit citep citet cite caption
 captionof label ref cref autoref begin end toprule midrule bottomrule cmidrule hline multicolumn
 multirow quad qquad dagger ddagger ast star footnote url href includegraphics small footnotesize
 scriptsize large Large huge centering item section subsection paragraph underline bf it rm tt sc
 hspace vspace newline linewidth textwidth columnwidth cellcolor rowcolor textcolor colorbox
 colorbox best worst uline bm mathcal mathbb mathsf resizebox scalebox arraystretch tabcolsep
 textasciicircum textasciitilde textbackslash checkmark xmark cmark ding phantom relax noindent
 makecell thead adjustbox tnote textsuperscript textsubscript num percent SI si""".split())

MAC = re.compile(r'\\([A-Za-z@]{2,})')


def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s or "").lower())


def quotes_of(r):
    """The binding sentences, SEPARATELY.

    Joining them and asking whether the benchmark's name appears anywhere in the join is wrong:
    with `We evaluate \\MYBENCH on nine frontier backbone models`, a sentence about one
    configuration and the table line, not one sentence may name the benchmark while the
    concatenation contains enough of its letters for a squashed substring test to fire. A binding
    needs ONE sentence that names the benchmark, not a bag of sentences that collectively contain
    its characters.
    """
    ev = r.get("benchmark_binding_evidence")
    if isinstance(ev, list):
        return [str(x.get("quote") or "") for x in ev if isinstance(x, dict) and x.get("quote")]
    one = str(ev or r.get("benchmark_binding_quote") or "")
    return [one] if one else []


def main():
    apply = "--apply" in sys.argv
    stat, files, shown, cache = collections.Counter(), {}, [], {}
    # every benchmark name in the corpus, so an expansion can be recognised as SOMEONE ELSE'S
    allnames = {}
    for f in glob.glob(f"{D}/_v3_audit/*.json"):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        for a in [d.get("benchmark")] + list(d.get("aliases") or []):
            if a and len(norm(a)) >= 5:
                allnames.setdefault(norm(a), d.get("benchmark"))

    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        mine = [norm(a) for a in [d.get("benchmark", "")] + list(d.get("aliases") or [])
                if a and len(norm(a)) >= 4]
        touched = False
        for r in d.get("leaderboard") or []:
            if r.get("benchmark_binding_verified") is not True:
                continue
            qs = quotes_of(r)
            if not qs:
                continue
            stat["verified bindings with a quote"] += 1
            # One sentence has to carry it, on a WORD boundary -- `norm()` squashes everything to
            # letters, so `simpleqa` matches inside `...simpleqa...` but also inside any run of
            # text that happens to contain those letters in order once punctuation is gone.
            if any(a in norm(qq) for qq in qs for a in mine):
                continue                      # a sentence names this benchmark outright
            q = " ".join(qs)
            stat["  the quote never names this benchmark"] += 1
            cand = [m for m in dict.fromkeys(MAC.findall(q)) if m not in FORMAT]
            if not cand:
                stat["    and holds no candidate name at all"] += 1
                continue
            aid = r.get("arxiv")
            if aid not in cache:
                cache[aid] = definitions(aid)
            defs = cache[aid]
            exps = {m: clean(expand("\\" + m, defs)) for m in cand}
            exps = {m: v for m, v in exps.items() if v and v != "\\" + m and len(v) > 2}
            if not exps:
                stat["    macro has no definition in the paper; binding unproven"] += 1
                # Built outside the f-string: a backslash inside an f-string expression needs Python 3.12.
                macs = ', '.join('\\\\' + m for m in cand[:3])
                why = (f"the binding rests on {macs}, which the "
                       f"paper never defines — the quote names no benchmark")
                other = None
            else:
                hit = [v for v in exps.values() if any(a in norm(v) for a in mine)]
                if hit:
                    stat["    the macro expands to THIS benchmark; binding stands"] += 1
                    continue
                other = next((allnames[norm(v)] for v in exps.values() if norm(v) in allnames), None)
                if other:
                    stat["    the macro expands to a DIFFERENT benchmark"] += 1
                    why = (f"the binding rests on a macro the paper defines as "
                           f"{list(exps.values())[0]!r} — that is {other!r}, not this benchmark")
                else:
                    stat["    the macro expands to something that is not this benchmark"] += 1
                    why = (f"the binding rests on a macro the paper defines as "
                           f"{', '.join(repr(v) for v in list(exps.values())[:2])}, which does not "
                           f"name this benchmark")
            r["benchmark_binding_verified_was"] = True
            r["benchmark_binding_verified"] = False
            r["benchmark_binding_note"] = why
            r["binding_macro_check"] = {"macros": cand[:4], "expansions": exps,
                                        "belongs_to": other, "version": VERSION}
            stat["WITHDRAWN"] += 1
            if len(shown) < 14:
                shown.append((d.get("benchmark", "")[:24], str(r.get("method"))[:20],
                              str(r.get("score"))[:9], str(list(exps.values())[:1])[:26],
                              str(other or "")[:24]))
            touched = True
        if touched:
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:58} {v}")
    print()
    for b, m, s, e, o in shown:
        print(f"   {b:26}{m:22}{s:>10}   macro={e:28}{o}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["binding_macro_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
