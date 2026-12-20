#!/usr/bin/env python3
r"""Method names that are LaTeX macros, expanded using the paper's own definitions.

A method cell can read `\textit{\ours}`, `\systemname{}`, `\MyModel`, `\newmodel{}-Thinking`. The
extractor reads the table cell verbatim and the cell holds a macro, so the name on the page is not
a name -- it cannot be looked up, cited, or matched against a repository, and the row stays
`unverified` for exactly this reason.

The expansion is not a guess. A paper that writes `\ours` in its table also writes
`\newcommand{\ours}{EvoMAS}` in its preamble, and the preamble is in the same source file the
score quotes were read out of. So this is a lookup in the paper's own definitions, mechanical the
way the F1 identity is mechanical: either the definition is there or the row is left alone.

Two things it deliberately does NOT do:

  * guess. `\method` with no `\newcommand` for it stays `\method`. A plausible-looking name
    invented here would be indistinguishable, downstream, from one the paper actually wrote.
  * promote. A row whose name becomes real does not thereby become `clean` -- the name was one of
    three checks and the other two still have to pass on their own. `verify_attribution.py`
    re-reads it in the ordinary way.

    python resolve_method_macros.py            # dry run, prints what would change
    python resolve_method_macros.py --apply
"""
import collections, glob, json, os, re, sys
import config

D = config.D
FT = f"{D}/_p2_fulltext"
VERSION = "mac1"

# `\newcommand{\x}{...}`, `\newcommand*{\x}[1]{...}`, `\def\x{...}`, `\newcommand\x{...}`.
_DEF = re.compile(r'\\(?:re)?newcommand\*?\s*\{?\\([A-Za-z@]+)\}?\s*(?:\[(\d+)\])?\s*(?:\[([^\]]*)\])?\s*(?=\{)'
                  r'|\\def\s*\\([A-Za-z@]+)\s*(?=\{)')

# Formatting wrappers, which are LaTeX's own and will never have a `\newcommand` in the paper.
# Dropping the wrapper and keeping the argument is what a reader of the rendered PDF sees:
# `\textit{\ours}` reads as whatever `\ours` is, in italics, and the italics are not part of the
# name. Without this, every wrapped macro stays half-expanded.
_WRAP = ("textit", "textbf", "texttt", "textsc", "textrm", "textsf", "emph", "text", "mathrm",
         "mathbf", "mathit", "mathsf", "mathtt", "bm", "rm", "bf", "it", "sc", "tt", "small",
         "footnotesize", "scriptsize", "large", "Large", "underline", "uppercase", "MakeUppercase",
         "textnormal", "normalfont", "mbox", "hbox", "ensuremath")
_WRAP_RE = re.compile(r'\\(?:' + "|".join(_WRAP) + r')\s*(?=\{)')

_LEFTOVER = re.compile(r'\\[A-Za-z@]+')
_BAD = re.compile(r'\\(?:cite|ref|label|footnote|caption|includegraphics|url|href)')


def _brace(s, i):
    """The span of the `{...}` group starting at `s[i] == '{'`; None if it does not close."""
    if i >= len(s) or s[i] != "{":
        return None
    depth = 0
    for j in range(i, min(i + 4000, len(s))):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return None


def definitions(arxiv):
    """Every `\\newcommand`/`\\def` the paper makes, name -> body."""
    p = f"{FT}/{arxiv}.txt"
    if not arxiv or not os.path.exists(p):
        return {}
    try:
        txt = open(p, errors="ignore").read(600_000)
    except Exception:
        return {}
    # A commented-out `% \newcommand{\ours}{OldName}` is not a definition; with first-match-wins it
    # would hand the expansion a name the paper had deliberately replaced. LaTeX comments run to
    # end of line and `\%` is an escaped percent, not a comment.
    txt = re.sub(r'(?m)(?<!\\)%.*$', "", txt)
    out = {}
    for m in _DEF.finditer(txt):
        name = m.group(1) or m.group(4)
        arity = int(m.group(2) or 0)
        default = m.group(3)
        got = _brace(txt, m.end())
        if not got or name in out:
            continue
        body = got[0].strip()
        # A body that is itself a citation or a figure is a definition of something other than a
        # name. Anything long is prose.
        if _BAD.search(body) or len(body) >= 120:
            continue
        if arity == 0 and "#" not in body:
            out[name] = ("plain", body, None)
        elif arity == 1 and "#2" not in body:
            # `\newcommand{\dprk}[1]{DPR@#1}` makes `\dprk{1}` mean `DPR@1`, and
            # `\newcommand{\method}[1][IESearcher]{\textsc{#1}}` makes a bare `\method{}` mean
            # `IESearcher`. Substituting one argument is what LaTeX does with it, not a guess.
            out[name] = ("arg1", body, default)
    return out


_CALL = re.compile(r'\\([A-Za-z@]+)')


def expand(name, defs, rounds=5):
    """The name with wrappers dropped and macros substituted, as far as it will go."""
    s = str(name)
    for _ in range(rounds):
        before = s
        s = _WRAP_RE.sub("", s)
        out, i = [], 0
        while True:
            m = _CALL.search(s, i)
            if not m:
                out.append(s[i:]); break
            out.append(s[i:m.start()])
            d = defs.get(m.group(1))
            j = m.end()
            if d is None:
                out.append(m.group(0)); i = j; continue
            kind, body, default = d
            arg = None
            grp = _brace(s, j) if j < len(s) and s[j] == "{" else None
            if grp is not None:
                arg, j = grp[0], grp[1]
            if kind == "arg1":
                # A bare `\method` or `\method{}` takes the declared default; without one there
                # is nothing to substitute and the macro is left as written.
                a = arg if arg else default
                if a is None:
                    out.append(m.group(0)); i = m.end(); continue
                body = body.replace("#1", a)
            out.append(body)
            i = j
        s = "".join(out)
        if s == before:
            break
    return s


# Spacing and citation macros carry no name. `\xspace` is the one that matters: papers end a
# name macro with it (`\newcommand{\rr}{ReasonRR\xspace}`), so a correctly expanded name would
# come out as `ReasonRR\xspace` and read as still-unresolved everywhere a leftover backslash is
# the test.
_NOOP = re.compile(r'\\xspace\b|\\@|\\!|\\/|\\(?:cite[a-z]*|ref|label)\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}')


def clean(s):
    s = _NOOP.sub("", s)
    s = re.sub(r'\$|\{|\}|\\,|\\;|\\ |~', lambda m: " " if m.group() in ("~", "\\ ") else "", s)
    return re.sub(r'\s+', " ", s).strip()


def main():
    apply = "--apply" in sys.argv
    stat, changes, files, cache = collections.Counter(), [], {}, {}
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        for r in d.get("leaderboard") or []:
            m = str(r.get("method") or "")
            if not _LEFTOVER.search(m):
                continue
            stat["rows whose name holds a macro"] += 1
            aid = r.get("arxiv")
            if aid not in cache:
                cache[aid] = definitions(aid)
            got = clean(expand(m, cache[aid]))
            if _LEFTOVER.search(got):
                stat["no definition in the paper; left alone"] += 1
                continue
            if not got or len(got) < 2 or not re.search(r'[A-Za-z0-9]', got):
                # `\ours` defined as `{}`, as pure formatting, or as `...` -- one paper defines
                # `\modelname` as an ellipsis it fills in per section. An empty or punctuation-only
                # name is worse than a macro: the macro at least says which one failed.
                stat["expanded to nothing usable; left alone"] += 1
                continue
            if got == m:
                continue
            r["method_macro_was"] = m
            r["method"] = got
            # The name was the reason this row could not be looked up. Withdrawing that reason is
            # this stage's business; deciding the row is now verified is not.
            if r.get("method_name_is_real_system") is False:
                r["method_name_is_real_system"] = None
                r["method_name_note"] = (
                    f"the table cell held the macro `{m}`; the paper defines it as `{got}`. "
                    f"The name is now lookupable and the check has not been re-run on it.")
                stat["   ...and it had been flagged 'name not lookupable'"] += 1
            stat["expanded from the paper's own definition"] += 1
            changes.append((d.get("benchmark", "")[:34], m, got))
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:52} {v}")
    print()
    for b, a, c in changes[:30]:
        print(f"    {b:34} {a[:32]:34} -> {c[:40]}")
    if len(changes) > 30:
        print(f"    ... and {len(changes)-30} more")

    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["method_macro_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
