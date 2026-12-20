#!/usr/bin/env python3
"""Expand LaTeX macros in extracted method names.

Why. The LaTeX source preserves table structure, which is what keeps the method-to-number
association. It also brings a failure the PDF channel does not have: papers name their own
system through a macro (`\\newcommand{\\ours}{MDAgents}`) and write `\\ours` everywhere in the
prose and tables, so the extractor reads `\\ours` as the method name.

A method whose name is `\\ours` is unusable twice over: it cannot be named in a paper, and
it cannot be looked up to check whether its code exists.

This is mechanical, not a judgement: the definition sits in the same source file we already
fetched, so the expansion is a lookup, never a guess. If the macro is not defined in the
source, the name stays as it was and is flagged - inventing a plausible system name would be
exactly the fabrication the evidence gates exist to prevent.
"""
import re

# \newcommand{\x}{...} / \newcommand*{\x}[1]{...} / \def\x{...} / \renewcommand
_DEF = re.compile(
    r'\\(?:re)?newcommand\*?\s*\{?\s*\\([A-Za-z@]+)\s*\}?\s*(?:\[\d+\])?\s*(?:\[[^\]]*\])?\s*\{'
    r'|\\def\s*\\([A-Za-z@]+)\s*\{')

_STRIP = re.compile(r'\\(?:text(?:bf|it|sc|tt|rm|sf)|mathrm|mathbf|mathit|emph|texttt|textsc)\s*\{')

# A macro whose argument is a bare number is formatting, and the number is the content. Papers
# define their own: a results table may write `\besttf{\bestoverall{55.82}}` for "best in column,
# best overall", so that the row carries no number a reader of the source can see. `_STRIP` above
# knows the standard wrappers; it cannot know `\besttf`, and there is no list of the ones papers
# invent.
#
# The test is the argument, not the name: unwrap only when what is inside is exactly a number. That
# leaves `\textbf{Voting}` alone (not a number) and `\cite{gpt4}` alone, and needs no vocabulary.
_NUMBERISH = re.compile(r'^\s*[-+]?\d+(?:\.\d+)?\s*\\?%?\s*$')
_INNERMOST = re.compile(r'\\([A-Za-z@]+)\s*\{([^{}]*)\}')
# Structural macros whose FIRST argument is a number that is not a score: a column span, a row
# count, a length. Unwrapping these would put a table's geometry into the text as data.
_STRUCTURAL = {'multicolumn', 'multirow', 'cline', 'cmidrule', 'vspace', 'hspace', 'setlength',
               'arraystretch', 'includegraphics', 'label', 'ref', 'cite', 'citep', 'citet',
               'footnote', 'url', 'href', 'input', 'include', 'addtolength', 'scalebox'}


def unwrap_number_macros(text, rounds=8):
    r"""`\besttf{\bestoverall{55.82}}` is 55.82.

    Works innermost-first: each round rewrites only `\name{X}` where X holds no braces of its own,
    so a nest collapses one layer per round and no balanced-group parsing is needed. Eight rounds
    is far past the deepest nesting seen (three).
    """
    if not text or '\\' not in text:
        return text

    def rep(m):
        if m.group(1).lower() in _STRUCTURAL:
            return m.group(0)
        return m.group(2) if _NUMBERISH.match(m.group(2)) else m.group(0)

    for _ in range(rounds):
        new = _INNERMOST.sub(rep, text)
        if new == text:
            break
        text = new
    return text


def _balanced(s, i):
    """Read the {...} group starting at index i (which points just past the opening brace)."""
    depth, start = 1, i
    while i < len(s) and depth:
        c = s[i]
        if c == '\\':
            i += 2; continue
        if c == '{': depth += 1
        elif c == '}': depth -= 1
        i += 1
    return s[start:i - 1], i


def macro_map(src, max_depth=4):
    """Build {macro_name: expansion} from a LaTeX source, resolving nested macros."""
    if not src:
        return {}
    out = {}
    for m in _DEF.finditer(src):
        name = m.group(1) or m.group(2)
        body, _ = _balanced(src, m.end())
        if name and body and len(body) < 200:
            out.setdefault(name, body.strip())
    # a macro may be defined in terms of another (\newcommand{\ours}{\sysname})
    for _ in range(max_depth):
        changed = False
        for k, v in list(out.items()):
            nv = re.sub(r'\\([A-Za-z@]+)(?:\{\})?',
                        lambda mm: out.get(mm.group(1), mm.group(0)), v)
            if nv != v:
                out[k] = nv; changed = True
        if not changed:
            break
    return {k: _clean(v) for k, v in out.items()}


def _clean(s):
    """Drop formatting wrappers so \\textsc{MDAgents} becomes MDAgents."""
    prev = None
    while prev != s:
        prev = s
        m = _STRIP.search(s)
        if m:
            inner, end = _balanced(s, m.end())
            s = s[:m.start()] + inner + s[end:]
    s = s.replace('\\xspace', '').replace('~', ' ').replace('\\ ', ' ')
    s = re.sub(r'\\[A-Za-z@]+', '', s)
    return re.sub(r'\s+', ' ', s).replace('{', '').replace('}', '').strip()


_IS_MACRO = re.compile(r'^\\([A-Za-z@]+)\s*(?:\{\s*\})?$')

def looks_like_macro(name):
    """Mechanical: is this method name an unexpanded macro rather than a system name?"""
    return bool(name) and bool(_IS_MACRO.match(name.strip()))


def expand_name(name, src_or_map):
    """Return (expanded_name, how). `how` is 'expanded', 'unresolved', or 'not_a_macro'.

    Only a definition found in this paper's own source can rename a method. Nothing is
    inferred: an undefined macro comes back unchanged as 'unresolved' so it can be flagged
    rather than silently replaced by a guess.
    """
    if not looks_like_macro(name):
        return name, 'not_a_macro'
    mm = src_or_map if isinstance(src_or_map, dict) else macro_map(src_or_map)
    key = _IS_MACRO.match(name.strip()).group(1)
    val = mm.get(key)
    if val and len(val) > 1 and not val.startswith('\\'):
        return val, 'expanded'
    return name, 'unresolved'


if __name__ == "__main__":
    import sys, json, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from fulltext_lib import fulltext
    for ax, nm in [a.split(':', 1) for a in sys.argv[1:]]:
        exp, how = expand_name(nm, fulltext(ax) or "")
        print(f"{ax}  {nm!r} -> {exp!r}  ({how})")
