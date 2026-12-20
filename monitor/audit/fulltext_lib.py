#!/usr/bin/env python3
"""Shared full-text acquisition for every audit stage.

Every stage gets a paper's text through this module, so all of them read the same text.

Channel order, used identically everywhere:
  1. arXiv LaTeX source  - \\begin{tabular} with & separators keeps method<->number association
  2. arXiv PDF (pypdf)   - text survives, table layout does not
  3. ar5iv HTML          - last resort; its LaTeX->HTML conversion fails often

Only valid text is cached (a failed fetch must never be cached). Each cache entry records which
channel produced it, so a stage can tell how much to trust table-shaped reasoning, and so caches
can later be upgraded in place.
"""
import os, re, io, json, html, tarfile, urllib.request
import config

# The data root is decided in config.py.
D = config.D
FT = f"{D}/_p2_fulltext"
META = f"{D}/_fulltext_source.json"
# Which LaTeX texts were assembled with the dead tail of every file cut (printed_part). A cached LaTeX text without
# an entry here was assembled before that cut and may carry text no reader of the paper ever saw.
ASSEMBLY = f"{D}/_fulltext_assembly.json"
ASSEMBLY_VERSION = "printed3"


def strip_preamble(src):
    """Drop the LaTeX preamble so a fixed-size window lands on prose, not on macro definitions.

    A LaTeX source opens with thousands of characters of \\usepackage, \\newcommand and formatting
    declarations before any content, so "the first N characters" of a source can hold almost none
    of the paper. A judge shown only that would answer about the truncation, not about the paper.
    """
    if not src:
        return src
    i = src.find("\\begin{document}")
    if i >= 0:
        return src[i + len("\\begin{document}"):]
    return src


def window_around(src, needle, width=6000):
    """The slice of text around a term, rather than the head of the file.

    Falls back to the post-preamble head when the term does not occur.
    """
    body = strip_preamble(src) or ""
    if not body:
        return ""
    if needle:
        key = re.sub(r'\s+', ' ', str(needle)).strip()[:40]
        if key:
            hits = [m.start() for m in re.finditer(re.escape(key), body, re.I)][:40]
            if hits:
                # Take the mention surrounded by the most prose, not the first one. The first
                # occurrence of a system name is usually its `\newcommand` definition, not a
                # description of it.
                def prose(i):
                    seg = body[max(0, i - 400): i + 400]
                    return sum(c.isalpha() or c == ' ' for c in seg) - 6 * seg.count('\\')
                i = max(hits, key=prose)
                return body[max(0, i - width // 3): i + width]
    return body[:width]
os.makedirs(FT, exist_ok=True)
_BAD = ("conversion to html had a fatal error", "no content available",
        "this document may be truncated", "untitled document")
UA = {"User-Agent": "Mozilla/5.0 (compatible; audit/3.0)"}

# Separates the appended bibliography from the body, so a stage can take one without the other.
BIB_MARK = "%%%__BIBLIOGRAPHY__%%%"


def split_bib(t):
    """(body, bibliography). The bib is appended by the LaTeX channel; absent for other channels."""
    if not t:
        return "", ""
    i = t.find(BIB_MARK)
    return (t, "") if i < 0 else (t[:i], t[i + len(BIB_MARK):])


def _http(url, timeout=90):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout)


def is_binary(t):
    """Does this look like bytes rather than a document?

    Checked positively, because a blocklist only catches failure modes already seen: raw PDF bytes
    pass the length floor and match none of the known error strings.
    """
    if not t:
        return False
    head = t[:4000]
    if head.lstrip()[:5] == '%PDF' or '\x00' in head:
        return True
    if head.count('obj <<') + head.count('endobj') >= 5:      # PDF object syntax
        return True
    if is_latex(t):
        # LaTeX markup is positive evidence that this is a document, and it legitimately dilutes
        # the letter ratio -- a tikz picture or a wide tabular is mostly braces, digits and
        # backslashes -- so the ratio test is not applied to it.
        return False
    sample = t[:5000]
    if sample and sum(c.isalpha() or c.isspace() for c in sample) / len(sample) < 0.55:
        return True                                           # prose is mostly letters and spaces
    return False


def is_landing_page(t):
    """Is this arXiv's abstract page rather than the paper?

    A fetch that lands on the HTML listing returns a few KB of page furniture -- the title banner,
    "Skip to main content", the download links -- which is long enough and clean enough to pass
    every other check. Requires the page markers AND the absence of LaTeX, so a genuinely short
    source is not thrown away.
    """
    if not t:
        return False
    head = t[:6000]
    markers = sum(m in head for m in ("Skip to main content", "Access Paper:", "View a PDF",
                                      "Bibliographic"))
    return markers >= 2 and not is_latex(t)


def usable(t):
    """Mechanical validity check - a fetch failure must never be treated as content."""
    if not t or len(t.strip()) < 1500:
        return False
    if is_binary(t) or is_landing_page(t):
        return False
    return not any(b in t[:4000].lower() for b in _BAD)


def is_latex(t):
    return bool(t) and ('\\begin{' in t[:6000] or '\\documentclass' in t[:6000]
                        or '\\section{' in t[:6000])


# Directories authors leave in the arXiv tarball: superseded drafts, not the paper.
_STALE_DIR = re.compile(r'(^|/)(old|older|olds|draft|drafts|backup|bak|deprecated|archive|'
                        r'previous|prev|unused|junk|v\d+|submission_old|neurips_old)(/|$)', re.I)


def _tex_order(name, content):
    """Rank .tex members so the live paper is read before anything superseded.

    `tarfile.getmembers()` returns archive order, which has nothing to do with document order,
    and the character budget is spent in whatever order the files are concatenated: a tarball
    that keeps old drafts in a sub-folder could fill the budget before the real main file starts.
    Sorting is mechanical; it decides reading order, never meaning.
    """
    stale = bool(_STALE_DIR.search(name))
    has_doc = '\\begin{document}' in content
    return (stale, not has_doc, name.count('/'), name.lower())


# Only what LaTeX typesets is the paper. Two kinds of source text never reach the page: whatever follows
# \end{document} in a file, and files the document never includes (a chart's data file that the main file does not
# include can hold numbers the printed paper never reports). Both cuts are made per file, before joining: afterwards a
# dead tail, an unused file and an included section are indistinguishable.
_END_DOC = re.compile(r'^[^%\n]*?\\end\{document\}', re.M)
_COMMENT = re.compile(r'(?m)(?<!\\)%.*$')


def _drop_untypeset(c):
    """Remove the two block forms LaTeX does not typeset: the comment package's \\begin{comment}...\\end{comment}, and
    \\iffalse ... \\fi (nested conditionals counted; an \\iffalse without its \\fi is left alone). Tokens inside a
    % comment are ignored; the % comments themselves stay, and the gates strip them."""
    c = re.sub(r'(?s)\\begin\{comment\}.*?\\end\{comment\}', '', c)
    masked = _COMMENT.sub(lambda m: ' ' * len(m.group(0)), c)
    out, pos, depth, start = [], 0, 0, None
    for m in re.finditer(r'\\if[A-Za-z@]*(?![A-Za-z@])|\\fi(?![A-Za-z@])', masked):
        t = m.group(0)
        if start is None:
            if t == '\\iffalse':
                out.append(c[pos:m.start()]); start, depth = m.start(), 1
        elif t == '\\fi':
            depth -= 1
            if depth == 0:
                pos, start = m.end(), None
        else:
            depth += 1
    out.append(c[pos:] if start is None else c[start:])
    return ''.join(out)


def printed_part(content):
    """The part of one .tex file that LaTeX typesets: everything up to its first uncommented \\end{document}, without
    \\iffalse blocks and comment environments."""
    m = _END_DOC.search(content or "")
    return _drop_untypeset(content[:m.end()] if m else (content or ""))


def _closure(parts, root):
    """Indices of the files reachable from `root` (see _reachable)."""
    rootdir = parts[root][1].rsplit('/', 1)[0] + '/' if '/' in parts[root][1] else ''
    stems = {}
    for k, (_, name, _) in enumerate(parts):
        stems.setdefault(re.sub(r'\.(tex|tbl|table)$', '', name.rsplit('/', 1)[-1], flags=re.I).lower(), []).append(k)
    ext = r'(?:\.(?:tex|tbl|table))?'
    kept, frontier = {root}, [root]
    while frontier:
        txt = _COMMENT.sub('', parts[frontier.pop()][2])
        for j, (_, name, _) in enumerate(parts):
            if j in kept:
                continue
            base = re.sub(r'\.(tex|tbl|table)$', '', name.rsplit('/', 1)[-1], flags=re.I)
            rel = re.sub(r'\.(tex|tbl|table)$', '', name[len(rootdir):] if name.startswith(rootdir) else name, flags=re.I)
            # A name another file shares (a backup copy, an old version) is matched by its path, not its name alone.
            key = re.escape(rel) if len(stems[base.lower()]) > 1 else re.escape(base)
            loose = re.search(r'(?:[{/,]|\\input\s+|\\include\s+)' + key + ext + r'(?=[},\s]|$)', txt)
            cmd = re.search(r'\\(?:input|include|subfile|subimport|import|InputIfFileExists)\*?\s*(?:\{[^{}]*\})?'
                            r'(?:\{(?:[^{}]*/)?|\s+(?:[^\s{}]*/)?)' + key + ext + r'(?=[}\s]|$)', txt, re.I)
            if loose or cmd:
                kept.add(j); frontier.append(j)
    return kept


def _reachable(parts):
    """The files the document typesets. The main file is the document (a file holding \\begin{document}, outside a
    stale-draft folder if any is) whose closure is largest: itself and, transitively, every file whose name it mentions
    in uncommented text, as a path component inside braces or after \\input (\\input{sec/intro}, \\subfile{sec/intro.tex},
    \\import{sec/}{intro}, \\input sec/intro, the authors' own \\inputtable{intro}), or, ignoring case, inside an explicit
    inclusion command (\\input{Appendix} for appendix.tex). A template's sample, a rebuttal letter or an old draft with
    its own \\begin{document} is then not the paper. Matching on the name keeps files pulled in through macros, and a
    name appearing inside braces only in prose keeps a file too, which errs toward keeping. When the main body
    and its inclusions are short and files would be dropped, the paper is evidently included some other way, and every
    file is kept."""
    docs = [i for i, (_, name, c) in enumerate(parts) if '\\begin{document}' in c]
    roots = [i for i in docs if not _STALE_DIR.search(parts[i][1])] or docs
    if not roots:
        return parts
    size = lambda ks: sum(len(parts[k][2]) for k in ks)
    kept = max((_closure(parts, r) for r in roots), key=size)
    body_len = len(re.sub(r'\\[A-Za-z@]+|[{}\[\]\s]', '', ' '.join(_COMMENT.sub('', parts[k][2]) for k in kept)))
    if len(kept) < len(parts) and body_len < 1500:
        return parts
    return [p for i, p in enumerate(parts) if i in kept]


def _latex(ax):
    try:
        raw = _http(f"https://arxiv.org/e-print/{ax}").read()
    except Exception:
        return None
    try:
        parts, bib = [], []
        with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
            for m in tf.getmembers():
                if m.size >= 4_000_000:
                    continue
                if m.name.endswith(('.tex', '.tbl', '.table')):
                    try:
                        c = tf.extractfile(m).read().decode('utf-8', 'ignore')
                    except Exception:
                        continue
                    parts.append((_tex_order(m.name, c), m.name, printed_part(c)))
                elif m.name.endswith(('.bbl', '.bib')):
                    # The bibliography, so a \cite{key} can be resolved to the paper it names.
                    # Most sources use \bibliography{refs}, which leaves the entries in a
                    # separate .bib/.bbl in this same tarball -- without them a citation key is
                    # an opaque string, and "does this row's benchmark mention cite OUR defining
                    # paper" cannot be answered.
                    try:
                        bib.append(tf.extractfile(m).read().decode('utf-8', 'ignore'))
                    except Exception:
                        pass
        parts.sort(key=lambda p: p[0])
        tex = "\n".join(c for _, _, c in _reachable(parts))
        if tex and bib:
            # Appended under a marker so downstream can split it back out, and last so it never
            # displaces body text when the character budget bites.
            tex += "\n\n" + BIB_MARK + "\n" + "\n".join(bib)
        return tex or None
    except tarfile.ReadError:
        # Not a tarball. That can mean a bare .tex (accept it) or -- for a paper submitted without
        # source -- the PDF itself, which arXiv serves from this same endpoint. PDF bytes must not
        # be returned as text, so require the result to actually look like LaTeX and otherwise
        # fall through to the PDF channel, which parses it.
        try:
            txt = raw.decode('utf-8', 'ignore')
            return txt if is_latex(txt) else None
        except Exception:
            return None
    except Exception:
        return None


def _pdf(ax):
    try:
        from pypdf import PdfReader
        data = _http(f"https://arxiv.org/pdf/{ax}").read()
        return re.sub(r'\s+', ' ', " ".join((p.extract_text() or "")
                      for p in PdfReader(io.BytesIO(data)).pages[:40]))[:200000]
    except Exception:
        return None


def _ar5iv(ax):
    try:
        raw = _http(f"https://ar5iv.labs.arxiv.org/html/{ax}", 60).read().decode('utf-8', 'ignore')
        raw = re.sub(r'<(script|style|math)[^>]*>.*?</\1>', ' ', raw, flags=re.S)
        return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', raw)))[:200000]
    except Exception:
        return None


CHANNELS = (("latex", _latex), ("pdf", _pdf), ("ar5iv", _ar5iv))


def _meta():
    if os.path.exists(META):
        try:
            return json.load(open(META))
        except Exception:
            return {}
    return {}


def _save_meta(m):
    try:
        json.dump(m, open(META, 'w'))
    except Exception:
        pass


def _assembly():
    try:
        return json.load(open(ASSEMBLY)) if os.path.exists(ASSEMBLY) else {}
    except Exception:
        return {}


def _mark_assembled(ax):
    a = _assembly()
    a[str(ax)] = ASSEMBLY_VERSION
    try:
        json.dump(a, open(ASSEMBLY, 'w'))
    except Exception:
        pass


def _stale_assembly(ax, t):
    """A cached LaTeX text built before the per-file cut that still has text after its first \\end{document}.
    Text after it may be a dead tail or an included file; only re-assembling from the source can tell."""
    if _assembly().get(str(ax)) == ASSEMBLY_VERSION:
        return False
    body = split_bib(t)[0]
    m = _END_DOC.search(body)
    return bool(m) and len(body[m.end():].strip()) > 0


def source_of(ax):
    """Which channel produced the cached text for this paper ('latex'|'pdf'|'ar5iv'|None)."""
    return _meta().get(str(ax))


def expand_macros(body):
    r"""Substitute the paper's own `\newcommand` values, and unwrap macros around bare numbers.

    Applied HERE because this is the one channel every stage reads through. Expanding inside a
    single stage is worse than not expanding at all: one stage would produce a quote reading
    "PenForge achieves a 30.0%" while another, reading the raw source where the same sentence says
    `\tool`, could not find that quote.

    The cached FILE stays exactly as arXiv served it; this happens on the way out, so the record of
    what the source said is not rewritten and any stage that wants the raw bytes can still read the
    file. A macro this paper does not define is left as it was -- a lookup, never a guess.
    """
    if not body:
        return body
    try:
        from latex_macros import macro_map, unwrap_number_macros
    except Exception:
        return body
    if "\\newcommand" not in body and "\\def" not in body:
        try:
            return unwrap_number_macros(body)
        except Exception:
            return body
    try:
        mm = macro_map(body)
        if mm:
            def sub(m):
                v = mm.get(m.group(1))
                return m.group(0) if v is None or "#" in v else v
            # `\name{}` or a bare `\name` not followed by a letter or a brace. The lookahead keeps
            # `\begin{table}` and `\textbf{x}` out: both are followed by `{`.
            body = re.sub(r'\\([A-Za-z@]+)(?:\{\}|(?![A-Za-z{]))', sub, body)
        return unwrap_number_macros(body)
    except Exception:
        return body


def fulltext(ax, upgrade=False, raw=False):
    """Return the paper's text, fetching if needed. `upgrade=True` re-fetches when the cached
    copy came from a worse channel than LaTeX (used by the cache-upgrade pass). `raw=True` skips
    macro expansion, for the one caller that wants the bytes as served."""
    if not ax:
        return None
    key = str(ax).replace('/', '_')
    ff = f"{FT}/{key}.txt"
    meta = _meta()
    if os.path.exists(ff):
        t = open(ff, errors='ignore').read()
        if usable(t):
            src = meta.get(str(ax)) or ("latex" if is_latex(t) else "pdf_or_ar5iv")
            # AUDIT_FULLTEXT_REASSEMBLE=0 keeps the cached text as it is (offline runs, tests).
            if src == "latex" and os.environ.get("AUDIT_FULLTEXT_REASSEMBLE", "1") != "0" and _stale_assembly(ax, t):
                # Assembled without the per-file cut: fetch the source once more and cut each file's dead
                # tail. A failed fetch keeps the cached text: losing the paper would be worse than its tail.
                t2 = _latex(ax)
                if usable(t2):
                    t = t2[:200000]
                    try:
                        open(ff, 'w').write(t)
                    except Exception:
                        pass
                    _mark_assembled(ax)
            if not upgrade or src == "latex":
                if str(ax) not in meta:
                    meta[str(ax)] = src
                    _save_meta(meta)
                return t if raw else expand_macros(t)
    for name, fn in CHANNELS:
        t = fn(ax)
        if usable(t):
            t = t[:200000]
            try:
                open(ff, 'w').write(t)
            except Exception:
                pass
            meta[str(ax)] = name
            _save_meta(meta)
            if name == "latex":
                _mark_assembled(ax)
            return t if raw else expand_macros(t)
    return None
