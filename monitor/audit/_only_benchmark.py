"""Restrict every stage to ONE benchmark's record, without editing every stage script.

`AUDIT_ONLY=AxBench python <any stage>.py` makes `glob.glob(".../_v3_audit/*.json")` return just
that record. The stage scripts share that one call and none of them takes a benchmark argument.

Filtering the input, rather than running every stage over the whole corpus and restoring the other
records afterwards, means the other records are never read, never re-judged and never paid for.

    import _only_benchmark   # at the top of a runner, or via PYTHONSTARTUP
"""
import glob as _glob
import os
import re

_ONLY = os.environ.get("AUDIT_ONLY")
_real = _glob.glob


def _norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s or "").lower())


def _filtered(pattern, *a, **kw):
    out = _real(pattern, *a, **kw)
    if not _ONLY or "_v3_audit" not in str(pattern):
        return out
    want = _norm(_ONLY)

    # Containment is not identity: `AUDIT_ONLY=ChemBench` must not match ChemBench4K, which is a
    # different benchmark.
    #
    # Identity, then the one place identity legitimately falls short: the record filename is the
    # name truncated to 60 characters, so a long name cannot equal its own file. A basename that
    # is a PREFIX of the wanted name is that truncation. The reverse -- a basename the wanted
    # name is a prefix of -- is the collision above, and is exactly what must not match.
    def _fname(p):
        return _norm(os.path.basename(p)[:-5])

    keep = [p for p in out if _fname(p) == want or want.startswith(_fname(p))]
    if keep:
        return keep

    # Nothing matched by identity. A partial name is a documented convenience, so it still works
    # -- but it says so, because "one benchmark" must not quietly mean several.
    loose = [p for p in out if want in _fname(p)]
    if loose:
        print(f"[_only_benchmark] AUDIT_ONLY={_ONLY!r} matches no record by name; falling back to "
              f"substring, which selects {len(loose)}: "
              f"{', '.join(os.path.basename(p)[:-5] for p in loose[:6])}", flush=True)
    return loose


if _ONLY:
    _glob.glob = _filtered
