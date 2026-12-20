"""Point every stage at `_v3_recovery/` instead of `_v3_audit/`, without editing every stage script.

The recovery pass (`_audit_t1_v3.py --only-dropped`) produces rows and nothing else: no attribution
verdict, no repository judgment, no method type from a paper quote. Those come from the stages that
run after extraction, and all of them find their input the same way -- `glob(f"{D}/_v3_audit/*.json")`.

Judging the recovered rows therefore means either merging them first and re-running the stages over
the whole record -- which re-judges, and can change, every row already on the page -- or pointing
the stages somewhere else. This points them somewhere else.

    AUDIT_RECOVERY=1 python <any stage>.py

`_v3_audit` is not read and not written for the duration. What comes out is a set of recovered rows
carrying real verdicts, which `merge_recovered_rows.py` then adds to the live records; every row
already there keeps the verdict it has.

One caveat, and it is why this is not the whole answer: a recovery record holds ONLY the recovered
rows. A stage that judges a row against the rest of its benchmark -- `group_metrics` deciding which
metric strings name the same measure, `primary_metric` voting across rows -- sees a fragment and
would answer about the fragment. Those stages belong after the merge, on the whole record.
"""
import glob as _glob
import os

_ON = os.environ.get("AUDIT_RECOVERY")
_real = _glob.glob


def _redirect(pattern, *a, **kw):
    if _ON and "_v3_audit" in str(pattern):
        pattern = str(pattern).replace("_v3_audit", "_v3_recovery")
    return _real(pattern, *a, **kw)


if _ON:
    _glob.glob = _redirect
