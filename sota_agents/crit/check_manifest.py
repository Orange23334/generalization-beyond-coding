"""Refuse a staged dataset that mortarbench_load_released.py did not write in the wrapped shape.

    check_manifest.py <generated_data/<dataset>/test_cases/_loader_manifest.json>

A tree staged by hand, or one that keeps the released `bank_statement` field verbatim, loses the
document inside upstream's loader (see mortarbench_load_released.py) and the run still prints a
score. The manifest records the shape that was written; this check reads it before any model call.
"""
import json, sys
try:
    m = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as e:
    sys.exit("refusing: %s is unreadable (%s: %s); this dataset was not written by\n"
             "          mortarbench_load_released.py, and the statement shape is therefore\n"
             "          unknown. Re-stage it." % (sys.argv[1], type(e).__name__, e))
if m.get("statement_shape") != "plaid_files":
    sys.exit("refusing: the staged dataset declares statement_shape %r, not 'plaid_files'.\n"
             "          strip_tags (eval.py:392-401) would delete the document on 69 of the 90\n"
             "          released rows." % m.get("statement_shape"))
if m.get("n_rows") != 90:
    sys.exit("refusing: the staged dataset declares %r rows, not 90" % m.get("n_rows"))
print("  [check] loader manifest: %d rows, statement_shape=%s (%d wrapped, %d already native)"
      % (m["n_rows"], m["statement_shape"], m.get("statement_shape_wrapped_rows", -1),
         m.get("statement_shape_native_rows", -1)))
