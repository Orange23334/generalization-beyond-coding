#!/usr/bin/env python3
"""Translate an id list into mocafin.evaluate's only selector for FinanceMath.

    check_ids_financemath.py <ids.json> <validation.json>

mocafin.evaluate reads the whole data file and has no id selector, only --max_samples (a prefix).
The paper's row is the whole validation split (200 rows). Prints nothing when the ids
are all rows of the file in file order, `--max_samples k` when they are its first k rows, and fails
otherwise. Instance index i is row i of the file (question_id `validation-i`).
"""
import json
import sys

ids_p, data_p = sys.argv[1:3]
s = json.load(open(ids_p, encoding="utf-8"))
ids = [int(i) for i in (s["ids"] if isinstance(s, dict) else s)]
raw = json.load(open(data_p, encoding="utf-8"))
n = len(raw)
if ids == list(range(n)):
    print("")
elif ids and ids == list(range(len(ids))):
    print(f"--max_samples {len(ids)}")
else:
    sys.exit(f"financemath: ids must be 0..{n - 1} (the whole split) or a prefix 0..k-1; "
             "mocafin.evaluate cannot select other rows")
