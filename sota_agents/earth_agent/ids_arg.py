#!/usr/bin/env python3
"""Print the instance ids of an ids file as one comma-separated line.

    ids_arg.py <ids.json>

Accepts a JSON list of ids, or an object with `draw_order` (preferred: the order the sample was
drawn in) or `ids`.
"""
import json
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
if isinstance(d, dict):
    d = d.get("draw_order") or d["ids"]
print(",".join(str(int(x)) for x in d))
