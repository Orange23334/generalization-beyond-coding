#!/usr/bin/env python3
"""Refuse a mount set that would expose gold.

    check_mounts.py <mounts file, one src:dst[:ro] per line> <gold path> [<gold path> ...]

Nothing that carries an answer may be at or under a mount source.
"""
import os, sys
gold = sys.argv[2:]
bad = []
for m in open(sys.argv[1]).read().split():
    src = os.path.realpath(m.split(":")[0])
    for g in gold:
        g = os.path.realpath(g)
        if not os.path.exists(g):
            continue
        if src == g or g.startswith(src.rstrip("/") + "/"):
            bad.append((m, g))
for m, g in bad:
    print(f"  mount {m} contains gold {g}")
sys.exit(1 if bad else 0)
