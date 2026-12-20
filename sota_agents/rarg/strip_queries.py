#!/usr/bin/env python3
"""Write a gold-free view of RARG's four BRIGHT query files.

    strip_queries.py <clone>/data/bright/queries <out dir>

The clone's data/bright/queries/<domain>.jsonl carry gold_ids, gold_ids_long, gold_answer,
excluded_ids and reasoning for all 423 queries. The view holds the same rows with exactly the field
list rarg_run.sh strips when it builds dataset.jsonl, and is bind-mounted read-only over the
original folder. Doing it one step earlier is what keeps gold out of the container altogether rather
than only out of the agent's input.
"""
import json, pathlib, sys
src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
DROP = ("gold_ids", "gold_ids_long", "gold_answer", "excluded_ids", "reasoning")
EXPECT = {"biology": 103, "earth_science": 116, "economics": 103, "robotics": 101}
for d, n_expected in EXPECT.items():
    n = 0
    with open(out / ("%s.jsonl" % d), "w", encoding="utf-8") as f:
        for line in open(src / ("%s.jsonl" % d), encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            for k in DROP:
                row.pop(k, None)
            assert set(row) == {"query", "id"}, "unexpected fields left in %s: %s" % (d, sorted(row))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    assert n == n_expected, "%s: %d rows, expected %d" % (d, n, n_expected)
    print("  [gold] %s: %d rows, gold fields removed" % (d, n))
