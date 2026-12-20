#!/usr/bin/env python3
"""Map benchmark instance ids to RARG's per-domain query ids.

    map_ids.py <ids.json> <clone>/data/bright/queries <out: ids_by_domain.json>

THE TWO ID SPACES. A benchmark instance id is an index 0-422 over all four domains, in the order
biology, earth_science, economics, robotics (benchmarks/bright/dataset_adapter.py). RARG selects
queries by the `id` field of ONE domain's queries file, where ids run 0..n-1 PER DOMAIN. The two
spaces OVERLAP in 0..102, so passing an instance id where a domain id is expected does not fail: it
silently runs another query, which is then scored against the right gold. Each instance id is
therefore converted to (domain, local id) with the per-domain counts read from the queries files
themselves, and the local index is checked to really be that row's id.

BRIGHT is four separate corpora and RARG ships one wrapper script per domain, so a run is executed
once per domain; the output maps each domain to its local ids in the order of the ids file.
"""
import json, os, sys
ids_file, qdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
DOMAINS = ("biology", "earth_science", "economics", "robotics")   # the benchmark adapter's order
rows = {}
for d in DOMAINS:
    rows[d] = [json.loads(l)["id"] for l in open(os.path.join(qdir, d + ".jsonl"), encoding="utf-8") if l.strip()]
off, n = {}, 0
for d in DOMAINS:
    off[d] = n; n += len(rows[d])
draw = json.load(open(ids_file, encoding="utf-8"))
if isinstance(draw, dict):
    draw = draw.get("draw_order") or draw.get("ids")
if not isinstance(draw, list) or not draw:
    raise SystemExit("%s has no usable id list" % os.path.basename(ids_file))
first = [int(x) for x in draw]
bad = [h for h in first if not 0 <= h < n]
if bad:
    raise SystemExit("ids %r are outside the instance id space 0-%d" % (bad, n - 1))
if len(set(first)) != len(first):
    raise SystemExit("the id list holds duplicates")
def dom(h):
    return [d for d in DOMAINS if off[d] <= h < off[d] + len(rows[d])][0]
res = {"instance_ids": first, "domains": {}}
for domain in DOMAINS:
    mine = [h for h in first if dom(h) == domain]
    if not mine:
        continue
    local = [h - off[domain] for h in mine]
    # the local index must really be that row's id, or the conversion is a guess
    for h, i in zip(mine, local):
        if str(rows[domain][i]) != str(i):
            raise SystemExit("%s.jsonl row %d has id %r, not %r: the file is not in instance order and "
                             "the instance id cannot be converted" % (domain, i, rows[domain][i], str(i)))
    res["domains"][domain] = {"query_ids": [str(i) for i in local], "instance_ids": mine}
    print("[ids] %s: %d queries, local ids %s" % (domain, len(local), ",".join(str(i) for i in local)))
json.dump(res, open(out, "w"), indent=1)
