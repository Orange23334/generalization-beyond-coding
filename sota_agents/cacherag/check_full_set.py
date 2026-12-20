"""Check that an id file names the whole CRAG knowledge-graph set, and print its size.

    check_full_set.py <ids.json> <clone>

CacheRAG's driver has no instance selection: it runs each split (head, torso, tail) from its first
item, and the plans written back by earlier items are part of the method. A run therefore covers
the whole set, 0 .. n-1, where n is the number of items in the three split files of the clone.
"""
import json
import sys
from pathlib import Path

data = json.load(open(sys.argv[1], encoding="utf-8"))
ids = sorted(int(i) for i in (data["ids"] if isinstance(data, dict) else data))
clone = Path(sys.argv[2])
n = 0
for split in ("head", "torso", "tail"):
    with open(clone / "data" / "crag-htt-updated" / f"{split}-test.jsonl", encoding="utf-8") as fh:
        n += sum(1 for line in fh if line.strip())
if ids != list(range(n)):
    sys.exit(f"the id file names {len(ids)} ids; CacheRAG runs the whole set of {n} (ids 0..{n - 1})")
print(n)
