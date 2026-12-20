"""After a run: every requested id has a record, and every record says mode static.

    check_records.py <run dir>/out <ids, comma-separated>
"""
import json
import sys
from pathlib import Path

out, ids = Path(sys.argv[1]), [int(x) for x in sys.argv[2].split(",") if x.strip()]
missing, modes, errored = [], set(), []
for i in ids:
    p = out / str(i) / "record.json"
    if not p.is_file():
        missing.append(i)
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    modes.add(d.get("mode"))
    if d.get("error"):
        errored.append(i)
print(f"[records] {len(ids) - len(missing)} of {len(ids)} ids have a record; modes {sorted(map(str, modes))}; "
      f"{len(errored)} errored")
if missing or errored or modes - {"static"}:
    sys.exit(f"missing {missing[:10]} errored {errored[:10]}")
