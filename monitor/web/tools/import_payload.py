#!/usr/bin/env python3
"""Turn the payload of an audit run into the data folder that build.py reads.

    python3 monitor/web/tools/import_payload.py --payload <audit_data.json>
            [--candidates <candidate set json>] --out <data dir>

The payload is what the audit's page-data export writes: one JSON list with one object per
benchmark (`name`, `rows`, ...). This script writes each benchmark to <out>/benchmarks/<key>.json,
with the file naming and the serialisation that tools/import_page.py uses for a built page:

- the file name is build.file_key(name); two benchmarks that map to one file name, or to names that
  differ only in case, stop the import before anything is written;
- a file is one benchmark as JSON with non-ASCII text kept, indented by one space, ending in a
  newline; a file whose content would not change is not rewritten;
- benchmark files in <out>/benchmarks/ that the payload does not hold are removed.

The page lists benchmarks in file-name order whatever the order of the payload; the renderer
sorts them for display. With --candidates the shortlist is written to <out>/candidates.json;
without it an existing <out>/candidates.json is left as it is (the script says so, because a
shortlist computed from another audit run may not match the new rows).

After writing, the folder is read back the way build.py reads it and compared with the payload;
the script stops with an error if a benchmark or the candidate set does not come back equal.
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True                      # no __pycache__ left in the repository
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build  # noqa: E402


def read_json(path, what):
    try:
        return json.loads(build.read_text(path))
    except OSError as e:
        raise SystemExit(f"{what}: cannot read {path} ({e})")
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SystemExit(f"{what}: {path} is not valid UTF-8 JSON ({e})")


def check_payload(benchmarks):
    """The file name of every benchmark, in payload order; exits before anything is written."""
    if not isinstance(benchmarks, list) or not benchmarks:
        raise SystemExit("the payload must be a non-empty JSON list of benchmark objects; nothing written")
    for i, b in enumerate(benchmarks):
        if not isinstance(b, dict) or not isinstance(b.get("name"), str):
            raise SystemExit(f"payload entry {i} is not a benchmark (an object with a string 'name' "
                             f"is expected); nothing written")
        build.utf8_or_exit(b, f"payload entry {i} ({b['name'][:60]})")
    names = [build.file_key(b["name"]) for b in benchmarks]
    if len(set(names)) != len(names):
        dup = sorted(n for n in set(names) if names.count(n) > 1)
        raise SystemExit(f"two benchmarks map to the same file name ({', '.join(dup[:5])}); nothing written")
    if len({n.lower() for n in names}) != len(names):
        raise SystemExit("two benchmarks' file names differ only in case; nothing written")
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--payload", required=True, help="the audit run's page payload: a JSON list of benchmarks")
    ap.add_argument("--candidates", help="the candidate set (shortlist) as one JSON object")
    ap.add_argument("--out", required=True, help="the data folder to write: benchmarks/ and candidates.json")
    a = ap.parse_args()

    benchmarks = read_json(a.payload, "payload")
    names = check_payload(benchmarks)
    cand = None
    if a.candidates:
        cand = read_json(a.candidates, "candidate set")
        if not isinstance(cand, dict):
            raise SystemExit("the candidate set must be one JSON object; nothing written")
        build.utf8_or_exit(cand, "candidate set")

    bdir = Path(a.out) / "benchmarks"
    bdir.mkdir(parents=True, exist_ok=True)
    old = {p.name: build.read_text(p) for p in bdir.glob("*.json")}
    added = changed = 0
    for name, b in zip(names, benchmarks):
        text = json.dumps(b, ensure_ascii=False, indent=1) + "\n"
        if old.get(name) != text:
            added += name not in old
            changed += name in old
            build.write_text(bdir / name, text)
    removed = sorted(set(old) - set(names))
    for name in removed:
        (bdir / name).unlink()

    cand_file = Path(a.out) / "candidates.json"
    if cand is not None:
        build.write_text(cand_file, json.dumps(cand, ensure_ascii=False, indent=1) + "\n")
        cand_note = "candidate set written"
    elif cand_file.exists():
        cand_note = f"no --candidates given: the existing {cand_file} is kept as it is"
    else:
        cand_note = "no candidate set (the Candidate set tab will say it has not been built)"

    back, cand_back = build.load_data(a.out)
    want = [b for _, b in sorted(zip(names, benchmarks), key=lambda x: x[0])]
    if back != want:
        raise SystemExit("ERROR: the files written do not read back equal to the payload")
    if cand is not None and cand_back != cand:
        raise SystemExit("ERROR: candidates.json does not read back equal to the candidate set given")
    rows = sum(len(b.get("rows") or []) for b in benchmarks)
    print(f"{len(benchmarks)} benchmarks, {rows:,} rows: {added} added, {changed} changed, "
          f"{len(removed)} removed in {bdir}; {cand_note}; read back equal to the payload")


if __name__ == "__main__":
    main()
