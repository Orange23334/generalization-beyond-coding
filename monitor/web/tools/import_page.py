#!/usr/bin/env python3
"""Split a built page into its sources: the inverse of build.py.

    python3 monitor/web/tools/import_page.py <page.html> [--shell <file>] [--data <dir>]

Writes the shell (the page with its two payloads put back as placeholders), one file per benchmark
in <data>/benchmarks/ and <data>/candidates.json. It then builds the page again from what it wrote
and stops with an error unless the result equals the input byte for byte. Benchmark files the page
no longer holds are removed, and so is <data>/candidates.json when the page has no candidate set.

Use it to bring in a page that was changed by a tool working on the built page rather than on the
data folder. By default it overwrites monitor/web/shell.html and monitor/data, so put both under
version control first and read the diff afterwards; --shell and --data write elsewhere.
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True                      # no __pycache__ left in the repository
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build  # noqa: E402

DATA_AT = "const DATA = "
CAND_AT = "const CAND = "


def split_page(page):
    """(shell, benchmarks, candidate set or None) such that build.render gives the page back.

    The first DATA_AT is the shell's own (the payload follows it), and the candidate set is the first
    CAND_AT after the payload, so the data may contain either string. The caller checks the result
    by rendering it again."""
    if DATA_AT not in page:
        raise SystemExit(f"no '{DATA_AT}' in the page")
    dec = json.JSONDecoder()
    ds = page.index(DATA_AT) + len(DATA_AT)
    benchmarks, de = dec.raw_decode(page, ds)
    if CAND_AT not in page[de:]:
        raise SystemExit(f"no '{CAND_AT}' after the benchmark list")
    cs = page.index(CAND_AT, de) + len(CAND_AT)
    if page.startswith(build.CAND_MARK, cs):          # built without a candidate set
        cand, ce = None, cs + len(build.CAND_MARK)
    else:
        cand, ce = dec.raw_decode(page, cs)
    shell = page[:ds] + build.DATA_MARK + page[de:cs] + build.CAND_MARK + page[ce:]
    return shell, benchmarks, cand


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("page")
    ap.add_argument("--shell", default=build.ROOT / "shell.html", help="where to write the shell")
    ap.add_argument("--data", default=build.ROOT.parent / "data", help="where to write benchmarks/ and candidates.json")
    a = ap.parse_args()
    page = build.read_text(a.page)
    shell, benchmarks, cand = split_page(page)
    if build.render(shell, benchmarks, cand) != page:
        raise SystemExit("the page does not re-serialise to itself; nothing written")

    names = [build.file_key(b["name"]) for b in benchmarks]
    if len(set(names)) != len(names):
        raise SystemExit("two benchmarks map to the same file name; nothing written")
    if names != sorted(names):
        raise SystemExit("the page does not list its benchmarks in file-name order; nothing written")
    if len({n.lower() for n in names}) != len(names):
        raise SystemExit("two benchmarks' file names differ only in case; nothing written")

    bdir = Path(a.data) / "benchmarks"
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

    cand_file = Path(a.data) / "candidates.json"
    if cand is None:
        if cand_file.exists():
            cand_file.unlink()
            print(f"the page has no candidate set: removed {cand_file}")
    else:
        build.write_text(cand_file, json.dumps(cand, ensure_ascii=False, indent=1) + "\n")
    build.write_text(a.shell, shell)

    again = build.render(build.read_text(a.shell), *build.load_data(a.data))
    if again != page:
        raise SystemExit("ERROR: the files written do not build back to the page")
    print(f"{len(benchmarks)} benchmarks: {added} added, {changed} changed, {len(removed)} removed; "
          f"candidate set {'absent' if cand is None else 'written'}; shell written; "
          f"rebuild equals the page byte for byte")


if __name__ == "__main__":
    main()
