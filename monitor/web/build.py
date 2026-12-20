#!/usr/bin/env python3
"""Build the page: the shell with the benchmark data inlined.

    python3 monitor/web/build.py                     # writes monitor/web/build/monitor.html
    python3 monitor/web/build.py --data <dir> --out <file>

The page is one self-contained HTML file. `shell.html` (beside this script) holds the markup, the
styles and the script; two placeholders in it take the data, filled by plain string replacement:

    /*__DATA__*/        the list of benchmarks, one file each in <data>/benchmarks/
    /*__CAND__*/null    the shortlist, <data>/candidates.json. Without that file the placeholder
                        keeps its null default and the shortlist tab says the set has not been
                        built, which is the honest rendering: an empty set would read as "nothing
                        was picked".

The data folder defaults to `monitor/data`, the released snapshot. Benchmarks are listed in the
order of their file names. A benchmark's file name is its `name` with every run of characters other
than ASCII letters and digits turned into "_", cut at 60 characters, plus ".json" (see `file_key`);
the build refuses a file whose name does not match its contents.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_MARK = "/*__DATA__*/"
CAND_MARK = "/*__CAND__*/null"


def file_key(name):
    """The file a benchmark is stored in, which also fixes its place in the list."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name)[:60] + ".json"


def payload(obj):
    # The JSON goes inside a <script> element, where a quote holding "</script" would end it early,
    # and one holding "<!--" could start an HTML comment state that swallows the closing tag. Both
    # sequences can only occur inside JSON strings, where the escapes below decode to the same text.
    text = re.sub(r"</(script)", r"<\\/\1", json.dumps(obj, ensure_ascii=False), flags=re.I)
    return text.replace("<!--", "\\u003c!--")


def read_text(path):
    # Bytes in, so no platform newline translation can make a rebuilt page differ from its source.
    return Path(path).read_bytes().decode("utf-8")


def write_text(path, text):
    """Write beside the target and rename: a server reading the page per request never sees half."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    tmp.replace(path)


def load_data(data_dir):
    """The benchmarks in page order and the candidate set (None when it has not been built)."""
    data_dir = Path(data_dir)
    files = sorted((data_dir / "benchmarks").glob("*.json"), key=lambda p: p.name)
    if not files:
        raise SystemExit(f"no benchmark files in {data_dir / 'benchmarks'}")
    seen = {}
    benchmarks = []
    for p in files:
        try:
            b = json.loads(read_text(p))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise SystemExit(f"{p.name}: not valid UTF-8 JSON ({e})")
        if not isinstance(b, dict) or not isinstance(b.get("name"), str):
            raise SystemExit(f"{p.name}: not a benchmark (an object with a string 'name' is expected)")
        if file_key(b["name"]) != p.name:
            raise SystemExit(f"{p.name}: holds {b['name']!r}, which belongs in {file_key(b['name'])}")
        # Two names that differ only in case would be one file on macOS and Windows.
        if p.name.lower() in seen:
            raise SystemExit(f"{p.name} and {seen[p.name.lower()]} differ only in case")
        seen[p.name.lower()] = p.name
        utf8_or_exit(b, p.name)
        benchmarks.append(b)
    cand_file = data_dir / "candidates.json"
    cand = None
    if cand_file.exists():
        try:
            cand = json.loads(read_text(cand_file))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise SystemExit(f"{cand_file.name}: not valid UTF-8 JSON ({e})")
        utf8_or_exit(cand, cand_file.name)
    return benchmarks, cand


def utf8_or_exit(obj, where):
    # Valid JSON can still hold a lone surrogate (an emoji cut in half, written as "\\ud83d"),
    # which no UTF-8 file can carry; say which file holds it rather than failing at the write.
    try:
        json.dumps(obj, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError as e:
        raise SystemExit(f"{where}: holds text that cannot be written as UTF-8 ({e.reason})")


def render(shell, benchmarks, cand):
    if shell.count(DATA_MARK) != 1 or shell.count(CAND_MARK) != 1:
        raise SystemExit(f"the shell must hold {DATA_MARK} and {CAND_MARK} exactly once each")
    head, rest = shell.split(DATA_MARK)
    if CAND_MARK not in rest:
        raise SystemExit(f"the shell must place {CAND_MARK} after {DATA_MARK}")
    mid, tail = rest.split(CAND_MARK)
    return head + payload(benchmarks) + mid + (CAND_MARK if cand is None else payload(cand)) + tail


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shell", default=ROOT / "shell.html", help="the page template (default: shell.html beside this script)")
    ap.add_argument("--data", default=ROOT.parent / "data",
                    help="folder holding benchmarks/ and candidates.json (default: monitor/data)")
    ap.add_argument("--out", default=ROOT / "build" / "monitor.html",
                    help="the page to write (default: monitor/web/build/monitor.html)")
    a = ap.parse_args()
    benchmarks, cand = load_data(a.data)
    html = render(read_text(a.shell), benchmarks, cand)
    write_text(a.out, html)
    rows = sum(len(b.get("rows") or []) for b in benchmarks)
    print(f"{len(benchmarks)} benchmarks, {rows:,} rows; candidate set "
          f"{'not built (the tab will say so)' if cand is None else 'included'}; "
          f"wrote {a.out} ({len(html):,} characters)")


if __name__ == "__main__":
    main()
