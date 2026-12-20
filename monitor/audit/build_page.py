#!/usr/bin/env python3
"""The last driver entry (`page`): turn the page payload into the static monitor page.

Two programs of `monitor/web` are started by path, one after the other:

    monitor/web/tools/import_payload.py --payload <data root>/audit_data.json --out <data root>/site_data
    monitor/web/build.py                --data <data root>/site_data --out <data root>/site/index.html

The payload is the file `make_ui_data.py` writes (driver entry `ui`). When the shortlist
`<data root>/_candidate_set.json` exists (written by `candidate_set.py`), it is handed to the first
program with `--candidates`, so the page shows it. The first failure stops the entry with that
program's exit status, so the driver aborts instead of leaving a half-built page.

    python build_page.py
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config   # noqa: E402

D = config.D
WEB = os.path.join(os.path.dirname(str(config.HERE)), "web")


def main():
    steps = [
        [sys.executable, os.path.join(WEB, "tools", "import_payload.py"),
         "--payload", f"{D}/audit_data.json", "--out", f"{D}/site_data"],
        [sys.executable, os.path.join(WEB, "build.py"),
         "--data", f"{D}/site_data", "--out", f"{D}/site/index.html"],
    ]
    if os.path.exists(f"{D}/_candidate_set.json"):
        steps[0] += ["--candidates", f"{D}/_candidate_set.json"]
    os.makedirs(f"{D}/site", exist_ok=True)
    for cmd in steps:
        print("[page] " + " ".join(cmd), flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            sys.exit(rc)
    print(f"wrote {D}/site/index.html")


if __name__ == "__main__":
    main()
