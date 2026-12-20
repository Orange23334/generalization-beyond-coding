#!/usr/bin/env python3
"""Biomni's E1 data lake for Biomni-Eval1: download it, or check a copy before mounting it.

The benchmark's official setting mounts the data lake read-only at /data/biomni_data/data_lake (the
path is in every prompt of that setting). The data lake is the 76 files of the data_lake_dict of
biomni 0.0.8 (15,050,945,988 bytes; the largest, BindingDB_All_202409.tsv, is 6.25 GB), served from
the public bucket https://biomni-release.s3.amazonaws.com/data_lake/<file>, the address that
biomni.utils.check_and_download_s3_files builds. biomni_lake_files.json, beside this file, lists
the name, size and sha256 of each file. The files belong to the Biomni project
(https://github.com/snap-stanford/Biomni); you download and use them under its terms.

    python benchmarks/biomni_eval1/tools/biomni_lake.py check DIR [--sha256]   names and sizes (and hashes) of the 76 files; exit 1 if any differ
    python benchmarks/biomni_eval1/tools/biomni_lake.py download DIR           fetch missing or wrong-size files (about 15 GB), then check

Python 3.8+, standard library only. Nothing is uploaded; downloads come from the public bucket only.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(HERE, "biomni_lake_files.json")
BUCKET = "https://biomni-release.s3.amazonaws.com/data_lake/"


def load():
    return json.load(open(LIST))["files"]


def sha256_of(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(bs)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check(d, with_sha=False):
    files = load()
    bad = []
    for f in files:
        p = os.path.join(d, f["name"])
        if not os.path.isfile(p):
            bad.append((f["name"], "missing"))
        elif os.path.getsize(p) != f["size"]:
            bad.append((f["name"], "size %d != %d" % (os.path.getsize(p), f["size"])))
        elif with_sha and f.get("sha256") and sha256_of(p) != f["sha256"]:
            bad.append((f["name"], "sha256 differs"))
    extra = sorted(set(os.listdir(d)) - {f["name"] for f in files}) if os.path.isdir(d) else []
    print("lake %s: %d of %d files ok%s%s" % (d, len(files) - len(bad), len(files),
                                           " (sha256 checked)" if with_sha else " (sizes; add --sha256 for hashes)",
                                           ("; %d extra file(s) ignored" % len(extra)) if extra else ""))
    for b in bad[:10]:
        print("    %s: %s" % b)
    return 1 if bad else 0


def download(d):
    os.makedirs(d, exist_ok=True)
    for f in load():
        p = os.path.join(d, f["name"])
        if os.path.isfile(p) and os.path.getsize(p) == f["size"]:
            continue
        tmp = p + ".part"
        print("downloading %s (%.1f MB)" % (f["name"], f["size"] / 1e6), flush=True)
        with urllib.request.urlopen(BUCKET + f["name"]) as r, open(tmp, "wb") as out:
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                out.write(b)
        if os.path.getsize(tmp) != f["size"]:
            sys.exit("size mismatch for %s: %d != %d" % (f["name"], os.path.getsize(tmp), f["size"]))
        os.replace(tmp, p)
    return check(d, with_sha=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("check")
    c.add_argument("dir")
    c.add_argument("--sha256", action="store_true")
    g = sub.add_parser("download")
    g.add_argument("dir")
    a = ap.parse_args()
    if a.cmd == "check":
        return check(a.dir, a.sha256)
    if a.cmd == "download":
        return download(a.dir)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
