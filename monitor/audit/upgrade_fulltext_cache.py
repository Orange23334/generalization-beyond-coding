#!/usr/bin/env python3
"""Upgrade cached full texts from PDF/ar5iv to LaTeX source where available.

A cached text that came from the PDF or ar5iv channel has its table structure destroyed, and the
stages that depend most on table structure (attribution: "does this number belong to this row?")
read it blind.

Pure I/O, no LLM cost. Only replaces a cached file when a LaTeX source is actually obtained;
a failed upgrade leaves the existing text untouched.
"""
import os, re, glob, json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
# Import fulltext_lib from the folder this script lives in.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fulltext_lib import _latex, usable, is_latex, FT, META, _meta, _save_meta

WORKERS = 12

def main():
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
    meta = _meta()
    todo = []
    for f in sorted(glob.glob(f"{FT}/*.txt")):
        ax = os.path.basename(f)[:-4].replace('_', '/')
        if not re.match(r'^\d{4}\.\d{4,5}$', ax.replace('/', '.')):
            ax = os.path.basename(f)[:-4]
        try:
            t = open(f, errors='ignore').read()
        except Exception:
            continue
        if is_latex(t) or meta.get(ax) == "latex":
            continue
        todo.append((f, ax, len(t)))
    if limit: todo = todo[:limit]
    print(f"{len(todo)} cached texts are not LaTeX; attempting upgrade", flush=True)

    done = {"upgraded": 0, "no_source": 0, "failed": 0}
    t0 = time.time()

    def do(item):
        f, ax, oldlen = item
        tex = _latex(ax)
        if usable(tex) and is_latex(tex):
            try:
                open(f, 'w').write(tex[:200000])
                return ("upgraded", ax, oldlen, len(tex))
            except Exception:
                return ("failed", ax, oldlen, 0)
        return ("no_source", ax, oldlen, 0)

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(do, t) for t in todo]
        for i, fu in enumerate(as_completed(futs)):
            try:
                st, ax, o, n = fu.result()
                done[st] += 1
                if st == "upgraded":
                    meta[ax] = "latex"
            except Exception:
                done["failed"] += 1
            if (i + 1) % 200 == 0:
                _save_meta(meta)
                print(f"  {i+1}/{len(todo)} | upgraded={done['upgraded']} "
                      f"no_source={done['no_source']} | {time.time()-t0:.0f}s", flush=True)
    _save_meta(meta)
    print(f"\n=== done in {time.time()-t0:.0f}s ===")
    print(f"  upgraded to LaTeX : {done['upgraded']}")
    print(f"  no LaTeX source   : {done['no_source']}  (PDF-only submissions / non-arXiv)")
    print(f"  failed            : {done['failed']}")

if __name__ == "__main__":
    main()
