#!/usr/bin/env python3
"""A paper that names the benchmark only in related work never evaluated on it.

The recall pre-filter asks "does this paper mention the benchmark". Asked against the full text,
that admits a paper whose only mention sits in a list of other people's work, and the extractor
then finds numbers in that paper's OWN results table and records them under this benchmark.

The extractor's pre-filter removes related work and commented-out LaTeX before it looks for the
name. This applies the same test to rows that are already stored, and it needs no model and no
re-extraction: the full texts are in the cache, and "does the name survive removing related work
and commented-out LaTeX" is a string question.

These are refuted, not unverified. `unverified` means a check could not be completed; here the
check completed and came back negative -- the paper does not evaluate on this benchmark, so the
number is not this benchmark's. Both the finding and the sentence it rests on are recorded, because
a row that disappears with no reason teaches nothing.

    python refute_mention_only.py            # dry run: counts what would change
    python refute_mention_only.py --apply
"""
import os, re, sys, json, glob, collections, importlib.util
import config

D = config.D
FT = f"{D}/_p2_fulltext"
VERSION = "mo1"

# The extraction script is loaded by path from the folder of the audit scripts, for its text filters.
_spec = importlib.util.spec_from_file_location("_aud", f"{config.HERE}/_audit_t1_v3.py")
_aud = importlib.util.module_from_spec(_spec)
try:
    _spec.loader.exec_module(_aud)
except SystemExit:
    pass


def main():
    apply = "--apply" in sys.argv
    stat = collections.Counter(); files = {}; ex = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try: d = json.load(open(f))
        except Exception: continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        al = [str(x).lower() for x in [d.get("benchmark")] + (d.get("aliases") or []) if x]
        al = [a for a in al if len(a) >= 4]
        if not al: continue
        cache, touched = {}, False
        for r in d.get("leaderboard") or []:
            if r.get("from_defining_paper"):
                stat["the defining paper itself -- skipped"] += 1; continue
            ax = r.get("arxiv")
            if not ax:
                stat["no arxiv id"] += 1; continue
            if ax not in cache:
                p = f"{FT}/{ax}.txt"
                if not os.path.exists(p):
                    cache[ax] = None
                else:
                    raw = open(p, errors="ignore").read()
                    # The reference list goes too. A paper's bibliography naming the benchmark
                    # says it CITED the paper -- which is true of every paper here, since they were
                    # all found by following citations -- and says nothing about evaluating on it.
                    cache[ax] = (raw, _aud.strip_bibliography(
                        _aud._strip_related_work(_aud.strip_latex_comments(raw))))
            if cache[ax] is None:
                stat["source not held locally"] += 1; continue
            raw, clean = cache[ax]
            rl, cl = raw.lower(), clean.lower()
            if not any(a in rl for a in al):
                # Worse than a related-work mention: the paper does not contain the name anywhere.
                # Such a paper was admitted on title and abstract while no full text was held,
                # and the full text has since arrived.
                r["benchmark_never_named"] = True
                stat["the paper never names it AT ALL -- refuted"] += 1
                touched = True
                continue
            if any(a in cl for a in al):
                stat["named outside related work -- kept"] += 1
                continue
            # Named in the source, gone once related work and comments are removed.
            hit = next((a for a in al if a in rl), "")
            i = rl.find(hit)
            r["mention_only_in_related_work"] = True
            r["mention_only_evidence"] = re.sub(r"\s+", " ", raw[max(0, i - 130): i + 130])[:260]
            stat["ONLY in related work or a comment -- refuted"] += 1
            touched = True
            if len(ex) < 6:
                ex.append((d["benchmark"][:22], str(r.get("method"))[:16], str(r.get("score"))[:9],
                           r["mention_only_evidence"][:96]))
        if touched:
            files[f] = d

    for k, v in stat.most_common(): print(f"   {v:6}  {k}")
    print("\nrefuted, with the sentence that is the paper's only mention:")
    for b, m, s, q in ex: print(f"   {b:24}{m:18}{s:11}…{q}…")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["mention_only_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
