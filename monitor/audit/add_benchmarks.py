"""Append newly identified benchmarks to `_website_data.json`. Append only -- never edit.

`_website_data.json` is where a benchmark comes into existence: `_audit_t1_v3.py --stage resolve`
reads it, keeps the entries whose tier starts with the requested prefix, and creates one
`_v3_audit/<name>.json` record per entry. Nothing else creates records, so adding a benchmark to
the audit means adding a row here and nothing more.

The file is upstream of every record the audit has built. So this script refuses to touch the
existing entries: it reads the file, appends entries whose benchmark name is not already present,
and re-verifies that the original entries are byte-identical before it writes. If any existing
entry has changed, it writes nothing and says so.

New entries are deliberately sparse. Everything the audit needs it derives for itself -- citers,
leaderboard, metric definitions, tier -- and a hand-written guess at `sota` or `metric` would be
an unevidenced claim sitting in the same field as researched ones. Only identity is asserted:
the name, the defining paper, and enough domain text for the resolver to judge that it found the
right paper.

    python add_benchmarks.py new_entries.json          # dry run: says what it would add
    python add_benchmarks.py new_entries.json --apply
"""
import json
import os
import re
import sys
import config

D = config.D
WD = f"{D}/_website_data.json"

# Matches the prefix `_audit_t1_v3.py` gates on (`TIERS = ("T1",)`, compared with startswith), so
# a new entry is picked up by a default run. `T1c` rather than `T1`: the audit has not judged
# these yet, and `T1c` is the bucket for "keep, not yet graded".
TIER = "T1c"

_norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def entry(it):
    """One `_website_data.json` row from one identification. Identity only."""
    ax = (it.get("arxiv_id") or "").strip()
    url = it.get("paper_url") or (f"https://arxiv.org/abs/{ax}" if ax else "")
    srcs = [u for u in (url, it.get("github"), it.get("paper_url")) if u]
    return {
        "benchmark": it["canonical_name"],
        "tier": TIER,
        "domain": it.get("domain") or "",
        "modality": it.get("modality") or "text",
        "tier_reason": "added from a reviewer's candidate list; not yet graded by the audit",
        "headroom": "KEEP",
        # Left empty on purpose. The extractor fills the leaderboard and the metric stages derive
        # the metric; a guess typed here would be indistinguishable downstream from a researched
        # value, and this file is read by stages that trust it.
        "metric": it.get("metric") or "",
        "sota": "",
        "sota_url": "",
        "paper": url,
        "defining_paper": it.get("paper_title") or "",
        "openness": "",
        "reproducible": "",
        "traces": "",
        "tool_core": "",
        "judge": "",
        "license": "",
        "confidence": it.get("confidence") or "medium",
        "citations": 0,
        "influential": 0,
        "year": it.get("year") or 0,
        "sources": sorted(set(srcs)),
        "has_paper": bool(url),
        "has_github": bool(it.get("github")),
        "has_sota_link": False,
        "gaps": [],
        "arxiv_id": ax or None,
        "doi": it.get("doi") or None,
        "added_from": "candidate_set leads",
        "added_note": it.get("notes") or "",
    }


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = json.load(open(sys.argv[1], encoding="utf-8"))
    items = src if isinstance(src, list) else src.get("resolved") or []
    apply = "--apply" in sys.argv

    raw = open(WD, encoding="utf-8").read()
    wd = json.loads(raw)
    before = json.dumps(wd, ensure_ascii=False, sort_keys=True)
    # In scope means the audit already processes it, and a second entry would be a duplicate.
    # Out of scope means an earlier pass deliberately excluded it (an entry at tier SKIP that has
    # never been audited). Adding it is not a duplicate; it is this run reversing that exclusion,
    # which should be visible rather than silent. So: refuse the first, warn on the second, and
    # never edit either.
    have = {_norm(x.get("benchmark")): x for x in wd}
    in_scope = lambda x: str(x.get("tier") or "").startswith("T1")

    add, skip, revive = [], [], []
    for it in items:
        if not it.get("resolved") or not it.get("canonical_name"):
            skip.append((it.get("lead"), "unresolved"))
            continue
        k = _norm(it["canonical_name"])
        twin = have.get(k)
        if twin is not None and in_scope(twin):
            skip.append((it.get("lead"), f"already audited as {twin['benchmark']}"))
            continue
        if twin is not None:
            revive.append((it["canonical_name"], twin.get("benchmark"), twin.get("tier")))
        e = entry(it)
        if twin is not None:
            e["added_note"] = (f"an out-of-scope entry for this benchmark already exists as "
                               f"{twin.get('benchmark')!r} at tier {twin.get('tier')}; it is left "
                               f"untouched. " + e["added_note"]).strip()
        have[k] = e
        add.append(e)

    print(f"{len(wd)} existing entries; adding {len(add)}, skipping {len(skip)}")
    for e in add:
        print(f"  + {e['benchmark'][:52]:54} arxiv={e['arxiv_id'] or e['doi'] or '(none)'}")
    for lead, why in skip:
        print(f"  - {str(lead)[:52]:54} {why}")
    for name, twin, tier in revive:
        print(f"  ! {name[:52]:54} an out-of-scope entry {twin!r} exists at tier {tier}; "
              f"left untouched, this run brings the benchmark into scope under a new entry")

    if not apply:
        print("\ndry run — nothing written. Re-run with --apply.")
        return

    out = wd + add
    # The whole point of this script: prove the existing rows are untouched before writing.
    if json.dumps(out[:len(wd)], ensure_ascii=False, sort_keys=True) != before:
        sys.exit("REFUSING TO WRITE: an existing entry changed")

    bak = f"{WD}.bak"
    if not os.path.exists(bak):
        open(bak, "w", encoding="utf-8").write(raw)
    with open(WD, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\nwrote {WD}: {len(wd)} -> {len(out)} entries (backup at {bak})")


if __name__ == "__main__":
    main()
