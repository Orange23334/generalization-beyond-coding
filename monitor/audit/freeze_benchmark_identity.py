#!/usr/bin/env python3
"""Freeze benchmark identity into a canonical registry.

Reads the v3 audit outputs and writes ONE canonical identity record per benchmark:
which paper defines it, why, how confidently, and by what. Downstream stages should
consume this registry and never re-derive identity.

Non-destructive: writes a NEW file `_benchmark_identity.json`; never mutates
`_website_data.json` or any prior run's outputs.

Usage: python freeze_benchmark_identity.py [--report]
"""
import os
import json, glob, os, sys, datetime, re, time, urllib.request, urllib.error
import config

# The data root and the Semantic Scholar key are decided in config.py.
D = config.D
V3 = f"{D}/_v3_audit"
REG = f"{D}/_benchmark_identity.json"
AXC = f"{D}/_paperid_arxiv.json"   # cache: paperId -> arXiv id (one-time batch lookup)

def _s2keys():
    return [k.strip() for k in config.semantic_scholar_key().split(",") if k.strip()]

def paperid_to_arxiv(pids):
    """Batch-resolve paperId -> arXiv id (S2 /paper/batch, <=500 per call). Cached."""
    cache = json.load(open(AXC)) if os.path.exists(AXC) else {}
    todo = [p for p in pids if p and p not in cache]
    keys = _s2keys()
    for i in range(0, len(todo), 400):
        chunk = todo[i:i+400]
        for att in range(8):
            try:
                req = urllib.request.Request(
                    "https://api.semanticscholar.org/graph/v1/paper/batch?fields=externalIds",
                    data=json.dumps({"ids": chunk}).encode(),
                    headers={"x-api-key": keys[att % len(keys)] if keys else "",
                             "Content-Type": "application/json"}, method="POST")
                res = json.load(urllib.request.urlopen(req, timeout=60))
                for pid, r in zip(chunk, res):
                    cache[pid] = ((r or {}).get("externalIds") or {}).get("ArXiv")
                break
            except urllib.error.HTTPError as e:
                if e.code == 429: time.sleep(2 + att * 2); continue
                break
            except Exception:
                time.sleep(2)
        time.sleep(1.2)
    json.dump(cache, open(AXC, 'w'))
    return cache

def load_registry():
    if os.path.exists(REG):
        try: return json.load(open(REG))
        except Exception: return {}
    return {}

def curated_links(wd_rec):
    blob = f"{wd_rec.get('paper','')} {wd_rec.get('sota_url','')} {wd_rec.get('sources','')}"
    return dict.fromkeys(re.findall(r'arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})', blob))

def main():
    wd = {x['benchmark']: x for x in json.load(open(f'{D}/_website_data.json'))}
    reg = load_registry()
    files = sorted(glob.glob(f'{V3}/*.json'))
    now = datetime.datetime.now().isoformat(timespec="seconds")
    added = updated = skipped_locked = 0

    for f in files:
        d = json.load(open(f))
        b = d.get('benchmark')
        if not b: continue
        prev = reg.get(b)
        # Identity is re-opened only by explicit human review.
        if prev and prev.get('locked_by_human'):
            skipped_locked += 1; continue

        flag = d.get('flag')
        if flag in ('no_defining_paper', 'no_candidates'):
            rec = {"status": "no_defining_paper",
                   "reason": (d.get('resolution') or {}).get('defining_reason') or flag,
                   "paperId": None, "arxiv": None, "defining_paper_title": None,
                   "citing_set_strategy": "name_search",   # citation graph does not apply
                   "candidates_seen": d.get('candidates') or []}
        elif d.get('paperId'):
            rec = {"status": "resolved",
                   "paperId": d.get('paperId'),
                   "arxiv": d.get('arxiv'),
                   "defining_paper_title": d.get('resolved_paper'),
                   "defining_paper_citations": d.get('resolved_citations'),
                   "reason": d.get('resolution_reason'),
                   "confidence": d.get('resolution_confidence'),
                   "canonical_name": d.get('canonical_name'),
                   "aliases": d.get('aliases'),
                   "citing_set_strategy": "citation_graph"}
        else:
            continue

        w = wd.get(b, {})
        rec.update({
            "benchmark": b,
            "resolved_by": (d.get('provenance') or {}).get('models', {}).get('resolve', 'llm'),
            "resolve_version": (d.get('provenance') or {}).get('resolve_version'),
            "resolved_at": now,
            "source_precedence": "curated_links_first",
            "curated_arxiv_ids": list(curated_links(w)),
            "legacy_arxiv_id_field": w.get('arxiv_id'),     # kept for audit; NOT authoritative
            "locked_by_human": bool(prev.get('locked_by_human')) if prev else False,
            "needs_human_review": (d.get('resolution_confidence') or 0) < 0.75
                                   or flag in ('no_defining_paper', 'no_candidates'),
        })
        if prev: updated += 1
        else: added += 1
        reg[b] = rec

    # backfill verified arXiv id from paperId (v3 records paperId, not arxiv)
    ax = paperid_to_arxiv([r.get('paperId') for r in reg.values() if r.get('status') == 'resolved'])
    for r in reg.values():
        if r.get('status') == 'resolved' and not r.get('arxiv'):
            r['arxiv'] = ax.get(r.get('paperId'))

    json.dump(reg, open(REG, 'w'), ensure_ascii=False, indent=1)
    st = {}
    for r in reg.values(): st[r.get('status')] = st.get(r.get('status'), 0) + 1
    mismatch = [r for r in reg.values()
                if r.get('status') == 'resolved' and r.get('legacy_arxiv_id_field')
                and r.get('arxiv') and r['legacy_arxiv_id_field'] != r['arxiv']]
    print(f"registry -> {REG}")
    print(f"  {added} added, {updated} updated, {skipped_locked} skipped (human-locked)")
    print(f"  total {len(reg)} | status: {st}")
    print(f"  needs_human_review: {sum(1 for r in reg.values() if r.get('needs_human_review'))}")
    print(f"  legacy arxiv_id DISAGREED with verified identity: {len(mismatch)}  <-- the bad-metadata count")
    if '--report' in sys.argv:
        for r in mismatch[:25]:
            print(f"    {r['benchmark'][:34]:36} legacy={r['legacy_arxiv_id_field']} -> verified={r['arxiv']} ({r.get('defining_paper_title') or ''})".rstrip())

if __name__ == "__main__":
    main()
