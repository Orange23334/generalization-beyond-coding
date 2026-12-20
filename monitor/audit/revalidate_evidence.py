#!/usr/bin/env python3
"""Recompute the mechanical evidence flags with the current code. No model calls, no cost.

A record's `benchmark_binding_verified` and the per-field `*_verified` flags are not data the model
produced -- they are what `_validate_evidence()` computed from a quote and a source. So they are
only as current as the code that computed them, and nothing in the record says which version that
was. When the quote-matching code changes (for example when `quote_in()` gains a fallback), rows it
rejected before may pass under the same function; the stored flags are then not findings about the
papers but an old behaviour of the code, frozen into the data.

Re-extracting would recompute them, but at the price of asking the model everything again for
answers that have not changed. This recomputes only what code decides, from the quotes already in
the record and the paper text already cached, and leaves every model judgment untouched.

What it does NOT do: it never invents a quote, never changes a score, and never overrides an
`attribution_verdict` -- those are the model's, and a mechanical pass has nothing to say about
them. Rows whose flags change are counted and the before/after is printed, so a silent sweep cannot
pass for a no-op.

    python revalidate_evidence.py            # measure
    python revalidate_evidence.py --apply
"""
import os, sys, json, glob
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _audit_t1_v3 import _validate_evidence, snippets                  # noqa: E402
from fulltext_lib import fulltext                                      # noqa: E402
import config                                                          # noqa: E402

D = config.D

FLAGS = ("benchmark_binding_verified", "metric_verified", "full_set_verified",
         "changed_protocol_verified", "trained_on_benchmark_verified",
         "backbone_verified", "sampling_verified", "score_verified")


def main():
    apply = "--apply" in sys.argv
    only = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    moved, seen, files = Counter(), 0, 0
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if only and only.lower() not in d.get("benchmark", "").lower():
            continue
        lb = d.get("leaderboard") or []
        if not lb or not any("benchmark_binding_quote" in x for x in lb):
            continue
        aliases = [a for a in ([d.get("benchmark")] + (d.get("aliases") or [])) if a]
        excluded = [a for a in (d.get("aliases_excluded") or []) if a]
        subsets = [a for a in (d.get("subsets") or []) if a]
        bodies, touched = {}, False
        for x in lb:
            ax = x.get("arxiv")
            if ax not in bodies:
                t = fulltext(ax) if ax else None
                # The same context the extractor was shown. Validating against the whole paper
                # instead would pass quotes the extractor could not have seen, which is a
                # different (and false) claim about what was verified.
                bodies[ax] = snippets(t, aliases[:4]) if t else ""
            before = {k: x.get(k) for k in FLAGS}
            _validate_evidence(x, bodies[ax], aliases, excluded, subsets)
            seen += 1
            for k in FLAGS:
                if before[k] != x.get(k):
                    moved[f"{k}: {before[k]} -> {x.get(k)}"] += 1
                    touched = True
        if touched and apply:
            d.setdefault("provenance", {})["evidence_revalidated"] = True
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
            files += 1
    print(f"{seen} rows re-validated")
    if not moved:
        print("  nothing changed -- the stored flags already match the current code")
    for k, v in moved.most_common(12):
        print(f"   {k:56} {v}")
    print(f"\n{'written to ' + str(files) + ' records' if apply else 'dry run; pass --apply to write'}")


if __name__ == "__main__":
    main()
