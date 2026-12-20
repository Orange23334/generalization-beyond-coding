#!/usr/bin/env python3
r"""Add back the rows a re-extraction recovered, and change nothing else.

`_audit_t1_v3.py --stage extract` rebuilds a record from the paper. That is the right thing when
the record is being built and the wrong thing when the goal is to recover ONE row: re-extracting
to pull one paper out of `dropped_rows` also re-judges the rows already there, and some of them
can land differently. A verified result should not move because a different row was being
rescued.

So the re-extraction becomes a SOURCE of candidate rows rather than a replacement record:

    base      the record as it was. Every row kept exactly, every field untouched.
    recovered a row from the re-extracted record whose paper is in `base["dropped_rows"]` and has
              no row in `base["leaderboard"]` -- i.e. the extractor previously found this paper,
              found no number in it, and now has one.
    dropped   the entries for papers that were recovered are removed; the rest stay.

Nothing else crosses over. A row the re-extraction judged DIFFERENTLY is not copied, a row it
deleted is not deleted here, and a paper it discovered that was never in `dropped_rows` is not
added -- that would be new extraction, not recovery, and it is a separate decision with its own
evidence.

    python merge_recovered_rows.py BASE.json AFTER.json            # dry run
    python merge_recovered_rows.py BASE.json AFTER.json --apply    # writes AFTER's path
"""
import json, sys


def recover(base, after):
    """Return (merged_record, recovered_rows, note). `base` is never mutated."""
    out = json.loads(json.dumps(base))
    have = {str(r.get("arxiv") or "").strip() for r in (base.get("leaderboard") or [])}
    have.discard("")
    dropped = base.get("dropped_rows") or []
    droppable = {str(d.get("arxiv") or "").strip() for d in dropped}
    droppable.discard("")

    rec = []
    for r in (after.get("leaderboard") or []):
        ax = str(r.get("arxiv") or "").strip()
        if not ax or ax in have or ax not in droppable:
            continue
        r = json.loads(json.dumps(r))
        r["recovered_from_dropped"] = True
        rec.append(r)
        have.add(ax)

    got = {str(r.get("arxiv")) for r in rec}
    out["leaderboard"] = (base.get("leaderboard") or []) + rec
    out["dropped_rows"] = [d for d in dropped if str(d.get("arxiv") or "").strip() not in got]
    out.setdefault("provenance", {})["recovered_rows"] = len(rec)
    note = (f"{len(rec)} recovered from {len(dropped)} dropped; "
            f"{len(base.get('leaderboard') or [])} existing rows untouched")
    return out, rec, note


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        raise SystemExit(__doc__)
    base, after = (json.load(open(p)) for p in args)
    merged, rec, note = recover(base, after)
    print(f"  {str(base.get('benchmark'))[:60]}")
    print(f"    {note}")
    for r in rec:
        print(f"      + {str(r.get('method'))[:34]:36}{str(r.get('score'))[:16]:18}"
              f"{r.get('method_type')}  {r.get('arxiv')}")
    lost = ({str(r.get('arxiv')) for r in (base.get('leaderboard') or [])}
            - {str(r.get('arxiv')) for r in (after.get('leaderboard') or [])})
    if lost:
        print(f"    (the re-extraction had dropped {len(lost)} existing row(s); kept)")
    if "--apply" in sys.argv:
        json.dump(merged, open(args[1], "w"), ensure_ascii=False, indent=1)
        print(f"    written to {args[1]}")
    else:
        print("    dry run; pass --apply to write")


if __name__ == "__main__":
    main()
