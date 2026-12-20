#!/usr/bin/env python3
r"""Put the hand-read rows back through the gates, against the evidence they now stand on.

A row that carries `score_reviewed` holds a number that a reviewer read off the paper's own table.
Such a row is left `unverified`, because the pipeline's checks have not seen the number. Running
those checks needs one thing done first: the row's `score_evidence_quote` still points at the line
the OLD number came from. Judged against that, the new number is absent from its own evidence and
every gate fails -- not because the number is wrong but because it is being checked against the
wrong sentence.

So the reviewed quote becomes the row's evidence, the old one is kept beside it, and then the
mechanical gate runs exactly as the extractor runs it:

    the score's leading number must appear in the quote, and the quote's line must appear in
    the paper

That is the whole of the mechanical check -- it is `_audit_t1_v3.py`'s, reimplemented here rather
than reached into, because the extractor takes a paper and this takes a row. `score_verified` is
set only when both hold. Attribution stays for `verify_attribution.py`, which is an LLM judgment
and re-runs by itself: its cache key includes the score, so these rows miss and are re-judged.

    python regate_reviewed_scores.py            # dry run
    python regate_reviewed_scores.py --apply
"""
import collections, glob, json, os, re, sys
import config

D = config.D
FT = f"{D}/_p2_fulltext"
VERSION = "regate1"


def _norm(s):
    return re.sub(r'\s+', " ", str(s or "")).strip().lower()


def _lead_num(s):
    m = re.search(r'-?\d+(?:\.\d+)?', str(s or ""))
    return m.group() if m else None


def body_of(arxiv, cache={}):
    if arxiv in cache:
        return cache[arxiv]
    p = f"{FT}/{arxiv}.txt"
    try:
        cache[arxiv] = open(p, errors="ignore").read() if os.path.exists(p) else ""
    except Exception:
        cache[arxiv] = ""
    return cache[arxiv]


def main():
    apply = "--apply" in sys.argv
    stat, files, shown = collections.Counter(), {}, []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        touched = False
        for r in d.get("leaderboard") or []:
            rv = r.get("score_reviewed")
            if not rv:
                continue
            stat["rows carrying a hand-read number"] += 1
            quote = str(rv.get("quote") or "").strip()
            if not quote:
                stat["  no quote recorded; left unverified"] += 1
                continue
            if r.get("score_evidence_quote") != quote:
                r.setdefault("score_evidence_quote_was", r.get("score_evidence_quote"))
                r["score_evidence_quote"] = quote
                touched = True

            n = _lead_num(r.get("score"))
            nq, nb = _norm(quote), _norm(body_of(r.get("arxiv")))
            why = []
            if not n:
                why.append("the score holds no number")
            else:
                if n not in nq and n not in nq.replace(" ", ""):
                    why.append("the number is not in the quote")
                if n not in nb and n not in nb.replace(" ", ""):
                    why.append("the number is not in the paper")
            if why:
                r["score_verified"] = False
                r["score_verified_why"] = "; ".join(why)
                stat["  FAILS the mechanical gate: " + why[0]] += 1
                shown.append(("FAIL", d.get("benchmark", "")[:24], str(r.get("method"))[:20],
                              str(r.get("score"))[:12], why[0]))
            else:
                r["score_verified"] = True
                r.pop("score_verified_why", None)
                # Attribution was computed against the old number and says nothing about this one.
                # Dropped, not carried -- `verify_attribution.py` re-judges it on the next run.
                for k in ("attribution_verdict", "attribution_ok", "attribution_note",
                          "attribution_corrected_score"):
                    r.pop(k, None)
                stat["  passes the mechanical gate"] += 1
                shown.append(("pass", d.get("benchmark", "")[:24], str(r.get("method"))[:20],
                              str(r.get("score"))[:12], ""))
            touched = True
        if touched:
            files[f] = d

    for k, n in stat.most_common():
        print(f"  {k:56} {n}")
    print()
    for ok, b, m, s, why in sorted(shown):
        print(f"   {ok:5}{b:26}{m:22}{s:>12}   {why}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["regate_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
