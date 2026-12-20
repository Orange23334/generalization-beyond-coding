#!/usr/bin/env python3
r"""Rows whose "score" is how much a system improved, not what it scored.

    "average F1 improves by 14.2% (HotpotQA +9.7%, 2Wiki +23.5%, ...)"
    "14% relative improvements"

Stored in the score field, such a string passes every other gate. But 14.2 is not a score. It is a
difference between two scores, neither of which is in the record, and putting it in a column next
to absolute numbers makes the weakest system on the benchmark look like the strongest or the
reverse, depending on which way the paper happened to phrase it.

Nothing here is a judgment about the paper. A sentence saying a system *improved by* N is a true
sentence; it is just not an answer to "what did it score", and the extractor stored it as one.

The rule is narrow on purpose. `improves by 14.2%` and `14% relative improvements` are certain.
`achieves 62.6%, a 5-point gain` is NOT matched, because it does contain the absolute number and
throwing it away would cost a real row. So: an explicit relative marker, and no leading absolute
value that the marker is not attached to.

Refuted rather than deleted, with the reason on the row, because a reader has to be able to see
that the paper does report on this benchmark and that what it reports could not be used.

    python refute_relative_scores.py            # dry run
    python refute_relative_scores.py --apply
"""
import collections, glob, json, os, re, sys
import config

D = config.D
VERSION = "rel1"

# An explicit statement that the number is a DIFFERENCE.
RELATIVE = re.compile(
    r'\brelative\s+(?:improvement|gain|increase|reduction)'
    r'|\bimprov\w*\s+(?:by|of|over|from)\b'
    r'|\bincreas\w*\s+(?:by|of)\b'
    r'|\b(?:gain|gains|increase|improvement|boost|uplift)\s+of\b'
    r'|\breduc\w*\s+(?:by|of)\b'
    r'|\boutperform\w*\s+\w+\s+by\b'
    r'|\bhigher\s+than\b.*\bby\b'
    r'|\bpoints?\s+(?:above|over|better)\b',
    re.I)

# A bare `+12.4` is a delta ONLY on a measure that cannot be signed. Accuracy, F1, exact match,
# success rate, pass@k and nDCG live in [0, 1] or [0, 100] and are never written with a leading
# plus. A RETURN, a gain, a correlation and a score change legitimately are: a metric such as
# `P1 Return (%)` has `+25.32`-shaped absolute values.
SIGNED_OK_NEVER = re.compile(r'\b(?:accuracy|acc\b|f1|exact[- ]?match|em\b|success[- ]?rate|'
                             r'pass@?\d*|ndcg|recall|precision|bleu|rouge|meteor|win[- ]?rate|'
                             r'solve[d]?[- ]?rate|completion[- ]?rate)\b', re.I)
SIGNED_OK_ALWAYS = re.compile(r'\b(?:return|gain|gains|change|delta|shift|rho|correlation|'
                              r'improvement|difference|margin|elo|reward|profit|loss)\b', re.I)
BARE_SIGNED = re.compile(r'^\s*[+\u2212]\s*\d+(?:\.\d+)?\s*%?\s*$')


def bare_delta(score, metric):
    """`+12.4` on a measure that is never written with a sign."""
    if not BARE_SIGNED.match(str(score or "")):
        return False
    m = str(metric or "")
    if SIGNED_OK_ALWAYS.search(m):
        return False
    return bool(SIGNED_OK_NEVER.search(m))

# `62.6% EM, a 5-point gain over X` -- an absolute value with a relative remark attached -- is a
# row worth keeping, so a string that OPENS with a number can be excused. But in
# `14% relative improvements` the leading number IS the improvement, so the excuse requires a
# second number: a string whose only number is the relative one cannot use it.
LEADS_ABS = re.compile(r'^\s*[<>~≈]?\s*\d+(?:\.\d+)?\s*%?\s*(?:$|[,;/)\s])')
TWO_NUMS = re.compile(r'\d.*?\d', re.S)


# A word that makes the number before it a DIFFERENCE rather than a value, whatever comes between.
# `10% OSR improvement` names a metric and is still relative; the metric name does not save it.
DELTA_WORD = re.compile(r'\b(?:improvement|improvements|improves?|improved|gain|gains|increase|'
                        r'increased|relative|reduction|better|higher|lower|over|above|versus|vs)\b',
                        re.I)

# What a sentence looks like when it states a value rather than a difference.
ABSOLUTE_VERB = re.compile(r'\b(?:achiev\w*|scor\w*|reach\w*|attain\w*|obtain\w*|report\w*|'
                           r'yield\w*\s+(?:an?\s+)?\d|of\s+\d)\b', re.I)


def excused(s):
    """An absolute value first, with the improvement said about something else.

    Written for `62.6% EM, a 5-point gain over the baseline`. Strings such as
    `14% relative improvements` or `10% OSR improvement`, where the leading number IS the
    difference, must not be excused. The rule is kept narrow rather than deleted: over-refuting is
    recoverable while silently dropping a good row is not.
    """
    if not LEADS_ABS.match(s) or not TWO_NUMS.search(s):
        return False
    m = re.match(r'^\s*[<>~≈]?\s*\d+(?:\.\d+)?\s*%?\s*[A-Za-z@\d]{0,8}', s)
    if DELTA_WORD.search(s[m.end():m.end() + 30]):
        return False
    # And the string has to say somewhere that a value was REACHED, not just that a difference
    # exists. A wider window above is not the answer: `8.15%/10.48% (GPT-5.4), ... relative
    # gains` puts its delta word 76 characters in, and each widening risks refuting a genuine
    # `62.6% EM, ... over the baseline`. An absolute claim states itself.
    return bool(ABSOLUTE_VERB.search(s))


def main():
    apply = "--apply" in sys.argv
    stat, hits, files = collections.Counter(), [], {}
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        for r in d.get("leaderboard") or []:
            s = str(r.get("score") or "")
            if not s or not re.search(r'\d', s):
                continue
            if not (RELATIVE.search(s) or bare_delta(s, r.get("metric"))):
                continue
            stat["score field states a difference, not a value"] += 1
            if excused(s):
                # An absolute value first, with the improvement as a remark about something else.
                stat["  ...but it opens with an absolute value; left alone"] += 1
                continue
            if r.get("score_rejected") or r.get("relative_score_refuted"):
                continue
            r["relative_score_refuted"] = {
                "was": s,
                "why": ("this is how much the system improved, not what it scored — a difference "
                        "between two numbers, neither of which this row holds"),
                "version": VERSION,
            }
            r["score_rejected"] = (
                f"the extracted score is a relative improvement, not a result: {s[:120]!r}")
            r["score_verified"] = False
            hits.append((d.get("benchmark", "")[:26], str(r.get("method"))[:22], s[:78]))
            files[f] = d
            stat["REFUTED"] += 1

    for k, v in stat.most_common():
        print(f"  {k:56} {v}")
    print(f"\n{len(hits)} rows refuted:\n")
    for b, m, s in hits[:40]:
        print(f"   {b:28}{m:24}{s}")
    if len(hits) > 40:
        print(f"   ... and {len(hits)-40} more")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["relative_score_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\nwritten to {len(files)} records")
    else:
        print("\ndry run; pass --apply to write")


if __name__ == "__main__":
    main()
