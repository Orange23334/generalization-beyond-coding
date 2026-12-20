#!/usr/bin/env python3
"""Answer questions the corpus cannot settle, using the web, without taking the answer on trust.

The audit records "unclear" in several places, and one class of those is not about what a paper
says -- it is about what something IS. Is `OSWorld-G` the same benchmark as OSWorld? Is `tau2-Bench`
a new version or a different environment? Nothing in a citing paper explains that; papers assume
their readers know. Left unresolved, such names corrupt data: rows measured on one benchmark are
attributed to the other.

The search itself is delegated: a hosted-search model picks better queries than a fixed list.

What is NOT delegated is believing it. A hosted search can return a wrong number with a mismatched
name and a real URL, which is the most dangerous shape an answer can have. So every claim is
re-fetched from the URL it cites and the quote must be found in OUR copy of that page. A claim that
cannot survive that is discarded, not downgraded.

Deliberately narrow. This answers closed questions -- ones a single sentence can settle. It must
not be used for "what is the highest score" or "what benchmarks exist in this field": a quote
proves a fact was found, never that nothing was missed, and those questions need an enumerable
source instead.
"""
import os, re, sys, json, time, html, hashlib, datetime, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter

import config
D = config.D
sys.path.insert(0, str(config.HERE))
from _audit_t1_v3 import quote_in                                    # noqa: E402
from fulltext_lib import fulltext                                    # noqa: E402

BASE = config.BASE
MODEL = config.MODEL.split("/")[-1]      # the Responses API takes the bare model name
KEYS = config.api_keys()
UA = {"User-Agent": "Mozilla/5.0 (compatible; benchmark-audit/1.0)"}
VERSION = "rx4"   # rx4: quote-as-query fallback; refusal separated from failed verification
CACHE = f"{D}/_external_resolutions.json"

# Formats that are data, not prose. Quote-checking a binary is meaningless.
BINARY = re.compile(r'\.(xlsx|xls|parquet|zip|tar|gz|pdf|db|sqlite|npy|pkl)(\?|$)', re.I)
OPENREVIEW = re.compile(r'openreview\.net', re.I)

ASK = """{question}

Context from our own corpus: {context}

Search the web and answer. Requirements:

- Quote ONE sentence, verbatim, from a page you actually opened, that settles the question. It
  will be checked against an independent fetch of that page, so paraphrase fails.
- Give the exact URL that sentence came from. Not a search-results page, not a homepage -- the
  page carrying the sentence.
- If nothing you find settles it, say so. "unresolved" is a correct answer and is preferred over
  a plausible guess; a wrong answer here silently corrupts a downstream leaderboard.

Return ONLY JSON:
{{"verdict": "{verdicts}",
  "quote": string|null,
  "url": string|null,
  "reason": string}}"""


def hosted_search(prompt, timeout=240):
    """One Responses-API call with the hosted web_search tool. Returns (text, [urls it opened])."""
    config.require_endpoint()
    config.api_key()
    last = None
    for k in KEYS * 2:
        try:
            req = urllib.request.Request(
                f"{BASE}/responses",
                data=json.dumps({"model": MODEL, "tools": [{"type": "web_search"}],
                                 "input": prompt}).encode(),
                headers={"Authorization": f"Bearer {k}", "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=timeout))
            text, urls = "", []
            for o in (d.get("output") or []):
                if o.get("type") == "message":
                    for c in (o.get("content") or []):
                        text += str(c.get("text") or "")
                elif "search" in str(o.get("type")):
                    a = o.get("action") or {}
                    if a.get("url"):
                        urls.append(a["url"])
            return text, urls
        except Exception as e:
            last = str(e)[:120]
    raise RuntimeError(f"hosted search failed: {last}")


def canonical(url):
    """Rewrite a URL to the form that actually serves the text.

    A GitHub `blob/` link returns an HTML viewer whose markdown is wrapped in page furniture, and
    an arXiv `.pdf` link returns a PDF. The sentence may really be on the page the model cited;
    fetching the wrong representation of it would record the model as unverifiable.
    """
    u = url or ""
    m = re.match(r'https?://github\.com/([^/]+)/([^/]+)/blob/(.+)$', u)
    if m:
        return f"https://raw.githubusercontent.com/{m.group(1)}/{m.group(2)}/{m.group(3)}"
    m = re.match(r'https?://arxiv\.org/pdf/(\d{4}\.\d{4,5})', u)
    if m:
        return f"https://arxiv.org/abs/{m.group(1)}"
    return u


def pdf_text(url, timeout=90):
    """A PDF is not prose to a text fetcher, but it is prose: once parsed, a claim whose citation
    points at a .pdf can be verified like any other."""
    try:
        import io
        from pypdf import PdfReader
        raw = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
        if raw[:5] != b"%PDF-":
            return None                       # a login wall or an HTML page wearing a .pdf suffix
        return re.sub(r'\s+', ' ', " ".join((p.extract_text() or "")
                      for p in PdfReader(io.BytesIO(raw)).pages[:30]))
    except Exception:
        return None


def fetch_text(url, timeout=45):
    """Our own copy of the page. Returns (text, status). Binary formats are refused, not parsed."""
    url = canonical(url)
    if re.search(r'\.pdf(\?|$)', url, re.I):
        t = pdf_text(url)
        return (t, "ok_pdf") if t else (None, "pdf_unparseable")
    if BINARY.search(url or ""):
        return None, "binary_not_prose"
    try:
        raw = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
    except urllib.error.HTTPError as e:
        return None, f"http_{e.code}"
    except Exception as e:
        return None, f"fetch_failed:{type(e).__name__}"
    t = raw.decode("utf-8", "ignore")
    t = re.sub(r'<(script|style|noscript)[^>]*>.*?</\1>', ' ', t, flags=re.S | re.I)
    t = html.unescape(re.sub(r'<[^>]+>', ' ', t))
    return re.sub(r'[ \t]+', ' ', t).strip(), "ok"


def arxiv_abs(url):
    """arXiv HTML pages are JS-heavy; the abstract API is plain text and always works."""
    m = re.search(r'arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})', url or "")
    if not m:
        return None
    try:
        x = urllib.request.urlopen(
            f"http://export.arxiv.org/api/query?id_list={m.group(1)}", timeout=40).read().decode()
        return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', x)))
    except Exception:
        return None


def resolve(question, entity, context, verdicts):
    """Ask, then verify the answer against our own fetch. Never returns an unverified verdict."""
    rec = {"version": VERSION, "entity": entity, "question": question,
           "retrieved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    try:
        text, opened = hosted_search(ASK.format(question=question, context=context,
                                                verdicts="|".join(verdicts + ["unresolved"])))
    except Exception as e:
        return {**rec, "verdict": "unresolved", "why": str(e)[:120]}
    try:
        o = json.loads(re.search(r'\{.*\}', text, re.S).group(0))
    except Exception:
        return {**rec, "verdict": "unresolved", "why": "unparseable reply"}
    rec.update({"claimed_verdict": o.get("verdict"), "quote": o.get("quote"),
                "url": o.get("url"), "reason": o.get("reason"), "pages_opened": opened[:8]})
    if o.get("verdict") in (None, "unresolved") or not o.get("quote"):
        # A refusal is not a verification failure: the model may correctly decline to classify a
        # candidate that is not a benchmark at all. Kept apart so the two rates can be read
        # separately.
        return {**rec, "verdict": "unresolved", "outcome": "model_declined",
                "why": "model did not settle it"}
    # Verify against OUR fetch of the cited page, plus any page it opened, plus the arXiv abstract.
    tried = []
    # A verbatim sentence is the most searchable thing there is, so when the model gives a quote
    # but no usable URL -- or the URL it gives does not carry it -- the sentence can be used to
    # find its own source. This does not take the model's word for anything: whatever page comes
    # back is fetched by us and the quote checked against it exactly as before.
    for u in [o.get("url")] + [u for u in opened if u != o.get("url")]:
        if not u:
            continue
        body, st = fetch_text(u)
        if not body and OPENREVIEW.search(u):
            # openreview.net returns a JS shell and its API may refuse the request, so a claim
            # cited to it can only be checked through the paper's arXiv copy, if it has one.
            # Recorded as a limit, not as the model's fault.
            st += "+openreview_unfetchable"
        tried.append({"url": u, "status": st, "chars": len(body or "")})
        if body and quote_in(o["quote"], body):
            return {**rec, "verdict": o["verdict"], "verified_against": u,
                    "page_sha1": hashlib.sha1(body.encode()).hexdigest()[:16], "tried": tried}
        # An arXiv abs page carries the abstract only. A sentence from section 4 is not on it, so
        # fall through to the cached full text, which the pipeline already fetches for every
        # paper it audits.
        m = re.search(r'arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})', u)
        if m:
            body_ft = fulltext(m.group(1))
            if body_ft and quote_in(o["quote"], body_ft):
                tried[-1]["status"] += "+arxiv_fulltext"
                return {**rec, "verdict": o["verdict"], "verified_against": u + " (full text)",
                        "page_sha1": hashlib.sha1(body_ft.encode()).hexdigest()[:16], "tried": tried}
        ab = arxiv_abs(u)
        if ab and quote_in(o["quote"], ab):
            tried[-1]["status"] += "+arxiv_api"
            return {**rec, "verdict": o["verdict"], "verified_against": u + " (arXiv API)",
                    "page_sha1": hashlib.sha1(ab.encode()).hexdigest()[:16], "tried": tried}
    # Last resort: search for the sentence itself.
    try:
        t2, opened2 = hosted_search(
            f'Find the page containing this exact sentence and give only its URL as JSON '
            f'{{"url": string|null}}:\n\n"{str(o["quote"])[:300]}"')
        u2 = (json.loads(re.search(r'\{.*\}', t2, re.S).group(0)) or {}).get("url")
        for u in ([u2] if u2 else []) + [x for x in opened2 if x not in (o.get("url"),)]:
            if not u:
                continue
            body, st = fetch_text(u)
            tried.append({"url": u, "status": st + "+quote_search", "chars": len(body or "")})
            if body and quote_in(o["quote"], body):
                return {**rec, "verdict": o["verdict"], "verified_against": u + " (found by quote)",
                        "page_sha1": hashlib.sha1(body.encode()).hexdigest()[:16], "tried": tried}
    except Exception:
        pass
    # The claim did not survive. Keep it, labelled, so the failure rate is measurable.
    return {**rec, "verdict": "unresolved", "outcome": "quote_unverifiable",
            "why": "quote not found in our fetch of the cited page", "tried": tried}


VERDICTS = ["same_benchmark", "different_benchmark", "subset_of_it", "not_a_benchmark"]


def main():
    have = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    jobs = []
    if "--selftest" in sys.argv:
        jobs = [("Is \"OSWorld-G\" the same benchmark as OSWorld (arXiv 2404.07972, the computer-use "
                 "desktop agent benchmark), a subset of it, or a different benchmark?", "OSWorld-G",
                 "appears in 5 abstracts of papers citing OSWorld", "different_benchmark"),
                ("Is \"tau2-bench\" the same benchmark as tau-bench (arXiv 2406.12045, Tool-Agent-User "
                 "Interaction), a later version of it, or a different benchmark?", "tau2-bench",
                 "appears in 17 abstracts of papers citing tau-bench", "different_benchmark"),
                ("Is \"OSWorld-Verified\" the same task set as OSWorld (arXiv 2404.07972) under a "
                 "later name, or a different benchmark?", "OSWorld-Verified",
                 "appears in 7 abstracts of papers citing OSWorld", "same_benchmark")]
    else:
        try:
            cands = json.load(open(f"{D}/_variant_candidates.json"))
        except Exception:
            print("no _variant_candidates.json; run find_variants.py --harvest-only first"); return
        for bench, v in cands.items():
            for x in v:
                jobs.append((f"Is \"{x['name']}\" the same benchmark as \"{bench[:60]}\", a subset of "
                             f"it, or a different benchmark?", x["name"],
                             f"appears in {x.get('n_papers')} papers citing it", None))
        lim = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--limit=")), 0)
        if lim:
            jobs = jobs[:lim]
    jobs = [j for j in jobs if have.get(j[1], {}).get("version") != VERSION]
    print(f"{len(jobs)} question(s) to resolve\n")
    if jobs:
        config.require_endpoint()
        config.api_key()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(resolve, q, e, c, VERDICTS): (e, exp) for q, e, c, exp in jobs}
        for fut in as_completed(futs):
            e, exp = futs[fut]
            r = fut.result(); have[e] = r
            mark = "" if exp is None else ("  ✓" if r["verdict"] == exp else f"  ✗ expected {exp}")
            print(f"  {e[:22]:24} {r['verdict']:20}{mark}")
            if r.get("claimed_verdict") and r["verdict"] == "unresolved":
                print(f"      claimed {r['claimed_verdict']} but {r.get('why')}")
            if r.get("verified_against"):
                print(f"      verified against {r['verified_against'][:78]}")
                print(f"      \"{str(r.get('quote'))[:150]}\"")
    json.dump(have, open(CACHE, "w"), indent=1, ensure_ascii=False)
    c = Counter(v.get("verdict") for v in have.values())
    unver = sum(1 for v in have.values() if v.get("claimed_verdict") and v["verdict"] == "unresolved")
    print(f"\n{len(have)} resolved: {dict(c)}")
    print(f"claims the model made that failed our re-fetch: {unver}")
    print(f"-> {CACHE}")


if __name__ == "__main__":
    main()
