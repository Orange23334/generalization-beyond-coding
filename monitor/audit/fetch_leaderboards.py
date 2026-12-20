#!/usr/bin/env python3
"""Read published leaderboards, as a check on results derived only from papers.

Everything else in this audit comes from papers that cite the benchmark. That misses whatever a
public leaderboard holds and no paper has written up yet -- typically the newest closed models,
which appear on a leaderboard months before anything cites them. The catalog carries such a URL
(`sota_url`) for many benchmarks; this script reads those pages.

What these entries are for, and are not for:

  they ARE   the published ceiling -- the strongest number anyone reports, which is what a
             "can Codex do this" claim has to be honest about, and a way to notice that the
             paper-derived leaderboard has missed something;
  they are   a comparator. A closed model's leaderboard row cannot be re-run, cannot be matched
  NOT        on conditions, and usually states no protocol. It never enters the comparator
             ranking, and the field `provenance` keeps the two apart permanently.

A leaderboard is a live page, so a number taken from one is only a fact together with the date it
was taken and the page it came from. Both are recorded, along with a hash of the text that was
read, so a later disagreement can be traced to the page changing.

Scope: the curated URLs of benchmarks already audited; with `--readmes` also the README of each
benchmark's own repository. Coverage is reported as it is -- many leaderboards render client-side
and a plain fetch returns an empty shell, which is a fact about this fetcher's reach, not about
the benchmark.
"""
import os, re, sys, json, glob, html, hashlib, datetime, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import litellm
import config

litellm.drop_params = True
D = config.D
sys.path.insert(0, str(config.HERE))
from _audit_t1_v3 import quote_in                             # noqa: E402
BASE = config.BASE
STRONG = config.MODEL
KEYS = config.api_keys()
UA = {"User-Agent": "Mozilla/5.0 (compatible; benchmark-audit/1.0)"}
VERSION = "lb1"

PAPER_HOSTS = ("arxiv.org", "aclanthology.org", "openreview.net", "nature.com", "chemrxiv.org",
               "pmc.ncbi.nlm.nih.gov", "biorxiv.org", "sciencedirect.com", "springer.com",
               "ceur-ws.org", "dl.acm.org", "ieee.org")

P = """Benchmark: "{bench}"
This text was fetched from {url} on {date}, a page that hosts a leaderboard for it.

PAGE TEXT:
{page}

Extract the leaderboard entries: the systems ranked on this benchmark and their scores.

Only entries that are ON THIS BENCHMARK. A page often lists several benchmarks or several splits;
take the section for this one. If the page has no leaderboard for it -- a landing page, a
navigation shell, an empty client-side placeholder -- say so with an empty list.

Every entry needs the exact line it came from. A number without the line it was read from cannot
be checked later, and this page will change.

Return ONLY JSON:
{{"has_leaderboard": bool,
  "metric": string|null,             // the metric the page ranks on, as the page writes it
  "as_of": string|null,              // any date the page itself states for the standings
  "entries": [
    {{"rank": int|null,
      "system": string,              // the model or system name as written
      "score": string,               // as written, units included
      "quote": string,               // the EXACT line from the page text above
      "is_model_only": bool          // true for a bare LLM/API, false for an agent/system
    }}
  ]}}"""


def llm(prompt, maxtok=2600):
    last = None
    for k in KEYS * 3:
        try:
            return litellm.completion(model=STRONG, api_key=k, api_base=BASE, timeout=240,
                                      messages=[{"role": "user", "content": prompt}],
                                      max_tokens=maxtok).choices[0].message.content
        except Exception as e:
            last = str(e)
    raise RuntimeError(f"LLM failed: {last[:150]}")


def fetch(url, timeout=45):
    try:
        raw = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
    except urllib.error.HTTPError as e:
        return None, f"http_{e.code}"
    except Exception as e:
        return None, f"fetch_failed: {type(e).__name__}"
    try:
        t = raw.decode("utf-8", "ignore")
    except Exception:
        return None, "decode_failed"
    # Scripts and styles carry no standings but plenty of digits, and a client-side page is mostly
    # script -- stripping them first is also how the empty-shell case becomes visible.
    t = re.sub(r'<(script|style|noscript)[^>]*>.*?</\1>', ' ', t, flags=re.S | re.I)
    t = html.unescape(re.sub(r'<[^>]+>', ' ', t))
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n\s*\n+', '\n', t)
    return t.strip(), "ok"


def looks_empty(t):
    """A client-rendered page returns furniture and no standings."""
    return (not t) or len(t) < 800 or len(re.findall(r'\d+\.\d+|\d+%', t)) < 3


def one(bench, url):
    page, st = fetch(url)
    rec = {"benchmark": bench, "url": url, "fetch_status": st, "version": VERSION,
           "retrieved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    if st != "ok":
        return rec
    rec["page_sha1"] = hashlib.sha1(page.encode()).hexdigest()[:16]
    rec["page_chars"] = len(page)
    if looks_empty(page):
        rec["fetch_status"] = "empty_or_client_rendered"
        return rec
    body = page[:26000]
    o = None
    for _ in range(2):
        try:
            o = json.loads(re.search(r'\{.*\}', llm(P.format(
                bench=bench, url=url, date=rec["retrieved_at"][:10], page=body)), re.S).group(0))
            break
        except Exception:
            pass
    if not o:
        rec["fetch_status"] = "parse_failed"
        return rec
    ents = []
    for e in (o.get("entries") or []):
        if not isinstance(e, dict) or not e.get("system") or not e.get("score"):
            continue
        # Same rule as everywhere else: the quote must be in the text we actually read.
        e["quote_verified"] = quote_in(e.get("quote"), body)
        ents.append(e)
    rec.update({"has_leaderboard": bool(o.get("has_leaderboard") and ents),
                "metric": o.get("metric"), "as_of": o.get("as_of"),
                "entries": ents, "n_verified": sum(1 for e in ents if e["quote_verified"])})
    return rec


def main():
    wd = {x["benchmark"]: x for x in json.load(open(f"{D}/_website_data.json"))}
    audited = set()
    for f in glob.glob(f"{D}/_v3_audit/*.json"):
        try: audited.add(json.load(open(f))["benchmark"])
        except Exception: pass
    only_evidenced = "--evidenced" in sys.argv
    if only_evidenced:
        audited = set()
        for f in glob.glob(f"{D}/_v3_audit/*.json"):
            try: d = json.load(open(f))
            except Exception: continue
            lb = d.get("leaderboard") or []
            if lb and "citation_anchor" in lb[0]:
                audited.add(d["benchmark"])
    jobs = []
    for b, x in wd.items():
        u = str(x.get("sota_url") or "")
        if not u.startswith("http") or b not in audited:
            continue
        if any(h in u for h in PAPER_HOSTS):
            continue                       # a paper, already covered by the citation sweep
        jobs.append((b, u))

    # A benchmark's OWN repository README is a leaderboard when it carries one, and it is the
    # most official one there is. Few benchmarks have a `sota_url` that is not a paper, while
    # many have a GitHub URL; `--readmes` reads those too.
    if "--readmes" in sys.argv:
        seen = {b for b, _ in jobs}
        for b, x in wd.items():
            if b in seen or b not in audited:
                continue
            urls = [str(x.get("github") or x.get("homepage_or_repo") or "")] + \
                   [str(s) for s in (x.get("sources") or []) if isinstance(s, str)]
            gh = next((u for u in urls if "github.com/" in u), None)
            if not gh:
                continue
            owner_repo = "/".join(gh.split("github.com/")[-1].strip("/").split("/")[:2])
            if not owner_repo or "/" not in owner_repo:
                continue
            # raw, not the rendered page: the HTML is mostly chrome and `looks_empty` rejects it.
            jobs.append((b, f"https://raw.githubusercontent.com/{owner_repo}/HEAD/README.md"))
    path = f"{D}/_leaderboard_pages.json"
    have = json.load(open(path)) if os.path.exists(path) else {}
    jobs = [(b, u) for b, u in jobs if have.get(b, {}).get("version") != VERSION]
    print(f"{len(jobs)} curated leaderboard pages to read "
          f"({'audited-with-evidence only' if only_evidenced else 'all audited'})\n")
    config.require_endpoint()
    config.api_key()
    with ThreadPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(one, b, u) for b, u in jobs]):
            r = fut.result(); have[r["benchmark"]] = r
            if r.get("has_leaderboard"):
                top = (r["entries"] or [{}])[0]
                print(f"  ✓ {r['benchmark'][:30]:32} {len(r['entries']):3} entries "
                      f"({r['n_verified']} quoted)  top: {str(top.get('system'))[:24]} "
                      f"{str(top.get('score'))[:10]}")
            else:
                print(f"  · {r['benchmark'][:30]:32} {r['fetch_status']}")
    json.dump(have, open(path, "w"), indent=1, ensure_ascii=False)
    c = Counter(v.get("fetch_status") if not v.get("has_leaderboard") else "leaderboard_read"
                for v in have.values())
    print(f"\n{len(have)} pages: {dict(c)}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
