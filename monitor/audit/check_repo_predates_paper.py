#!/usr/bin/env python3
r"""A repository whose last commit predates the paper, re-judged with that fact in hand.

Search hands back a namesake for any short acronym, and the judge that scored the repository was
asked whether it implements the method, not whether it could be about the same subject at all. A
repository last pushed long before the paper that reports the method may be such a name collision.

What this is NOT is a date rule. `r.arxiv` is the paper that REPORTS the row, not the paper that
introduced the method -- a recent survey evaluating an older method points at that method's older
repository, and that is correct. So the date is evidence handed to the judge, not the verdict:

    is this repository an implementation of this method, or an unrelated project sharing a name?

Every fact needed is already on the record -- the repository's own self-description was stored
beside the verdict -- so this costs no GitHub calls and no re-probing.

    python check_repo_predates_paper.py --estimate
    python check_repo_predates_paper.py --apply
"""
import os, re, sys, json, glob, time, hashlib, threading, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import litellm
import config

litellm.drop_params = True
D = config.D
VERSION = "rpp1"
LLMC = f"{D}/_llm_cache"
GW = config.api_keys()
BASE = config.BASE
MINI = config.MODEL_SMALL
_lk = threading.Lock(); _gk = [0]; usage = [0, 0]


def _ck(*p):
    return hashlib.sha1("||".join(str(x) for x in p).encode()).hexdigest()[:20]


def cache_get(k):
    try:
        return json.load(open(f"{LLMC}/{k}.json"))
    except Exception:
        return None


def cache_put(k, v):
    try:
        json.dump(v, open(f"{LLMC}/{k}.json", "w"), ensure_ascii=False)
    except Exception:
        pass


def llm(prompt, maxtok=320):
    last = None
    for a in range(5):
        with _lk:
            k = GW[_gk[0] % len(GW)]; _gk[0] += 1
        try:
            r = litellm.completion(model=MINI, api_key=k, api_base=BASE, timeout=90,
                                   messages=[{"role": "user", "content": prompt}],
                                   max_tokens=maxtok)
            with _lk:
                usage[0] += r.usage.prompt_tokens; usage[1] += r.usage.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            last = str(e); time.sleep(min(2 ** a, 20))
    raise RuntimeError(str(last)[:80])


def jparse(s):
    m = re.search(r"\{.*\}", str(s or ""), re.S)
    try:
        return json.loads(m.group()) if m else None
    except Exception:
        return None


P = """A repository was credited as the implementation of a method. Its last commit is {months}
months BEFORE the paper reporting that method appeared. Decide whether it is really that method's
repository.

  method:            {method}
  paper reporting it: {paper}  (first appeared {pmonth})
  repository:        {repo}  (last commit {cmonth})
  the repository describes itself as:
    "{desc}"

Two innocent explanations exist and you must not rule them out by the date alone:

  - the METHOD is older than the paper reporting it. A survey or a new benchmark evaluates systems
    that already existed, and their repositories are correspondingly old. This is common and fine.
  - the repository is genuine and simply abandoned after publication.

And one that is not innocent: a search for a short name returns a popular project that happens to
share it -- `WAREX` returning a Java WAR-file executor, `RARE` returning an iOS layout library.
The repository's own description is what tells these apart: an implementation of the method is
ABOUT the same subject as the method.

Answer from the description, not from the name.

Reply with JSON only:
{{"verdict": "this method's repository" | "unrelated project sharing the name" | "cannot tell",
  "quote": "<the words in the description that decided it, copied exactly>",
  "why": "<one sentence>"}}"""


def judge(method, paper, repo, desc, pmonth, cmonth, months):
    ck = _ck("repopred", VERSION, method, repo, desc[:200])
    got = cache_get(ck)
    if got is None:
        try:
            got = jparse(llm(P.format(method=method[:80], paper=paper[:110], repo=repo,
                                      desc=desc[:400], pmonth=pmonth, cmonth=cmonth,
                                      months=months))) or {}
        except Exception:
            return None
        if got.get("verdict"):
            cache_put(ck, got)
    return got


def paper_month(r):
    a = str(r.get("arxiv") or "")
    if len(a) >= 5 and a[:4].isdigit():
        yy, mm = int(a[:2]), int(a[2:4])
        if 1 <= mm <= 12:
            return f"20{yy:02d}-{mm:02d}"
    return None


# A repository with no README, no description, no stored evidence of any kind, whose last commit
# is more than this many months before the paper. Both halves are needed. The gap alone is not a
# defect -- an older BASELINE legitimately points at its own original repository, and a gap of
# one month means nothing. The missing description alone is not a defect either; plenty of
# correct repositories ship no README.
#
# Together they are, and the judge cannot reach them: it is required to QUOTE the description
# before it may say "unrelated", so an empty description makes that verdict unreachable by
# construction. Two years is where a name collision stops being explainable by a slow release.
BLIND_GAP_MONTHS = 24


def main():
    apply = "--apply" in sys.argv
    jobs, rows_by_pair, files = {}, collections.defaultdict(list), {}
    blind = []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        for r in d.get("leaderboard") or []:
            if r.get("repro_repo_verdict") not in ("R1", "R2"):
                continue
            repo, pushed = r.get("repro_repo_url"), str(r.get("repro_repo_pushed_at") or "")
            pm = paper_month(r)
            if not repo or len(pushed) < 7 or not pm:
                continue
            cm = pushed[:7]
            months = (int(pm[:4]) * 12 + int(pm[5:7])) - (int(cm[:4]) * 12 + int(cm[5:7]))
            if months <= 0:
                continue
            desc = str(r.get("repro_repo_evidence") or "").strip()
            if (not desc or desc == "None") and months > BLIND_GAP_MONTHS:
                blind.append((f, d, r, months))
                continue
            key = (str(r.get("method") or "").strip(), repo)
            rows_by_pair[key].append((f, d, r))
            if key not in jobs or months > jobs[key]["months"]:
                jobs[key] = {"method": key[0], "repo": repo, "paper": str(r.get("paper") or ""),
                             "desc": str(r.get("repro_repo_evidence") or ""),
                             "pmonth": pm, "cmonth": cm, "months": months}

    print(f"{len(blind)} rows credited to a repository with no description at all whose last "
          f"commit is over {BLIND_GAP_MONTHS} months before the paper — nothing to judge, and the "
          f"one signal there is points the other way")
    for f, d, r, mo in blind:
        r["repro_repo_verdict_was"] = {"verdict": r.get("repro_repo_verdict"),
                                       "url": r.get("repro_repo_url"),
                                       "why": r.get("repro_repo_why")}
        r["repro_repo_verdict"] = "unknown"
        r["repro_repo_why"] = (
            f"{r.get('repro_repo_url')} was credited without a README, a description, or any "
            f"other stored evidence, and its last commit is {mo} months before this paper. There "
            f"is nothing here that says it implements this method.")
        r["repro_repo_url"] = None
        r["repro_repo_coverage"] = None
        files[f] = d
        print(f"   {str(r.get('method'))[:24]:26}{str(r['repro_repo_verdict_was']['url'])[:38]:40}"
              f"{mo:4} mo early")

    n = len(jobs)
    print(f"\n{n} (method, repository) pairs whose last commit predates the paper reporting them, "
          f"across {sum(len(v) for v in rows_by_pair.values())} rows")
    print(f"estimate ${n*700/1e6*0.75 + n*90/1e6*4.5:.2f}")
    if "--estimate" in sys.argv:
        return
    config.require_endpoint()
    config.api_key()

    stat = collections.Counter(); dropped = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(judge, j["method"], j["paper"], j["repo"], j["desc"],
                          j["pmonth"], j["cmonth"], j["months"]): k for k, j in jobs.items()}
        for fu in as_completed(futs):
            key = futs[fu]
            try:
                o = fu.result() or {}
            except Exception:
                stat["error"] += 1; continue
            v = o.get("verdict")
            j = jobs[key]
            # Self-evidencing, enforced here rather than asked for in the prompt. A verdict of
            # "unrelated" that cannot point at words in the repository's own description is the
            # date rule in disguise, and the date rule is what this stage exists to avoid.
            q = str(o.get("quote") or "").strip().strip('"')
            if v == "unrelated project sharing the name" and (
                    not q or q.lower() not in j["desc"].lower()):
                stat["said unrelated but could not quote the description"] += 1
                continue
            stat[v or "no answer"] += 1
            if v != "unrelated project sharing the name":
                continue
            for f, d, r in rows_by_pair[key]:
                r["repro_repo_verdict_was"] = {"verdict": r.get("repro_repo_verdict"),
                                               "url": r.get("repro_repo_url"),
                                               "why": r.get("repro_repo_why")}
                r["repro_repo_verdict"] = "unknown"
                r["repro_repo_why"] = (
                    f"{j['repo']} is an unrelated project that shares the name: its last commit is "
                    f"{j['months']} months before this paper and it describes itself as "
                    f"“{q[:120]}”")
                r["repro_repo_url"] = None
                r["repro_repo_coverage"] = None
                files[f] = d
            dropped.append((j["method"][:22], j["repo"][:34], j["months"], q[:52]))

    for k, v in stat.most_common():
        print(f"  {k:52} {v}")
    print(f"\nrepositories withdrawn ({len(dropped)}):")
    for m, repo, mo, q in sorted(dropped, key=lambda x: -x[2])[:25]:
        print(f"   {m:24}{repo:36}{mo:4} mo early   “{q}”")
    print(f"\ntokens in/out {usage[0]}/{usage[1]} | "
          f"${usage[0]/1e6*0.75 + usage[1]/1e6*4.5:.2f}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["repo_predates_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"written to {len(files)} records")
    else:
        print("dry run; pass --apply to write")


if __name__ == "__main__":
    main()
