#!/usr/bin/env python3
"""Judge reproducibility from the ACTUAL repository, not from what the paper claims.

A sentence saying "code is available at <url>" is a promise, not a fact. The link may be dead,
the repo private, the repo may hold only the dataset, or the name may collide with an unrelated
project -- and none of that is visible from the paper. An agent that cannot be re-run is not a
reproducible one, whatever its paper says.

Two layers:

  Layer 1 - MECHANICAL, no LLM. Does the repo exist, is it public, when was it last pushed,
    does it carry dependency files / a container / an entry point? All of this is fact, so code
    decides it. This alone catches the dead-link and empty-shell cases that reading cannot.

  Layer 2 - SEMANTIC, LLM. Does this repository implement THIS method? A URL near a method
    name is not proof: papers cite other people's repos, and repo names collide. The judge sees
    the README and the file tree and must quote them; the quote is then checked to occur in the
    README, exactly as scores and other gating labels are.

Verdicts, derived by rule from both layers:
  R2  repo exists, public, implements the method (full/mostly), and carries a way to run it
  R1  repo exists and is related, but partial/minimal or with no runnable surface
  R0  no repo found, or it is gone/private, or it does not implement this method
  unknown  could not be checked (no URL anywhere, or the probe failed)

Judged ONCE per unique method name and reused across benchmarks: the same system appears on
many leaderboards, and its repository does not change between them.
"""
import os, sys, json, re, glob, time, threading, hashlib, urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request, urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fulltext_lib import fulltext
from _audit_t1_v3 import distinctive
import litellm
import config
litellm.drop_params = True

D = config.D
AUD, LLMC = f"{D}/_v3_audit", f"{D}/_llm_cache"
REPO_CACHE = f"{D}/_repo_probe"
REPRO_VERSION = "rr3"   # part of the cache keys; stored with each verdict as `rule_version`
GW = config.api_keys()
BASE = config.BASE; MINI = config.MODEL_SMALL
GH_TOKEN = config.github_token()
os.makedirs(REPO_CACHE, exist_ok=True)
_lk = threading.Lock(); _gk = [0]; usage = [0, 0]
_ghlk = threading.Lock(); gh_calls = [0]

# Files that mean "someone could run this", vs files that only mean "something is here".
DEP_FILES = {"requirements.txt", "pyproject.toml", "environment.yml", "environment.yaml",
             "setup.py", "setup.cfg", "pipfile", "poetry.lock", "package.json", "conda.yaml"}
RUN_FILES = {"main.py", "run.py", "run.sh", "train.py", "eval.py", "evaluate.py", "app.py",
             "makefile", "dockerfile", "docker-compose.yml", "cli.py", "__main__.py"}

# The trailing [.,;] is sentence punctuation, not part of the repo name. A pattern that
# captures it yields a name that does not resolve, which would read as "the authors deleted
# their code".
_GH = re.compile(r'https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+?)/([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*?)(?:\.git)?(?=[\s/)\]}>,;.:"\'`]|$)')
_SKIP_OWNER = {"awesome", "papers", "paperlist"}


# ---------------------------------------------------------------- layer 1: mechanical

def gh_api(path, token=GH_TOKEN, timeout=20):
    """One GitHub API call. Returns (status, json|None). Never raises on HTTP error."""
    req = urllib.request.Request(f"https://api.github.com{path}",
                                 headers={"Accept": "application/vnd.github+json",
                                          "User-Agent": "benchmark-audit"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with _ghlk:
        gh_calls[0] += 1
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):                 # secondary rate limit -> back off
                time.sleep(5 * (attempt + 1)); continue
            return e.code, None
        except Exception:
            time.sleep(2 * (attempt + 1))
    return 0, None


def urls_in_paper(body, method):
    """GitHub URLs from the paper, ordered by proximity to a mention of the method.

    Proximity is a ranking signal only -- a paper cites other people's repos too, so the
    nearest URL is a candidate, never a conclusion. Layer 2 decides.
    """
    if not body:
        return []
    hits = [(m.group(1), m.group(2), m.start()) for m in _GH.finditer(body)]
    if not hits:
        return []
    # Truncate BEFORE escaping. `re.escape(x)[:40]` can cut a two-character escape in half
    # and leave a trailing backslash, which is an invalid pattern.
    key = re.escape((method or "").strip().strip('\\')[:40])
    pos = [m.start() for m in re.finditer(key, body, re.I)] if key else []
    out = []
    for owner, repo, at in hits:
        if owner.lower() in _SKIP_OWNER or repo.lower().startswith("awesome"):
            continue
        d = min((abs(at - p) for p in pos), default=10 ** 9)
        out.append((d, f"{owner}/{repo}"))
    seen, ranked = set(), []
    for _, full in sorted(out):
        if full.lower() not in seen:
            seen.add(full.lower()); ranked.append(full)
    return ranked[:4]


def gh_search(method, timeout=20):
    """Search GitHub for a repo named after the method.

    Always consulted, not only as a fallback: the paper reporting a number is usually not the
    paper that wrote the method, so the URL it carries is its own repo. This is GitHub's index,
    not the web -- a repo neither named after the method nor linked by the citing paper is still
    invisible here.
    """
    q = urllib.parse.quote(f'{method} in:name')
    st, j = gh_api(f"/search/repositories?q={q}&sort=stars&per_page=3")
    if st != 200 or not j:
        return []
    return [it["full_name"] for it in (j.get("items") or [])]




# ---- highest-quality channel: the method's OWN paper ------------------------------------------
# A leaderboard row names a method, but the paper carrying the row is often not the paper that
# built it. When a row reports a third-party system, the reporting paper's GitHub links are its
# own, and matching the bare name against GitHub's index is noisy: a small wrapper repository
# whose name contains the literal method name can outrank the real framework. So the method's
# own paper is located and ITS links are read.
#
# The guard is what makes this safe to automate: the candidate paper must ANNOUNCE the method in
# its title. That is how systems papers are written, and it is checkable. A paper that merely
# mentions the name is not accepted.
def method_own_paper(method, exclude_arxiv=None):
    """Find the paper that introduces this method. Returns [github candidates] from ITS text."""
    try:
        sys.path.insert(0, str(config.HERE))
        from _audit_t1_v3 import s2_get, distinctive
    except Exception:
        return []
    dm = distinctive(method)
    if not dm or len(dm) < 3:
        return []
    q = urllib.parse.quote(method[:80])
    try:
        r = s2_get(f"https://api.semanticscholar.org/graph/v1/paper/search"
                   f"?query={q}&fields=title,externalIds&limit=5")
    except Exception:
        return []
    for p in (r.get("data") or [])[:5]:
        title = p.get("title") or ""
        ax = (p.get("externalIds") or {}).get("ArXiv")
        if not ax or (exclude_arxiv and ax == exclude_arxiv):
            continue
        # Announced in the title, matched on the distinctive part so "SQL" does not marry
        # every text-to-SQL paper in the index.
        if distinctive(title.split(":")[0]) != dm and dm not in re.sub(r'[^a-z0-9]', '', title.lower()):
            continue
        body = fulltext(ax)
        if not body:
            continue
        found = urls_in_paper(body, method)
        if found:
            return found[:3]
    return []


# ---- third channel: the open web -------------------------------------------------------------
# The first two channels are the citing paper's own text and GitHub's name index. Both miss the
# same case: a method whose repository is neither named after it nor linked by the paper that
# reported its number.
#
# The search proposes candidates and decides NOTHING. Its answer text is never read as a verdict;
# only the `github.com/owner/repo` strings it surfaces are kept, and each is then put through the
# same probe and the same scored judgment as a candidate from any other channel. A URL is a lead;
# a probe is evidence.
_WS_GH = re.compile(r'github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)')



# ---- is this string a name we can look anything up by? ----------------------------------------
# The extractor sometimes returns a description where a name belongs -- "a pipeline that leverages
# a Large Language Model to...", "our multi-agent framework", "Claude 3.5 Sonnet". A lookup keyed
# on one of those does not fail cleanly: a web search returns whatever repository is topically
# nearby and the scorer credits it.
#
# This is NOT a length check. Short acronyms such as `ARR`, `MTR` and `RAO` are how papers name
# systems, while a four-word description is not a name; a threshold cannot stand in for that
# judgment.
#
# Only one thing here is a mechanical fact -- a name still carrying an unexpanded LaTeX macro
# cannot be looked up. Everything else is a reading of what the string IS, so it is judged and
# cached per unique string.
_NAME_LATEX = re.compile(r'\\[a-zA-Z]|\{|\}')

_NAME_P = """Each line is a string that a paper used where a system's NAME was expected. For each,
say what it actually is.

{items}

  name        -- the proper name of a system, method, model or agent. Acronyms count: ARR, MTR,
                 RAO, SCOPE and Agent S2 are names. So are names carrying a version or suffix.
  description -- a description of an approach rather than its name ("a pipeline that leverages a
                 Large Language Model", "multi-stage training with verifier feedback")
  generic     -- self-reference with no name in it ("ours", "our multi-agent framework",
                 "the proposed method", "baseline")
  model_only  -- a bare off-the-shelf model with no system built around it ("Claude 3.5 Sonnet",
                 "GPT-4o", "Qwen2.5-7B-Instruct")
  modified    -- someone else's method with an edit ("modified FILM", "fine-tuned GPT-3.5")

Judge the STRING, not whether you have heard of it. An unfamiliar acronym is still a name.

Return ONLY JSON: {{"items": [{{"s": string, "kind": string}}]}}"""


def _judge_names(strings):
    """Classify many strings at once. Returns {string: kind}. Cached per string."""
    out, todo = {}, []
    for k in strings:
        c = cache_get(_ck("nameknd", REPRO_VERSION, MINI, k))
        if c:
            out[k] = c.get("kind")
        else:
            todo.append(k)
    for i in range(0, len(todo), 20):
        batch = todo[i:i + 20]
        try:
            o = json.loads(re.search(r'\{.*\}', llm(
                _NAME_P.format(items="\n".join(f"- {b}" for b in batch)), maxtok=1200), re.S).group(0))
        except Exception:
            continue
        by = {str(x.get("s", "")).strip(): x.get("kind") for x in (o.get("items") or [])
              if isinstance(x, dict)}
        for b in batch:
            kind = by.get(b) or by.get(b.strip())
            if kind:
                out[b] = kind
                cache_put(_ck("nameknd", REPRO_VERSION, MINI, b), {"kind": kind})
    return out


_NAME_KINDS = {"description": "description_not_a_name", "generic": "self_reference_not_a_name",
               "model_only": "bare_model_name", "modified": "hedged_third_party_method"}


def usable_name(m, kind=None):
    """(True, None) if this string can key a repository lookup, else (False, reason).

    `kind` is the judged classification; when absent only the mechanical check applies, so a caller
    that has not judged yet errs toward looking rather than toward silently discarding.
    """
    k = (m or "").strip()
    if not k:
        return False, "empty"
    if _NAME_LATEX.search(k):
        return False, "latex_macro_unresolved"
    if kind in _NAME_KINDS:
        return False, _NAME_KINDS[kind]
    return True, None


def web_search_repo(method, bench, ctx="", kind=None):
    """Ask the open web where this method's code lives. Returns candidate `owner/repo` names."""
    try:
        from resolve_external import hosted_search
    except Exception:
        return []
    ok, _why = usable_name(method, kind)
    if not ok:
        return []
    # The benchmark name is deliberately NOT in the query. With it, the search returns the
    # benchmark's own repository as the method's implementation.
    q = (f"Find the official source-code repository published by the authors of the method or "
         f"system named \"{method}\". I want the repository that IMPLEMENTS this method, not a "
         f"benchmark, dataset, or leaderboard it was evaluated on."
         + " Reply with the GitHub URL only, or the single word NONE if you cannot find one. "
           "If you are not confident it is this method's own repository, answer NONE. "
           "Do not guess a plausible-looking URL.")
    try:
        text, opened = hosted_search(q, timeout=180)
    except Exception:
        return []
    out, seen = [], set()
    for blob in [text or ""] + list(opened or []):
        for m in _WS_GH.finditer(str(blob)):
            owner, repo = m.group(1), re.sub(r'\.git$', '', m.group(2))
            if owner.lower() in _SKIP_OWNER or repo.lower().startswith("awesome"):
                continue
            full = f"{owner}/{repo}"
            if full.lower() not in seen:
                seen.add(full.lower()); out.append(full)
    return out[:3]


def probe_repo(full_name):
    """Layer 1. Hard facts about a repository; no interpretation."""
    ck = f"{REPO_CACHE}/{full_name.replace('/', '__')}.json"
    if os.path.exists(ck):
        try: return json.load(open(ck))
        except Exception: pass
    st, meta = gh_api(f"/repos/{full_name}")
    out = {"repo": full_name, "status": st}
    if st == 404:
        out["exists"] = False; out["reason"] = "not_found_or_private"
    elif st != 200 or not meta:
        out["exists"] = None; out["reason"] = f"probe_failed_{st}"
    else:
        out.update(exists=True, archived=meta.get("archived"), stars=meta.get("stargazers_count"),
                   pushed_at=meta.get("pushed_at"), description=meta.get("description"),
                   default_branch=meta.get("default_branch"), fork=meta.get("fork"))
        st2, tree = gh_api(f"/repos/{full_name}/contents/")
        names = [f["name"].lower() for f in tree] if st2 == 200 and isinstance(tree, list) else []
        out["n_root_files"] = len(names)
        out["dep_files"] = sorted(set(names) & DEP_FILES)
        out["run_files"] = sorted(set(names) & RUN_FILES)
        out["has_code_dirs"] = [f["name"] for f in (tree or []) if isinstance(f, dict)
                                and f.get("type") == "dir"][:12] if st2 == 200 else []
        rd = next((f["name"] for f in (tree or []) if isinstance(f, dict)
                   and f["name"].lower().startswith("readme")), None) if st2 == 200 else None
        out["readme"] = fetch_readme(full_name, meta.get("default_branch") or "main", rd) if rd else ""
    json.dump(out, open(ck, "w"), ensure_ascii=False)
    return out


def fetch_readme(full_name, branch, name, limit=9000):
    url = f"https://raw.githubusercontent.com/{full_name}/{branch}/{name}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "benchmark-audit"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read().decode("utf-8", "ignore")[:limit]
    except Exception:
        return ""


# ---------------------------------------------------------------- layer 2: semantic

def _ck(*p):
    return hashlib.sha1("||".join(str(x) for x in p).encode()).hexdigest()[:20]
def cache_get(k):
    f = f"{LLMC}/{k}.json"
    if os.path.exists(f):
        try: return json.load(open(f))
        except Exception: return None
    return None
def cache_put(k, v):
    try: json.dump(v, open(f"{LLMC}/{k}.json", 'w'), ensure_ascii=False)
    except Exception: pass

def llm(p, maxtok=500):
    last = None
    for a in range(5):
        with _lk: k = GW[_gk[0] % len(GW)]; _gk[0] += 1
        try:
            r = litellm.completion(model=MINI, api_key=k, api_base=BASE, timeout=90,
                                   messages=[{"role": "user", "content": p}], max_tokens=maxtok)
            with _lk: usage[0] += r.usage.prompt_tokens; usage[1] += r.usage.completion_tokens
            return r.choices[0].message.content
        except Exception as e:
            last = str(e); time.sleep(min(2 ** a, 20))
    raise RuntimeError(last[:80])

def jparse(s):
    m = re.search(r'\{.*\}', s or "", re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None

def quote_occurs(body, quote, minlen=20):
    if not body or not quote: return False
    q = re.sub(r'\s+', ' ', quote).strip().lower()
    if len(q) < minlen: return False
    return q in re.sub(r'\s+', ' ', body).lower()

P = """Does this GitHub repository implement the method named below?

METHOD   : {method}
CONTEXT  : reported on the benchmark "{bench}"{ctx}

REPOSITORY : {repo}
  description : {desc}
  stars       : {stars}
  root files  : {files}
  directories : {dirs}

README (truncated)
{readme}

A URL appearing in a paper is not proof of anything: papers cite other people's repositories,
repository names collide, and a repo may hold only the dataset or only a demo. Judge from the
README and file listing what this repository actually contains.

  full     - this repository is the method's own implementation, essentially complete
  mostly   - it is the method's implementation, with parts missing or unclear
  partial  - related and by the same authors, but only a component / demo / subset
  minimal  - little more than a stub, a dataset drop, or a paper landing page
  unrelated- a different project; the name merely collides

Answer one more thing, separately, because it is a different question from how complete the code
is: is this the METHOD'S OWN repository -- published by its authors -- or somebody else's?

  A method described in a paper does not always have a public repository. When it does not, a
  name search returns whatever is closest, and "closest" is often a small unrelated project whose
  name overlaps. `Captain Agent`, which lives inside a larger framework and has no repository of
  its own, was matched to a 1-star repo called `co-captain-git-agent` -- "a human liaison agent"
  -- and recorded as reproducible. The right answer there is `no_repo_of_its_own`, not a coverage
  grade. Star count is a hint, not a rule: a genuine new method's repository is often small, and a
  namesake can be popular.

Return ONLY JSON:
{{"coverage": "full|mostly|partial|minimal|unrelated",
  "is_official": "yes|no_someone_elses|no_repo_of_its_own|unclear",
  "is_official_reason": string,
  "evidence_quote": string|null,   // EXACT sentence copied from the README above. null if none supports you.
  "is_dataset_only": bool,
  "note": string, "confidence": number}}"""


# ---------------------------------------------------------------- verdict


def _quote_names(quote, method):
    """Does this quote name the method it is supposed to be evidence for? None if undecidable.

    Deliberately permissive -- the distinctive part of the name, in any spelling the text might
    use. It rejects only the case that matters: a quote about a different system entirely.
    """
    if not quote or not method:
        return None
    dm = distinctive(method)
    if not dm or len(dm) < 3:
        return None                       # nothing identifying to look for
    nq = re.sub(r'[^a-z0-9]', '', str(quote).lower())
    if dm in nq:
        return True
    # Names get spelled with separators the normalisation removes; also accept the longest
    # alphabetic run of the name, so "Agent S2" matches "agent-s2" but not "agent".
    toks = [t for t in re.split(r'[^A-Za-z0-9]+', str(method)) if len(t) >= 4]
    return any(t.lower() in nq for t in toks) if toks else None


def verdict(probe, cov, quote_ok, method="", from_paper=False, quote=None,
            official=None, off_why=None):
    """Derive R0/R1/R2 by rule from layer-1 facts and the layer-2 judgement.

    R0 requires POSITIVE evidence that this method's code is unavailable, which in practice
    means the authors' own link is dead. Everything weaker is `unknown`, and unknown may not
    exclude a benchmark.
    """
    if not probe:
        return "unknown", "no repository URL found in the paper or by search"
    if probe.get("exists") is False:
        if from_paper:
            return "R0", f"the paper's own link {probe['repo']} is gone or private"
        # A guessed URL that does not resolve says nothing about the method.
        return "unknown", f"no working repository found ({probe['repo']} does not resolve)"
    if probe.get("exists") is None:
        return "unknown", f"could not probe {probe['repo']} ({probe.get('reason')})"
    if cov == "unrelated":
        # "The repo that was found is not it" is not "this method has no repo". Search hands back
        # a popular namesake for any short acronym, and calling that R0 would exclude a method on
        # the strength of a bad guess. Only the paper's own link can testify here.
        if from_paper:
            return "R0", f"the paper's own link {probe['repo']} does not implement this method"
        return "unknown", f"search found only {probe['repo']}, an unrelated namesake"
    # Identity may be carried by a validated quote OR by the repository being named after the
    # method -- both are checkable; neither is the model's unsupported word.
    #
    # But a quote only carries identity if it NAMES the method. A real README sentence about
    # another system, one that the method's paper merely evaluates, proves that the sentence
    # exists; it says nothing about whose method it describes.
    quote_names_method = _quote_names(quote, method) if quote_ok else None
    evidenced = (quote_ok and quote_names_method is not False) or name_matches(method, probe["repo"])
    if cov in (None, "") or not evidenced:
        # The repo is real but nothing verifiable says it implements this method.
        if quote_ok and quote_names_method is False:
            return "unknown", (f"{probe['repo']} exists and the quote checks out, but the quote "
                               f"does not name {method} -- it describes something else")
        return "unknown", f"{probe['repo']} exists but its match to this method is unevidenced"
    runnable = bool(probe.get("dep_files") or probe.get("run_files"))
    # Not this method's repository, however complete it is. A judge that has looked at the README
    # and said "this belongs to someone else" or "this method has no repository of its own" is
    # answering the question the coverage grade cannot.
    if official in ("no_someone_elses", "no_repo_of_its_own"):
        return "unknown", (f"{probe['repo']} is not {method}'s own repository "
                           f"({official}): {(off_why or '')[:70]}")
    if cov in ("full", "mostly") and runnable:
        return "R2", (f"{probe['repo']}: implements the method ({cov}); "
                      f"deps={probe.get('dep_files')} entry={probe.get('run_files')}")
    if cov in ("full", "mostly"):
        return "R1", f"{probe['repo']}: implements the method ({cov}) but carries no dependency or entry file"
    return "R1", f"{probe['repo']}: only {cov} coverage of the method"


def name_matches(method, full_name):
    """Mechanical: is the repository named after the method?

    Strong, checkable identity evidence that owes nothing to a model's reading, and the answer
    when a quote cannot carry the weight (for example when the judge quoted the paper's abstract
    instead of the README, so the quote was rightly rejected). The name alone is not sufficient,
    because namesakes exist; it corroborates the coverage judgement rather than replacing it.
    """
    n = re.sub(r'[^a-z0-9]', '', (method or '').lower())
    r = re.sub(r'[^a-z0-9]', '', full_name.split('/')[-1].lower())
    return bool(n) and len(n) >= 4 and (n == r or (len(n) >= 6 and (n in r or r in n)))


def _score_candidate(method, bench, ctx, probe):
    """Layer 2 on one candidate repo. Returns (coverage, quote, quote_ok, raw)."""
    ck = _ck("repro", REPRO_VERSION, MINI, method, probe["repo"])
    o = cache_get(ck)
    if o is None:
        o = jparse(llm(P.format(method=method, bench=bench, ctx=ctx,
                                repo=probe["repo"], stars=probe.get("stars"),
                                desc=(probe.get("description") or "")[:200],
                                files=", ".join((probe.get("dep_files") or []) + (probe.get("run_files") or []))[:200],
                                dirs=", ".join(probe.get("has_code_dirs") or [])[:200],
                                readme=(probe.get("readme") or "")[:6000]))) or {}
        cache_put(ck, o)
    q = o.get("evidence_quote")
    # Validate against everything the judge was actually shown, not the README alone: the
    # description and the file listing are part of the evidence it reasoned from, and a quote
    # from the description is no weaker than one from the README.
    shown = " \n ".join([probe.get("readme") or "", probe.get("description") or "",
                         " ".join(probe.get("dep_files") or []),
                         " ".join(probe.get("run_files") or []),
                         " ".join(probe.get("has_code_dirs") or [])])
    return o.get("coverage"), q, quote_occurs(shown, q), o


_GOOD = ("full", "mostly")

def judge_method(method, bench, paper_arxiv, ctx="", bench_repos=(), kind=None):
    """Full two-layer verdict for one method name.

    `bench_repos` are the benchmark's OWN repositories. A candidate that is one of them is not this
    method's implementation, however well it scores -- it is the thing the method was measured on.
    """
    ok, why = usable_name(method, kind)
    if not ok:
        return {"repro": "unusable_method_name", "why": f"cannot look up: {why}",
                "repo": None, "coverage": None, "name_defect": why}
    body = fulltext(paper_arxiv) if paper_arxiv else ""
    cands = urls_in_paper(body, method)
    from_paper = {c.lower() for c in cands}
    # Always ask GitHub too, not only when the paper gave nothing. The paper that REPORTS a
    # number is usually not the paper that WROTE the method, so the URL it contains is its own
    # repo, and taking the nearest URL would judge the benchmark's repo as if it were the method's.
    # A repo whose NAME is the method's name is the method's repo, whatever list it appears on.
    # The blocklist is built from each benchmark's catalog `sources`, and those collect every URL
    # found while researching the benchmark -- including repositories of methods evaluated on it.
    # Blocking on membership alone would discard the method's own code as if it were the
    # benchmark's.
    _bad = {str(b).lower().strip('/').split('github.com/')[-1] for b in (bench_repos or [])}
    _bad = {b for b in _bad if not name_matches(method, b)}

    def _is_the_benchmark(repo):
        """A repo named after the BENCHMARK is the benchmark, not a method evaluated on it.

        The curated blocklist is built from each benchmark's catalog sources, and those are
        whatever URLs the entry happens to carry, so it can be incomplete. A name check needs no
        list. The second clause matters for the rare method named after its benchmark: if the
        repo matches the method too, the name says nothing and the scored judgment decides.
        """
        return name_matches(bench, repo) and not name_matches(method, repo)
    cands = [c for c in cands if c.lower() not in _bad and not _is_the_benchmark(c)]
    from_paper = {c for c in from_paper if c not in _bad}
    # The method's own paper, consulted BEFORE GitHub's name index. Only needed when the reporting
    # paper's own links did not already name this method's repo -- i.e. exactly the third-party
    # case. Its candidates go in front, so they win ties against a literal name match.
    if not any(name_matches(method, c) for c in cands):
        own = [c for c in method_own_paper(method, exclude_arxiv=paper_arxiv)
               if c.lower() not in _bad]
        if own:
            from_paper |= {c.lower() for c in own}   # the authors' own link, just via their paper
            cands = own + [c for c in cands if c.lower() not in {o.lower() for o in own}]
    if method and len(method) > 3 and not method.startswith('\\'):
        for s in gh_search(method):
            if s.lower() in _bad or _is_the_benchmark(s):
                continue
            if s.lower() not in {c.lower() for c in cands}:
                cands.append(s)
    # Score every candidate and keep the BEST, rather than locking onto the first that exists:
    # a benchmark paper mentions its own repository first.
    # full and mostly collapse to one bucket on purpose. They are the same answer to the same
    # question -- does this repo implement the method -- and the split between them is judge
    # wording, not a fact. Ranked apart, a copy rated "full" would outrank the authors' original
    # rated "mostly". partial / minimal / unrelated are genuinely different answers and stay apart.
    RANK = {"full": 3, "mostly": 3, "partial": 2, "minimal": 1, "unrelated": 0, None: -1}
    best = None; best_o = None
    cov = q = None; quote_ok = False
    best_key = None
    for full in cands[:4]:
        p = probe_repo(full)
        if not p.get("exists"):
            best = best or p
            continue
        c, qq, ok, raw = _score_candidate(method, bench, ctx, p)
        # Rank by how well it implements the method, then by whether the claim is evidenced,
        # then by whether it is runnable. Stars break ties only after all of that.
        # Linked BY THE PAPER *and* named after the method is the authors saying "this is ours",
        # and it outranks a better-looking stranger that merely shares the name.
        # Neither signal alone suffices: the paper's link may point at the benchmark rather than
        # the method, and a matching name alone is what a name collision exploits.
        nm = name_matches(method, p["repo"])
        own = int(nm and p["repo"].lower() in from_paper)
        key = (own, RANK.get(c, -1), int(bool(ok) or nm),
               int(bool(p.get("dep_files") or p.get("run_files"))), p.get("stars") or 0)
        if best_key is None or key > best_key or not (best or {}).get("exists"):
            best, cov, q, quote_ok, best_o, best_key = p, c, qq, ok, raw, key
        if c == "full" and ok:
            break                      # cannot be beaten; stop spending calls
    # Only now, when the paper's links and GitHub's index have produced nothing that exists,
    # is the open web worth its cost. Gating it here rather than always keeps the extra calls to
    # the cases that need them, and keeps the cheap deterministic channels authoritative.
    web_used = False
    if (not best or not best.get("exists")) and method and len(method.strip()) > 3 \
            and not method.startswith('\\'):
        for full in web_search_repo(method, bench, ctx, kind):
            if (full.lower() in {c.lower() for c in cands} or full.lower() in _bad
                    or _is_the_benchmark(full)):
                continue
            cands.append(full); web_used = True
            p = probe_repo(full)
            if not p.get("exists"):
                best = best or p
                continue
            c, qq, ok, raw = _score_candidate(method, bench, ctx, p)
            nm = name_matches(method, p["repo"])
            key = (0, RANK.get(c, -1), int(bool(ok) or nm),
                   int(bool(p.get("dep_files") or p.get("run_files"))), p.get("stars") or 0)
            if best_key is None or key > best_key or not (best or {}).get("exists"):
                best, cov, q, quote_ok, best_o, best_key = p, c, qq, ok, raw, key
            if c == "full" and ok:
                break
    if not best:
        return {"repro": "unknown", "why": "no repository URL found in the paper, on GitHub, or on the web",
                "repo": None, "coverage": None, "web_searched": True}
    r, why = verdict(best, cov, quote_ok, method, quote=q,
                     official=(best_o or {}).get("is_official"),
                     off_why=(best_o or {}).get("is_official_reason"),
                     from_paper=bool(best.get("repo") and best["repo"].lower() in from_paper))
    return {"repro": r, "why": why, "repo": best.get("repo"), "coverage": cov,
            "evidence": q if quote_ok else None, "quote_verified": quote_ok,
            "name_match": name_matches(method, best["repo"]) if best.get("repo") else False,
            "candidates": cands[:4],
            "exists": best.get("exists"), "archived": best.get("archived"),
            "stars": best.get("stars"), "pushed_at": best.get("pushed_at"),
            "dep_files": best.get("dep_files"), "run_files": best.get("run_files"),
            "dataset_only": (best_o or {}).get("is_dataset_only"),
            # The ownership answer, beside the coverage grade. It is a separate question -- how
            # complete the code is, versus whose code it is -- and a verdict derived from it is
            # unreadable without it.
            "is_official": (best_o or {}).get("is_official"),
            "is_official_reason": (best_o or {}).get("is_official_reason"),
            # Which channel surfaced the winning candidate matters: a web-sourced repo had neither
            # the paper's endorsement nor a matching name, so it rests entirely on the scored
            # judgment and should be readable as such.
            "web_searched": web_used}



def needs_judgment(method, prior, force=False, redo_unknown=False, version=None):
    """Should this method be judged again? A separate function so the cache contract can be tested.

    The file this consults is a cache, not a transcript of the last run: verdicts are merged
    into it, never replaced, so `--only=X` keeps every verdict outside X.

    It is also versioned. Keyed on the method name alone, a change of REPRO_VERSION would
    invalidate the LLM cache underneath but not this file, and nothing would be re-judged. A
    stored verdict has to say which rule produced it.
    """
    if force or method not in prior:
        return True
    p = prior.get(method) or {}
    if version and p.get("rule_version") != version:
        return True
    return bool(redo_unknown and p.get("repro") == "unknown")


def main():
    only = next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--only=')), None)
    limit = next((int(a.split('=', 1)[1]) for a in sys.argv[1:] if a.startswith('--limit=')), None)
    # A method already judged is not re-judged: the verdict file is a cache that is merged into,
    # never replaced.
    # --current: only records built by the current extractor. Without it a plain run judges every
    # unjudged method in the corpus, including those in records that a re-extraction will rebuild
    # anyway. Each judgment can reach the open web, so the difference is hours and cost.
    current = "--current" in sys.argv[1:]
    cur_ver = None
    if current:
        from _audit_t1_v3 import EXTRACT_VERSION as cur_ver                    # noqa: N806
    force = "--force" in sys.argv[1:]
    redo_unknown = "--redo-unknown" in sys.argv[1:]
    prior = {}
    if os.path.exists(f"{D}/_repro_by_repo.json") and not force:
        try: prior = json.load(open(f"{D}/_repro_by_repo.json"))
        except Exception: prior = {}
    # One verdict per unique method name: the same system appears on many leaderboards and its
    # repository does not differ between them.
    # Each benchmark's OWN repositories, so a candidate that is the benchmark cannot be credited
    # as a method's implementation.
    bench_repos = {}
    try:
        for x in json.load(open(f"{D}/_website_data.json")):
            urls = [u for u in (x.get("sources") or []) + [x.get("homepage_or_repo")]
                    if u and "github.com" in str(u)]
            if urls:
                bench_repos[x["benchmark"]] = [
                    "/".join(str(u).strip("/").split("github.com/")[-1].split("/")[:2]) for u in urls]
    except Exception:
        pass
    jobs = {}
    for f in sorted(glob.glob(f'{AUD}/*.json')):
        d = json.load(open(f))
        if d.get('flag'): continue
        if only and only.lower() not in d['benchmark'].lower(): continue
        if current and ((d.get('provenance') or {}).get('extract_version') != cur_ver
                        or d.get('out_of_scope')): continue
        for r in (d.get('leaderboard') or []):
            if not r.get('score'): continue
            mt = r.get('method_type_verified') or r.get('method_type')
            if mt not in ('multi_agent', 'single_agent', 'unknown'): continue  # model rows are not comparators
            m = (r.get('method') or '').strip()
            if not m or m.lower() == 'none' or m.startswith('\\'): continue
            jobs.setdefault(m, (d['benchmark'], r.get('arxiv')))
    def needs(m):
        return needs_judgment(m, prior, force, redo_unknown, REPRO_VERSION)

    # One judgment per unique string, before any lookup: a string that is not a name must not be
    # searched for, because the search will answer anyway.
    config.require_endpoint()
    config.api_key()
    kinds = _judge_names([m for m in jobs if needs(m)]) if any(needs(m) for m in jobs) else {}
    todo = {m: v for m, v in jobs.items() if needs(m)}
    items = list(todo.items())[:limit] if limit else list(todo.items())
    print(f"repo-verified repro: {len(jobs)} methods in scope, {len(prior)} already judged, "
          f"{len(items)} to do "
          f"(github token: {'yes' if GH_TOKEN else 'NO - 60 calls/hr'})", flush=True)

    results = dict(prior); fresh = {}
    def do(it):
        m, (b, ax) = it
        try: return m, judge_method(m, b, ax, bench_repos=bench_repos.get(b, ()),
                                    kind=kinds.get(m))
        except Exception as e: return m, {"repro": "unknown", "why": f"error: {str(e)[:60]}"}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for n, fu in enumerate(as_completed([ex.submit(do, it) for it in items]), 1):
            m, o = fu.result()
            if isinstance(o, dict): o["rule_version"] = REPRO_VERSION
            results[m] = o; fresh[m] = o
            if n % 100 == 0: print(f"  {n}/{len(items)}  gh_calls={gh_calls[0]}", flush=True)
    json.dump(results, open(f"{D}/_repro_by_repo.json", "w"), ensure_ascii=False, indent=1)

    # write back onto every row carrying that method name
    files = {}
    for f in sorted(glob.glob(f'{AUD}/*.json')):
        d = json.load(open(f)); touched = False
        for r in (d.get('leaderboard') or []):
            o = results.get((r.get('method') or '').strip())
            if not o: continue
            r['repro_repo_verdict'] = o['repro']; r['repro_repo_why'] = o['why']
            r['repro_repo_url'] = o.get('repo'); r['repro_repo_coverage'] = o.get('coverage')
            r['repro_repo_evidence'] = o.get('evidence')
            # When the code was last touched, and whether it has been archived: what someone deciding
            # whether to re-run the system needs to know.
            r['repro_repo_pushed_at'] = o.get('pushed_at')
            r['repro_repo_archived'] = o.get('archived')
            r['repro_repo_stars'] = o.get('stars')
            r['is_official'] = o.get('is_official')
            r['is_official_reason'] = o.get('is_official_reason')
            touched = True
        if touched:
            d.setdefault('provenance', {})['repro_repo_version'] = REPRO_VERSION
            json.dump(d, open(f, 'w'), ensure_ascii=False, indent=1); files[f] = 1

    from collections import Counter
    c = Counter(o['repro'] for o in results.values())
    cf = Counter(o['repro'] for o in fresh.values())
    ws = sum(1 for o in fresh.values() if o.get("web_searched"))
    cov = Counter(o.get('coverage') for o in results.values() if o.get('coverage'))
    cost = usage[0]/1e6*0.25 + usage[1]/1e6*2.0
    print(f"\n=== repo-verified repro: {len(results)} methods | ${cost:.2f} | {gh_calls[0]} GitHub calls ===")
    print(f"  verdict (all)  : {dict(c)}")
    print(f"  verdict (this run): {dict(cf)}  | web channel used on {ws}")
    print(f"  coverage: {dict(cov)}")
    print(f"  records updated: {len(files)}")

if __name__ == "__main__": main()
