#!/usr/bin/env python3
"""Score RARG's BRIGHT output with the benchmark's own evaluator (pytrec_eval nDCG@10).

    score.py --benchmark bright --run DIR --out scores.jsonl [--require-full]
    score.py --benchmark bright --results <dir>/output/results.jsonl [--results ...] --out scores.jsonl
    score.py --self-test [--out DIR]

Run with a Python that has pytrec_eval and pyarrow. AGENT_DIR (or RARG_DIR) names the RARG clone,
whose own parser is read from it. `--run` scores every <run>/<domain>/output/results.jsonl.

RARG'S OWN EXTRACTION: the ranked list is taken from each row's `final_text` with RARG's OWN parser
and path normaliser (parse_retrieved_docs / normalize_retrieved_path in
scripts/bcplus_eval/run_ts_mirror_agent_bright_eval.py, extracted from the file by AST so none of its
heavy imports are needed) -- the output contract the agent's prompt imposes ("Relevant
Documents ... 1. relative/path") and the list its own reported nDCG is computed from. That list
goes through benchmarks/bright/evaluator.py evaluate() as `ranked_ids`, exactly as the coding
agent's ranked list does; aggregate() gives the macro average over domains and the micro average.

REPAIRED EXTRACTION: RARG's parser has two defects found by this file's self-test:
  1. `re.sub(r"^[-*]\\s*", "", line)` strips a leading '-' as a bullet, so ids that begin with '-'
     lose it: earth_science query 32's gold ids are all `-999_celsius_degree/...`.
  2. normalize_retrieved_path strips a leading '/' BEFORE the corpus-dir prefix, so an absolute
     corpus path never matches and scores nothing.
The repair maps an item to a corpus id only when the item itself is not one and exactly one repair
yields one ('-' + item, or the corpus prefix removed). Corpus ids come from the benchmark's cached
corpus. Both scores are computed for every query.

Output: <out>, one line per query: `id` (the benchmark instance id), `score` (nDCG@10 under the
repaired extraction: the value of the paper's results table), `score_rarg_extraction` (nDCG@10
under RARG's own extraction: the value compared with RARG's published score), `correct` (null: a
graded score), `answer` (the ranked list). A requested query for which the run left no result has
no line. Beside it: verdicts.jsonl and <out stem>.aggregate.json (scores.aggregate.json for
scores.jsonl), whose headline is RARG's own extraction with the repaired figures under
`repaired_extraction`.

Gold and excluded ids come from the benchmark's dataset_adapter.load_instance() over the pinned
xlangai/BRIGHT revision, read from the benchmark's local parquet cache (network refused), and are
cross-checked against the gold_ids RARG's own query file carried into results.jsonl.

A row flagged `skipped` means the output root was reused (--skip-completed defaults True upstream)
and is refused. An `error` row, or an unparseable answer, scores 0 and is counted, not dropped.
"""
from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import json
import math
import os
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
from compare.paths import AGENTS, DATASETS, benchmark_dir  # noqa: E402

SPEC = benchmark_dir("bright")
CACHE = Path(os.environ.get("BRIGHT_SOURCE_CACHE") or DATASETS / "bright")
RARG_DIR = Path(os.environ.get("RARG_DIR") or os.environ.get("AGENT_DIR") or AGENTS / "rarg")
RARG_EVAL = RARG_DIR / "scripts" / "bcplus_eval" / "run_ts_mirror_agent_bright_eval.py"
HEADER = "Relevant Documents (ranked by relevance, most relevant first; exactly 10):"


def _load(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rarg_functions():
    """parse_retrieved_docs, normalize_retrieved_path, compute_ndcg_at_k from RARG's own file."""
    src = RARG_EVAL.read_text(encoding="utf-8")
    want = {"parse_retrieved_docs", "normalize_retrieved_path", "compute_ndcg_at_k"}
    nodes = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in want]
    if {n.name for n in nodes} != want:
        raise SystemExit(f"could not find {want} in {RARG_EVAL}")
    ns = {"re": re, "math": math, "Path": Path, "List": List, "Optional": Optional}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(RARG_EVAL), "exec"), ns)
    return ns["parse_retrieved_docs"], ns["normalize_retrieved_path"], ns["compute_ndcg_at_k"]


def _spec():
    evaluator = _load(SPEC / "evaluator.py", "bright_spec_evaluator")
    adapter = _load(SPEC / "dataset_adapter.py", "bright_spec_dataset_adapter")

    def _cache_dir():
        return CACHE

    def _ensure(kind, domain):
        p = CACHE / f"{kind}_{domain}.parquet"
        if not p.is_file():
            raise SystemExit(f"{p} is not cached; refusing to download (bright_score is offline)")
        return p

    adapter._cache_dir = _cache_dir
    adapter._ensure = _ensure
    adapter._ensure_corpus = lambda domain: adapter.corpus_path(domain)   # never build it here
    return evaluator, adapter


class Scorer:
    def __init__(self):
        self.evaluator, self.adapter = _spec()
        self.parse, self.norm, self.rarg_ndcg = _rarg_functions()
        self._by_qid, self._corpus = {}, {}

    def instance(self, domain: str, qid: str):
        if domain not in self._by_qid:
            self._by_qid[domain] = {}
            for gi, (d, _row_i) in enumerate(self.adapter._index()):
                if d == domain:
                    inst = self.adapter.load_instance(gi)
                    self._by_qid[domain][inst["instance_result"]["query_id"]] = inst
        return self._by_qid[domain].get(str(qid))

    def corpus_ids(self, domain: str) -> set:
        if domain not in self._corpus:
            p = self.adapter.corpus_path(domain)
            if not Path(p).is_file():
                raise SystemExit(f"{p} missing; the repaired diagnostic needs the cached corpus ids")
            with open(p, encoding="utf-8") as f:
                self._corpus[domain] = {json.loads(l)["id"] for l in f if l.strip()}
        return self._corpus[domain]

    def ranked(self, final_text: str, corpus_dir: Optional[str]) -> List[str]:
        cd = Path(corpus_dir) if corpus_dir else None
        return [self.norm(p, cd) for p in self.parse(final_text or "")]

    def repaired(self, domain: str, ranked: List[str], corpus_dir: Optional[str]) -> tuple:
        ids = self.corpus_ids(domain)
        strip = (str(corpus_dir).strip("/") + "/") if corpus_dir else None
        out, n = [], 0
        for p in ranked:
            if p in ids:
                out.append(p); continue
            cands = set()
            if "-" + p in ids:
                cands.add("-" + p)
            if strip and p.startswith(strip) and p[len(strip):] in ids:
                cands.add(p[len(strip):])
            if len(cands) == 1:
                out.append(cands.pop()); n += 1
            else:
                out.append(p)
        return out, n

    def score_row(self, domain: str, row: dict, corpus_dir: Optional[str]) -> dict:
        qid = str(row.get("query_id"))
        inst = self.instance(domain, qid)
        if inst is None:
            raise SystemExit(f"{domain} query_id {qid} is not in the benchmark's instance set")
        ir = inst["instance_result"]
        final_text = row.get("final_text") or ""
        ranked = self.ranked(final_text, corpus_dir)
        v = self.evaluator.evaluate(None, {"ranked_ids": ranked}, ir, instance_index=inst["global_index"])
        rep, n_rep = self.repaired(domain, ranked, corpus_dir)
        vr = self.evaluator.evaluate(None, {"ranked_ids": rep}, ir, instance_index=inst["global_index"]) if n_rep else v
        gold = ir["gold_ids"]
        carried_gold = row.get("gold_ids")
        ids = self.corpus_ids(domain)
        v["metrics"].update({
            "error": bool(row.get("error")) or final_text.startswith("[Agent error"),
            "n_parsed": len(ranked),
            "n_parsed_not_in_corpus": sum(1 for p in ranked[:10] if p not in ids),
            "rarg_own_ndcg_recomputed": round(self.rarg_ndcg(ranked, set(gold), 10), 6),
            # RARG scores its own rows against the gold it was given, and rarg_run.sh strips gold
            # from dataset.jsonl, so this is 0.0 on every row of a gold-stripped run by construction.
            "rarg_reported_ndcg": row.get("ndcg_at_10"),
            # `not carried_gold`, not `is None`: the upstream runner writes the key back as an empty
            # list (run_ts_mirror_agent_bright_eval.py:273, `row.get("gold_ids", [])`), so it is
            # present-and-empty rather than absent. With `is None` this cross-check would report a
            # gold mismatch on every row of a correctly gold-stripped run.
            "gold_matches_rarg_query_file": (None if not carried_gold else sorted(carried_gold) == sorted(gold)),
            "n_repaired_items": n_rep,
            "ndcg_at_10_repaired": vr["metrics"]["ndcg_at_10"],
            "score_repaired": vr["score"],
            "ranked_ids": ranked, "ranked_ids_repaired": rep,
            "turn_count": row.get("turn_count"),
            "usage": row.get("usage"),
        })
        return v


def score_files(scorer: Scorer, paths: List[Path], require_full: bool) -> dict:
    verdicts, seen, problems = [], {}, []
    for p in paths:
        cfg = json.loads((p.parent / "config.json").read_text(encoding="utf-8"))
        domain, corpus_dir = cfg.get("subset"), cfg.get("corpus_dir")
        if domain not in scorer.adapter.DOMAINS:
            raise SystemExit(f"{p}: config.json subset {domain!r} is not a benchmark domain")
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("skipped"):
                raise SystemExit(f"{p}: query {row.get('query_id')} was SKIPPED (reused output root); refusing to score")
            key = (domain, str(row.get("query_id")))
            if key in seen:
                raise SystemExit(f"{p}: duplicate {key}")
            seen[key] = str(p)
            verdicts.append(scorer.score_row(domain, row, corpus_dir))
    coverage = {}
    for d in scorer.adapter.DOMAINS:
        n_have = sum(1 for (dd, _q) in seen if dd == d)
        coverage[d] = {"scored": n_have, "expected": scorer.adapter.EXPECTED_QUERIES[d]}
        if require_full and n_have != scorer.adapter.EXPECTED_QUERIES[d]:
            problems.append(f"{d}: {n_have} of {scorer.adapter.EXPECTED_QUERIES[d]} queries")
    if problems:
        raise SystemExit("--require-full: " + "; ".join(problems))
    agg = scorer.evaluator.aggregate(verdicts)
    rep_verdicts = []
    for v in verdicts:
        c = copy.deepcopy(v)
        c["metrics"]["ndcg_at_10"] = v["metrics"]["ndcg_at_10_repaired"]
        rep_verdicts.append(c)
    rep = scorer.evaluator.aggregate(rep_verdicts)["metrics"]
    m = [v["metrics"] for v in verdicts]
    agg["metrics"].update({
        "coverage": coverage,
        "n_error_rows": sum(1 for x in m if x.get("error")),
        "n_unparsed": sum(1 for x in m if not x.get("n_parsed")),
        "n_items_not_in_corpus_top10": sum(x.get("n_parsed_not_in_corpus", 0) for x in m),
        "gold_mismatch_vs_rarg_query_file": sum(1 for x in m if x.get("gold_matches_rarg_query_file") is False),
        "max_abs_diff_pytrec_vs_rarg_formula": max((abs(x["ndcg_at_10"] - x["rarg_own_ndcg_recomputed"]) for x in m), default=0.0),
        "extraction": "RARG parse_retrieved_docs + normalize_retrieved_path (headline)",
        "repaired_extraction": {
            "note": "diagnostic only: leading '-' restored / absolute corpus prefix removed when that alone yields a corpus id",
            "ndcg_at_10_macro_over_domains": rep["ndcg_at_10_macro_over_domains"],
            "ndcg_at_10_micro_over_queries": rep["ndcg_at_10_micro_over_queries"],
            "per_domain": rep["per_domain"],
            "n_rows_changed": sum(1 for x in m if x.get("n_repaired_items")),
            "n_items_repaired": sum(x.get("n_repaired_items", 0) for x in m),
        },
    })
    # The published score is a macro average over all four domains. A run missing a whole domain
    # still aggregates, and a three-domain mean is visually indistinguishable from a four-domain one
    # -- so when a domain contributed no rows the key is renamed rather than refused: a single-domain
    # run stays scoreable for diagnostics, but nothing can print the number next to the published one.
    # (Partial *within* a domain is fine and expected: a stratified sample keeps all four domains
    # present.)
    scored_domains = [d for d in scorer.adapter.DOMAINS if coverage[d]["scored"]]
    agg["metrics"]["n_domains_scored"] = len(scored_domains)
    if len(scored_domains) != len(scorer.adapter.DOMAINS):
        for block in (agg["metrics"], agg["metrics"]["repaired_extraction"]):
            if "ndcg_at_10_macro_over_domains" in block:
                block["ndcg_at_10_macro_over_domains_PARTIAL"] = block.pop("ndcg_at_10_macro_over_domains")
        agg["metrics"]["macro_not_comparable"] = (
            f"macro is over {len(scored_domains)} of {len(scorer.adapter.DOMAINS)} domains "
            f"({', '.join(scored_domains)}); the published score is over all four")
    return {"aggregate": agg, "verdicts": verdicts}


def self_test(out: Path) -> int:
    scorer = Scorer()
    rng = random.Random(20260915)
    fails = []
    root = Path(tempfile.mkdtemp(prefix="bright_score_selftest_", dir=str(out)))
    dash_led = set()
    for arm in ("gold", "absolute", "none", "shuffled"):
        files = []
        for d in scorer.adapter.DOMAINS:
            od = root / arm / d
            od.mkdir(parents=True)
            corpus_dir = f"/agents/rarg/bright_corpus/{d}"
            (od / "config.json").write_text(json.dumps({"subset": d, "corpus_dir": corpus_dir}))
            rows = []
            for gi, (dd, _i) in enumerate(scorer.adapter._index()):
                if dd != d:
                    continue
                ir = scorer.adapter.load_instance(gi)["instance_result"]
                gold = ir["gold_ids"]
                if any(g.startswith("-") for g in gold[:10]):
                    dash_led.add((d, ir["query_id"]))
                if arm == "gold":
                    # the ways agents write list items that RARG's parser is meant to accept
                    fmt = ("{}", "`{}`", "./{}", "{} - supports the claim", "{} — key mechanism")
                    lines = [f"{k + 1}{'.' if k % 2 == 0 else ')'} " + fmt[k % len(fmt)].format(g) for k, g in enumerate(gold[:10])]
                    text = "Some reasoning first.\n\n" + HEADER + "\n" + "\n".join(lines) + "\n\nExplanation: synthetic"
                elif arm == "absolute":
                    text = HEADER + "\n" + "\n".join(f"{k + 1}. {corpus_dir}/{g}" for k, g in enumerate(gold[:10]))
                elif arm == "none":
                    text = HEADER + "\n" + "\n".join(f"{k + 1}. not_a_doc/fake_{k}.txt" for k in range(10))
                else:
                    pool = gold[:] + [f"not_a_doc/fake_{k}.txt" for k in range(10)]
                    rng.shuffle(pool)
                    text = HEADER + "\n" + "\n".join(f"{k + 1}. {x}" for k, x in enumerate(pool[:10]))
                rows.append({"query_id": ir["query_id"], "final_text": text, "gold_ids": gold, "skipped": False})
            (od / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            files.append(od / "results.jsonl")
        res = score_files(scorer, files, require_full=True)
        a = res["aggregate"]["metrics"]
        by = {(v["metrics"]["domain"], v["metrics"]["query_id"]): v for v in res["verdicts"]}
        scores = [v["score"] for v in res["verdicts"]]
        rep_scores = [v["metrics"]["ndcg_at_10_repaired"] for v in res["verdicts"]]
        below = sorted(k for k, v in by.items() if v["score"] < 1.0)
        print(json.dumps({"arm": arm, "macro": a["ndcg_at_10_macro_over_domains"], "micro": a["ndcg_at_10_micro_over_queries"],
                          "per_domain": a["per_domain"], "n": a["n"], "min": min(scores), "max": max(scores),
                          "queries_below_1": below[:5], "n_below_1": len(below),
                          "repaired_macro": a["repaired_extraction"]["ndcg_at_10_macro_over_domains"],
                          "repaired_min": min(rep_scores), "max_abs_diff_pytrec_vs_rarg_formula": a["max_abs_diff_pytrec_vs_rarg_formula"],
                          "gold_mismatch_vs_rarg_query_file": a["gold_matches_rarg_query_file"] if "gold_matches_rarg_query_file" in a else a["gold_mismatch_vs_rarg_query_file"]}))
        if a["n"] != 423:
            fails.append(f"{arm}: n={a['n']}")
        if arm == "gold":
            if set(below) != dash_led:
                fails.append(f"gold arm: queries below 1.0 {below} are not exactly the '-'-led gold queries {sorted(dash_led)}")
            if min(rep_scores) != 1.0:
                fails.append("gold arm: repaired extraction is not 1.0 everywhere")
        if arm == "absolute" and not (max(scores) == 0.0 and min(rep_scores) == 1.0):
            fails.append("absolute arm: expected RARG-faithful 0.0 everywhere and repaired 1.0 everywhere")
        if arm == "none" and not (max(scores) == 0.0 and max(rep_scores) == 0.0 and a["n_unparsed"] == 0):
            fails.append("negative arm is not 0.0 everywhere")
        if arm == "shuffled":
            if a["max_abs_diff_pytrec_vs_rarg_formula"] > 1e-6:
                fails.append("pytrec_eval disagrees with RARG's binary nDCG formula on shuffled lists")
            if not (0.0 < a["ndcg_at_10_micro_over_queries"] < 100.0):
                fails.append("shuffled arm is not strictly between 0 and 1")
        if a["gold_mismatch_vs_rarg_query_file"]:
            fails.append(f"{arm}: gold differs from the carried gold ids")
    # gold ids in RARG's own query files must equal the benchmark's pinned gold
    rarg_q = RARG_DIR / "data" / "bright" / "queries"
    mism = 0
    for d in scorer.adapter.DOMAINS:
        for l in open(rarg_q / f"{d}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            inst = scorer.instance(d, str(r["id"]))
            if inst is None or sorted(inst["instance_result"]["gold_ids"]) != sorted(r["gold_ids"]):
                mism += 1
    print(json.dumps({"check": "RARG data/bright/queries gold == benchmark pinned gold", "mismatches": mism}))
    if mism:
        fails.append(f"{mism} RARG query rows disagree with the benchmark's gold")
    od = root / "skipped" / "economics"; od.mkdir(parents=True)
    (od / "config.json").write_text(json.dumps({"subset": "economics", "corpus_dir": ""}))
    (od / "results.jsonl").write_text(json.dumps({"query_id": "1", "final_text": "x", "skipped": True}) + "\n")
    try:
        score_files(scorer, [od / "results.jsonl"], require_full=False)
        fails.append("a skipped row was scored")
    except SystemExit as e:
        print(json.dumps({"arm": "skipped", "refused": str(e)[-60:]}))
    print(json.dumps({"self_test": "passed" if not fails else "FAILED", "failures": fails,
                      "known_rarg_parser_defect_queries": sorted(dash_led), "scratch": str(root)}))
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", choices=["bright"], default="bright")
    ap.add_argument("--run", type=Path, help="run directory; scores every <run>/<domain>/output/results.jsonl")
    ap.add_argument("--results", action="append", type=Path, default=[])
    ap.add_argument("--out", type=Path, help="scores.jsonl (with --self-test: a scratch directory)")
    ap.add_argument("--require-full", action="store_true", help="all four domains present with all their queries")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        out = a.out or Path(tempfile.gettempdir())
        out.mkdir(parents=True, exist_ok=True)
        return self_test(out)
    if a.run:
        a.results = a.results + sorted(a.run.glob("*/output/results.jsonl"))
    if not a.results or not a.out:
        ap.error("--run (or --results) and --out are required (or --self-test)")
    res = score_files(Scorer(), a.results, a.require_full)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with (a.out.parent / "verdicts.jsonl").open("w", encoding="utf-8") as f, a.out.open("w", encoding="utf-8") as sf:
        for v in res["verdicts"]:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
            m = v["metrics"]
            sf.write(json.dumps({"id": m["instance_index"], "score": m["score_repaired"],
                                 "score_rarg_extraction": v["score"], "correct": None,
                                 "answer": m["ranked_ids_repaired"][:10], "domain": m["domain"],
                                 "query_id": m["query_id"]}, ensure_ascii=False) + "\n")
    a.out.with_suffix(".aggregate.json").write_text(json.dumps(res["aggregate"], indent=1))
    print(json.dumps(res["aggregate"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
