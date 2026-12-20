"""Row loader for InsightBench: 100 business-analytics insight-generation tasks.

One instance is a natural-language analysis goal, one CSV table (two for nine instances), a set of
gold "planted" insights and a gold summary.

The agent sees the goal and the table(s). It does not see the metadata's `dataset_description`,
`role` or `header`: the benchmark's own agent (insightbench/agents.py::Agent) is constructed with
the table paths and `goal` only, and a header can name the subject of a gold insight.

The goal is the real per-instance goal. insightbench/main.py never passes `goal` to agents.Agent,
so the shipped entry point runs the paper's "w/ generic goal" condition (agents.py default "I want
to find interesting trends in this dataset"). Here `metadata["goal"]` is read from every
flag-N.json and passed through verbatim.

Sources, both pinned, both fetched at materialize time into `$COMPARE_WORK/datasets/insightbench/`
(or the folder named by INSIGHTBENCH_SOURCE_CACHE):
  benchmark data  github.com/ServiceNow/insight-bench @ 33c27c1282cb7ed73267d36fb84e27b6ea8aac2b
                  mirror: Hugging Face dataset ServiceNow/insight_bench @ fd1a1cad6ee9...
  SOTA agent      github.com/stanford-oval/DataSTORM @ 29ba2031290e40a388ce548582d4e43bbac05d72
                  results/insight_bench/{scores,baseline_scores}/pred_gt_{1..100}.json
Nothing is fetched at container run time.

Only four numbers per instance are taken out of the DataSTORM result files. Those files still
carry gold insight strings (`score_insights_dict[*].gt_insight`), so they are read for their
per-instance scalars only (score_insights, score_summary, and the two Qwen columns); no text from
them is ever written into an instance.

What the release contains (counted from the files):
  100 flag-N.json, 428 gold insights, of which 13 are empty strings
      (flag-36 all five, flag-41 two, flags 34/51/97/98/99/100 one each) -> 415 non-empty golds.
  113 CSVs. Every dataset_csv_path resolves; 9 instances carry a second "-sysuser" table
      (flags 14,15,18,21,28,61,62,65,68). Primary CSV 63 KB - 214 KB, 10.6 MB total.
  48 distinct primary tables by md5 across the 100 instances; one table serves 31 instances
      (flags 47-62 and 80-94) and flags 97-100 are four identical instances (same table,
      same goal, same six golds). `cluster_id` carries that md5 so the evaluator can report a
      cluster-robust interval.
  No difficulty field exists in the release, and `category` is inconsistent free text
      (11 spellings). `domain` below is the normalisation.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import threading
import urllib.request
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------------------
# Pinned sources
# --------------------------------------------------------------------------------------
IB_REPO = "ServiceNow/insight-bench"
IB_COMMIT = "33c27c1282cb7ed73267d36fb84e27b6ea8aac2b"
IB_TARBALL = f"https://codeload.github.com/{IB_REPO}/tar.gz/{IB_COMMIT}"
IB_HF_REPO = "ServiceNow/insight_bench"
IB_HF_REV = "fd1a1cad6ee96be83d1949db1a3eef6b7b992934"

DS_REPO = "stanford-oval/DataSTORM"
DS_COMMIT = "29ba2031290e40a388ce548582d4e43bbac05d72"
DS_TARBALL = f"https://codeload.github.com/{DS_REPO}/tar.gz/{DS_COMMIT}"

# sha256 over the sorted (relative path, file sha256) list of the 100 flag-N.json files plus
# every CSV in data/notebooks/csvs/. A GitHub tarball is not byte-stable (gzip headers), but
# its content is; this is the check that the pinned revision delivers the files this build was
# made from.
IB_CONTENT_DIGEST = "7cc74333490060628089c9007074062d722b35601da38f44d672a5cec84e6e86"

DEFAULT_SPLIT = "test"
N_INSTANCES = 100
N_GOLD_INSIGHTS = 428
N_GOLD_INSIGHTS_NONEMPTY = 415

# The release's `category` strings, verbatim on the left. Eleven spellings for seven domains.
_DOMAIN_MAP = {
    "Incidents Management": "incident",
    "Incidents Management.": "incident",
    "Incident Management": "incident",
    "Finance Management": "finance",
    "Financial Management": "finance",
    "Goal Management": "goal",
    "Strategic Goal Management": "goal",
    "User Management": "user",
    "Asset Management": "asset",
    "Asset Management & User Management": "asset_and_user",
    "Finance Management and User Management": "finance_and_user",
}

_LOCK = threading.Lock()
_SRC_ROOT: Path | None = None
_CMP: dict[int, dict[str, Any]] | None = None


def _cache_dir() -> Path:
    env = os.environ.get("INSIGHTBENCH_SOURCE_CACHE")
    if env:
        return Path(env)
    # Imported here so that the module itself loads where the `compare` package is not installed.
    from compare.paths import DATASETS
    return DATASETS / "insightbench"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".part{os.getpid()}")
    req = urllib.request.Request(url, headers={"User-Agent": "insightbench-materialize"})
    with urllib.request.urlopen(req, timeout=900) as r:
        tmp.write_bytes(r.read())
    os.replace(tmp, dest)


def _content_digest(root: Path) -> str:
    h = hashlib.sha256()
    rels = [f"data/notebooks/flag-{i}.json" for i in range(1, N_INSTANCES + 1)]
    rels += sorted(f"data/notebooks/csvs/{p.name}" for p in (root / "data/notebooks/csvs").iterdir())
    for rel in rels:
        h.update(rel.encode())
        h.update(b"\0")
        h.update(hashlib.sha256((root / rel).read_bytes()).hexdigest().encode())
        h.update(b"\n")
    return h.hexdigest()


def _fetch_from_hf(root: Path) -> None:
    """Mirror path: pull the same files one by one from the pinned HF revision.

    Used only if the GitHub tarball is unreachable. The HF dataset carries json/flag-N.json
    and notebooks/csvs/*.csv; they are written into the same layout the tarball produces so
    everything downstream is source-agnostic.
    """
    base = f"https://huggingface.co/datasets/{IB_HF_REPO}/resolve/{IB_HF_REV}"
    (root / "data/notebooks/csvs").mkdir(parents=True, exist_ok=True)
    needed_csvs: set[str] = set()
    for i in range(1, N_INSTANCES + 1):
        dest = root / f"data/notebooks/flag-{i}.json"
        if not dest.is_file():
            _download(f"{base}/json/flag-{i}.json", dest)
        d = json.loads(dest.read_text(encoding="utf-8"))
        for key in ("dataset_csv_path", "user_dataset_csv_path"):
            p = d.get(key)
            if p:
                needed_csvs.add(Path(p).name)
    for name in sorted(needed_csvs):
        dest = root / "data/notebooks/csvs" / name
        if not dest.is_file():
            _download(f"{base}/notebooks/csvs/{name}", dest)


def _source_root() -> Path:
    """The extracted, verified InsightBench release. Fetched once, at materialize time."""
    global _SRC_ROOT
    if _SRC_ROOT is not None:
        return _SRC_ROOT
    with _LOCK:
        if _SRC_ROOT is not None:
            return _SRC_ROOT
        cache = _cache_dir()
        root = cache / f"insight-bench-{IB_COMMIT}"
        if not (root / "data/notebooks/flag-100.json").is_file():
            tgz = cache / f"insight-bench-{IB_COMMIT}.tar.gz"
            try:
                if not tgz.is_file():
                    _download(IB_TARBALL, tgz)
                with tarfile.open(tgz, "r:gz") as tf:
                    members = [m for m in tf.getmembers()
                               if "/data/notebooks/" in m.name and not m.name.endswith(".ipynb")]
                    cache.mkdir(parents=True, exist_ok=True)
                    tf.extractall(cache, members=members)
            except Exception as exc:            # noqa: BLE001 - fall back to the pinned mirror
                print(f"  insightbench: GitHub tarball unusable ({type(exc).__name__}: {exc}); "
                      f"falling back to the pinned HuggingFace revision {IB_HF_REV[:12]}")
                _fetch_from_hf(root)
        missing = [i for i in range(1, N_INSTANCES + 1)
                   if not (root / f"data/notebooks/flag-{i}.json").is_file()]
        if missing:
            raise RuntimeError(f"InsightBench source incomplete: missing flags {missing[:5]}...")
        got = _content_digest(root)
        if got != IB_CONTENT_DIGEST:
            raise RuntimeError(
                "InsightBench source content digest mismatch: expected "
                f"{IB_CONTENT_DIGEST}, got {got}. The pinned revision "
                f"{IB_COMMIT[:12]} is supposed to be immutable; refusing to build instances "
                "against data that is not the data the comparator's bar was measured on.")
        _SRC_ROOT = root
        return root


def _comparator_scores() -> dict[int, dict[str, Any]]:
    """Per-instance published scores for DataSTORM and its AgentPoirot baseline.

    Scalars only. `score_insights_dict[*].gt_insight` in these same files still holds gold
    strings; nothing but the four numbers is read, and nothing from these files is ever written
    into an instance's prompt or staged data.

    Field mapping, from DataSTORM's results/README.md:
        Insight recall, gpt-4o     -> score_insights                (both systems)
        Insight recall, Qwen3-30B  -> score_insights_Qwen3-30B-A3B-Instruct-2507
        Summary, gpt-4o            -> score_llm_predicted_summary   (DataSTORM)
                                      score_summary                 (baseline)
    `score_summary` is also read for DataSTORM: it is that system's raw (not LLM-condensed)
    summary, the like-for-like partner for a single-shot agent's own summary.
    """
    global _CMP
    if _CMP is not None:
        return _CMP
    with _LOCK:
        if _CMP is not None:
            return _CMP
        cache = _cache_dir()
        root = cache / f"DataSTORM-{DS_COMMIT}"
        out: dict[int, dict[str, Any]] = {}
        try:
            if not (root / "results/insight_bench/scores/pred_gt_100.json").is_file():
                tgz = cache / f"DataSTORM-{DS_COMMIT}.tar.gz"
                if not tgz.is_file():
                    _download(DS_TARBALL, tgz)
                with tarfile.open(tgz, "r:gz") as tf:
                    members = [m for m in tf.getmembers() if "/results/insight_bench/" in m.name]
                    cache.mkdir(parents=True, exist_ok=True)
                    tf.extractall(cache, members=members)
            qwen = "score_insights_Qwen3-30B-A3B-Instruct-2507"
            for i in range(1, N_INSTANCES + 1):
                ds = json.loads((root / f"results/insight_bench/scores/pred_gt_{i}.json")
                                .read_text(encoding="utf-8"))
                ap = json.loads((root / f"results/insight_bench/baseline_scores/pred_gt_{i}.json")
                                .read_text(encoding="utf-8"))
                out[i] = {
                    "datastorm_insight_geval_gpt4o": float(ds["score_insights"]),
                    "datastorm_insight_geval_qwen3_30b": float(ds[qwen]),
                    "datastorm_summary_llm_geval_gpt4o": float(ds["score_llm_predicted_summary"]),
                    "datastorm_summary_raw_geval_gpt4o": float(ds["score_summary"]),
                    "agentpoirot_insight_geval_gpt4o": float(ap["score_insights"]),
                    "agentpoirot_insight_geval_qwen3_30b": float(ap[qwen]),
                    "agentpoirot_summary_geval_gpt4o": float(ap["score_summary"]),
                    "n_scored_golds_datastorm": len(ds["score_insights_dict"]),
                    "source": f"github.com/{DS_REPO}@{DS_COMMIT[:12]} results/insight_bench",
                }
        except Exception as exc:                # noqa: BLE001
            print(f"  insightbench: comparator per-instance scores unavailable "
                  f"({type(exc).__name__}: {exc}); the paired/cluster-robust columns will be "
                  f"reported as null and the headline is unaffected.")
            out = {}
        _CMP = out
        return out


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    return N_INSTANCES


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    if not 0 <= index < N_INSTANCES:
        raise IndexError(f"index {index} out of range; InsightBench holds {N_INSTANCES} datasets")
    root = _source_root()
    flag = index + 1
    d = json.loads((root / f"data/notebooks/flag-{flag}.json").read_text(encoding="utf-8"))
    meta = d.get("metadata") or {}
    goal = str(meta.get("goal") or "").strip()
    if not goal:
        raise RuntimeError(f"flag-{flag}: empty goal; the real goal is the whole task")

    primary = root / str(d["dataset_csv_path"])
    if not primary.is_file():
        raise RuntimeError(f"flag-{flag}: {primary} missing")
    companion_rel = d.get("user_dataset_csv_path")
    companion = root / str(companion_rel) if companion_rel else None
    if companion is not None and not companion.is_file():
        raise RuntimeError(f"flag-{flag}: companion table {companion} missing")

    insights = [str(x) for x in (d.get("insights") or [])]
    summary = str(d.get("summary") or "")
    if not summary.strip():
        raise RuntimeError(f"flag-{flag}: empty gold summary")
    n_empty = sum(1 for x in insights if not x.strip())

    category = str(meta.get("category") or "").strip()
    domain = _DOMAIN_MAP.get(category)
    if domain is None:
        raise RuntimeError(f"flag-{flag}: unmapped category {category!r}; the domain arm must be "
                           f"explicit, not guessed")

    cluster_id = hashlib.md5(primary.read_bytes()).hexdigest()
    cmp_scores = _comparator_scores().get(flag, {})

    header = primary.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    columns = [c.strip() for c in re.split(r",(?![^\"]*\"(?:[^\"]*\"[^\"]*\")*[^\"]*$)", header)]

    inst = {
        "global_index": index,
        "split": split,
        "flag": flag,
        "goal": goal,
        "tables": {
            "primary": {"path": str(primary), "name": primary.name,
                        "n_columns": len(columns), "size_bytes": primary.stat().st_size},
            "companion": ({"path": str(companion), "name": companion.name,
                           "size_bytes": companion.stat().st_size} if companion else None),
        },
        "instance_result": {
            # `insights` and `summary` are the output field names the task declares, so the
            # emitter's oracle picks them up directly.
            "insights": insights,
            "summary": summary,
            "flag": flag,
            "instance_index": index,
            # Stratum label. Seven domains, derived from eleven free-text `category` spellings.
            # The emitter refuses a prefix that would drop one of these entirely.
            "domain": domain,
            "raw_category": category,
            "n_gold_insights": len(insights),
            "n_gold_insights_empty": n_empty,
            "has_companion_table": companion is not None,
            # md5 of the primary CSV: 100 instances rest on 48 distinct tables, one of which
            # serves 31 instances. Aggregation clusters on this.
            "cluster_id": cluster_id,
            "comparator_published": cmp_scores,
            "upstream": {
                "repo": IB_REPO, "commit": IB_COMMIT,
                "file": f"data/notebooks/flag-{flag}.json",
                "hf_mirror": f"{IB_HF_REPO}@{IB_HF_REV}",
                "content_digest": IB_CONTENT_DIGEST,
            },
        },
    }
    json.dumps(inst, sort_keys=True, default=str)
    return inst


if __name__ == "__main__":
    import collections

    doms = collections.Counter()
    clusters = collections.Counter()
    tot = emp = 0
    for i in range(N_INSTANCES):
        r = load_instance(i)["instance_result"]
        doms[r["domain"]] += 1
        clusters[r["cluster_id"]] += 1
        tot += r["n_gold_insights"]
        emp += r["n_gold_insights_empty"]
    print(f"{N_INSTANCES} instances, {tot} gold insights ({emp} empty -> {tot - emp} real)")
    print(f"domains: {dict(doms)}")
    print(f"distinct primary tables: {len(clusters)}, largest cluster {max(clusters.values())}")
