#!/usr/bin/env python3
"""DataSTORM on the shared backbone, one InsightBench instance per subprocess.

Adapted from DataSTORM (https://github.com/stanford-oval/DataSTORM, commit
29ba2031290e40a388ce548582d4e43bbac05d72, Apache-2.0): the search flags, the insight extraction and the
rewrite step re-implement eval/insight_bench_ablation/run_datastorm_ablation.py of that repository,
and the three prompt strings of the rewrite step are copied from it. Modified: see NOTES.md.

Mirrors DataSTORM's own InsightBench driver (run_datastorm_ablation.py, ablation=baseline): the
orchestrator is run once per instance with the released driver's search flags (:177-192), the raw
insights are the `dlg_turn.summary` of every follow-up node of the resulting tree, in tree order
(:104-122), and -- as in the released driver (:260-262) -- the insights that get graded are those
raw insights rewritten one call each by summarize_each_insight (:68-85). Scoring is NOT done here;
score.py feeds record.json's `insights` (the rewritten list) to the benchmark's evaluator.

    datastorm_run.py --output-dir DIR [--only 0,1,2 | --n N] [--resume] [--timeout-s 14400]
    datastorm_run.py --output-dir DIR --only 0 --rewrite-only    # redo the rewrite from an existing tree

WHAT THE AGENT IS GIVEN. The instance's `goal` as --topic and a Postgres domain holding the
instance's table(s) (insightbench_pg_load.py). --db_description is upstream's own "not provided"
sentence, passed explicitly: neither agent of the comparison gets the dataset description, and
omitting the flag would inject flag-1's hard-coded description
(datatalk_basic_article_generation_costorm.py:374-382, :651-655).

WEB. SERPER_API_KEY passes through. With it set, the orchestrator builds a SerperRM
(costorm.py:302-304) and tree nodes the planner routes to "internet" (tree_simulator.py:462-465,
:639-642) are answered from google.serper.dev snippets (rm.py:371-390;
ENABLE_EXTRA_SNIPPET_EXTRACTION stays False, so no page is fetched). --no_warm_start is passed, as
in the released driver. The egress proxy must allow google.serper.dev.

MODEL. Every orchestrator call goes to OPENAI_BASE_URL / OPENAI_API_KEY (exported as AZURE_OPENAI_*,
the names the code reads) with DATASTORM_MODEL (default: BACKBONE_MODEL). Effort is pinned by
DATASTORM_REASONING_EFFORT: unset OR explicitly empty both mean medium, and the parameter is always
sent (the patched agent would omit it if an empty string reached it, which effort_from_env
prevents). The rewrite runs on DATASTORM_REWRITE_MODEL (default: SMALL_MODEL) with the released
call's parameters (max_tokens=4000, temperature=0, top_p=0.9) plus reasoning_effort from
DATASTORM_REWRITE_REASONING_EFFORT (same rule). The rewrite runs on a different model, so a refusal
there tends to be systematic: the loop stops after DATASTORM_MAX_CONSECUTIVE_FAILURES (default 3)
instances with no success.

ISOLATION (one clean environment per question). Built per instance, inside the loop:
DATASTORM_PG_USER=ds_flag_<flag> (a role granted only that flag's tables) and
DATASTORM_SQL_RESULTS_DIR=<instance dir>/sql_results (created: library.py:606 skips a missing dir).

LOCATIONS. AGENT_DIR is the patched DataSTORM clone, AGENT_VENV its Python environment (default
AGENT_DIR/.venv). INSIGHTBENCH_ADAPTER_DIR names the folder whose dataset_adapter.py resolves an
instance; prepare.sh points it at a generated gold-free stand-in, and without it the benchmark's
own adapter in benchmarks/insightbench is used.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import Counter, deque
from pathlib import Path

HERE = Path(__file__).resolve()
SPEC = HERE.parents[2] / "benchmarks" / "insightbench"
BUILD = Path(os.environ.get("INSIGHTBENCH_ADAPTER_DIR") or SPEC)
DS_DIR = Path(os.environ["AGENT_DIR"])
DS_VENV = Path(os.environ.get("AGENT_VENV") or DS_DIR / ".venv")
MODEL = os.environ.get("DATASTORM_MODEL") or os.environ.get("BACKBONE_MODEL", "gpt-5.6-sol")
REWRITE_MODEL = os.environ.get("DATASTORM_REWRITE_MODEL") or os.environ.get("SMALL_MODEL", "gpt-5.6-luna")
# Upstream's own no-description string, verbatim (datatalk_basic_article_generation_costorm.py:655).
DB_DESCRIPTION = "You have access to a relevant database. The database description is not provided."
# The released driver's command (run_datastorm_ablation.py:182-190, ABLATION baseline adds nothing),
# token for token, apart from --datatalk_engine/--datastorm_main_model (added below with MODEL).
SEARCH_FLAGS = ["--first_level_questions", "2", "--max_tree_depth", "6",
                "--each_level_population_control_num", "3", "--max_global_insights", "30",
                "--expansion_max_questions", "5", "--no_warm_start", "--skip_final_article",
                "--disable_graphs", "--disable_upload_to_azure"]

# ---- the released rewrite step, run_datastorm_ablation.py:40-51 and :68-85, verbatim ----------------
_SUMMARIZE_INDIV_SYSTEM = (
    "Your task is to summarize the findings of an insight into a succinct form. "
    "No need to include how many rows of data are used in the insight."
)
_SUMMARIZE_INDIV_EXAMPLE_INPUT = (
    "The database contains **56 rows of data**, including the 51 omitted rows. It tracks the number "
    "of incidents for different categories (e.g., Hardware, Network, Software, etc.) by month based "
    "on the `opened_at` date. \n\nFrom the visible data, we observe that **Hardware** consistently "
    "reports the highest number of incidents across months, with a peak of 28 incidents in January "
    "2023 and 19 incidents in January 2024."
)
_SUMMARIZE_INDIV_EXAMPLE_OUTPUT = "The Hardware incidents is significantly higher in volume than others"
RELEASED_REWRITE_PARAMS = {"max_tokens": 4000, "temperature": 0, "top_p": 0.9}


def effort_from_env(name: str) -> str:
    """Effort rule: unset OR explicitly empty -> "medium", always sent.

    Returning None for an empty value would omit reasoning_effort and let the run proceed at the
    endpoint's own default with nothing recording that it had.
    """
    return os.environ.get(name, "medium").strip() or "medium"


def _adjust_for_rejection(params: dict, err: Exception) -> list[dict] | None:
    """A 400 that names a released decoding parameter the endpoint refuses: apply the agent's
    OWN rule for gpt-5-family models and report it. Never touches reasoning_effort (fail-closed)."""
    msg = str(getattr(err, "message", None) or err)
    low = msg.lower()
    out = []
    if "top_p" in low and "top_p" in params:
        params.pop("top_p")
        out.append({"param": "top_p", "action": "dropped", "rule": "knowledge_storm/lm.py:33-40 (gpt-5 family)"})
    if "temperature" in low and params.get("temperature") not in (None, 1):
        params["temperature"] = 1
        out.append({"param": "temperature", "action": "set to 1", "rule": "run_datastorm_ablation.py:94 (gpt-5 family)"})
    if "max_tokens" in low and "max_tokens" in params:
        params["max_completion_tokens"] = params.pop("max_tokens")
        out.append({"param": "max_tokens", "action": "renamed max_completion_tokens (same value)", "rule": "OpenAI reasoning-model API"})
    for o in out:
        o["status"] = getattr(err, "status_code", None); o["message"] = msg[:300]
    return out or None


def summarize_each_insight(pred_insights, *, base_url: str, api_key: str, model: str = REWRITE_MODEL,
                           effort: str | None = "medium", client=None):
    """run_datastorm_ablation.py:68-85: one call per insight, the flag-1 exemplar pair, the released
    decoding parameters. Differences, all declared: model (the small model), reasoning_effort,
    a None content becomes "" (the released code would pass None to its judge), and a 400 naming a
    refused parameter is retried under _adjust_for_rejection (sticky for the remaining calls)."""
    info = {"rewrite_model": model, "rewrite_reasoning_effort": effort, "rewrite_params_released": dict(RELEASED_REWRITE_PARAMS),
            "rewrite_param_adjustments": [], "rewrite_finish_reasons": {}, "rewrite_empty": 0, "n_rewrite_calls": 0}
    if not pred_insights:
        info["rewrite_params_final"] = dict(RELEASED_REWRITE_PARAMS)
        return [], info
    from openai import BadRequestError, OpenAI
    client = client or OpenAI(api_key=api_key, base_url=base_url)
    params = dict(RELEASED_REWRITE_PARAMS)
    if effort:
        params["reasoning_effort"] = effort
    finish = Counter(); out = []
    for ins in pred_insights:
        messages = [
            {"role": "system", "content": _SUMMARIZE_INDIV_SYSTEM},
            {"role": "user", "content": _SUMMARIZE_INDIV_EXAMPLE_INPUT},
            {"role": "assistant", "content": _SUMMARIZE_INDIV_EXAMPLE_OUTPUT},
            {"role": "user", "content": ins},
        ]
        for _attempt in range(4):
            info["n_rewrite_calls"] += 1
            try:
                resp = client.chat.completions.create(model=model, messages=messages, **params)
                break
            except BadRequestError as e:
                adj = _adjust_for_rejection(params, e)
                if adj is None:
                    raise
                info["rewrite_param_adjustments"].extend(adj)
        else:
            raise RuntimeError(f"rewrite: still refused after parameter adjustments {info['rewrite_param_adjustments']}")
        ch = resp.choices[0]
        finish[str(ch.finish_reason)] += 1
        content = ch.message.content
        if not content:
            info["rewrite_empty"] += 1
        out.append(content or "")
    info["rewrite_finish_reasons"] = dict(finish)
    info["rewrite_params_final"] = params
    return out, info


# ---- tree -> raw insights -----------------------------------------------------------------------------
def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def extract_follow_up_insights(tree: dict) -> list[str]:
    """The released driver's extract_insights(tree, "follow_up"), verbatim in effect."""
    out = []
    q = deque(tree.get("children", []) or [])
    while q:
        node = q.popleft()
        if node.get("is_follow_up"):
            summary = (node.get("dlg_turn") or {}).get("summary")
            if summary:
                out.append(summary)
        q.extend(node.get("children", []) or [])
    return out


def count_nodes(tree: dict) -> int:
    n = 0
    q = deque(tree.get("children", []) or [])
    while q:
        node = q.popleft(); n += 1
        q.extend(node.get("children", []) or [])
    return n


def count_designations(stdout_log: Path) -> dict:
    """topic_expert.py:48 prints one 'retrieving [...] with designation <d>' per retrieval."""
    c = Counter()
    try:
        text = stdout_log.read_text(encoding="utf-8", errors="ignore")
    except FileNotFoundError:
        return {}
    for part in text.split(" with designation ")[1:]:
        word = ""
        for ch in part:
            if ch.isalpha():
                word += ch
            else:
                break
        for d in ("internet", "question", "SQL"):        # lines can run together without a newline
            if word.startswith(d):
                c[d] += 1; break
        else:
            c["other"] += 1
    return dict(c)


def build_env(base: str, key: str, flag: int, d: Path) -> dict:
    """The per-instance environment, built inside the loop (one clean environment per question)."""
    sql_dir = d / "sql_results"; sql_dir.mkdir(parents=True, exist_ok=True)
    dsp_dir = d / "dsp_cache"; dsp_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ,
           "AZURE_OPENAI_ENDPOINT": base, "AZURE_OPENAI_API_KEY": key,
           # init_co_storm builds the warm-start (CoSTORM) language models at start-up even though
           # --no_warm_start never calls them; with OPENAI_API_TYPE unset it builds AzureOpenAI
           # clients and dies on a missing api_version. The plain-OpenAI branch only stores config.
           "OPENAI_API_TYPE": "openai", "DATASTORM_LITELLM_API_KEY": key,
           # SUQL is off on this path (suql_enabled False); if anything ever reaches it, it is metered
           # instead of going to its default https://api.openai.com/v1 (sql_utils.py:36-38).
           "DATASTORM_SUQL_API_BASE": base,
           "DATATALK_DOMAINS_ROOT": os.environ.get("DATATALK_DOMAINS_ROOT", str(DS_DIR / "datatalk_domains")),
           "DATASTORM_PROMPT_SOURCE": "local",
           # Every call, including the ones the code names by model string, on the one backbone;
           # and no reads from a Redis that other programs on the host share.
           "DATASTORM_MODEL_OVERRIDE": MODEL, "DATASTORM_DISABLE_LLM_CACHE": "1",
           "DATASTORM_REASONING_EFFORT": os.environ.get("DATASTORM_REASONING_EFFORT", "medium"),
           "DATASTORM_PG_HOST": os.environ.get("DATASTORM_PG_HOST", "127.0.0.1"),
           "DATASTORM_PG_PORT": os.environ.get("DATASTORM_PG_PORT", "5439"),
           "DATASTORM_PG_USER": f"ds_flag_{flag}",
           "DATASTORM_SQL_RESULTS_DIR": str(sql_dir),
           # litellm (imported via suql) otherwise fetches its cost map from raw.githubusercontent.com
           # at import; the bundled copy is used instead and nothing on this path prices with it.
           "LITELLM_LOCAL_MODEL_COST_MAP": "True",
           # dspy 2.4.9 joblib cache: off, and its directory off the root filesystem.
           "DSP_CACHEBOOL": "false", "DSP_CACHEDIR": str(dsp_dir),
           "PYTHONUNBUFFERED": "1",
           "PYTHONWARNINGS": "ignore:Pydantic serializer warnings:UserWarning"}
    for k in ("LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_HOST"):
        env.pop(k, None)
    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--only", default=None, help="comma-separated instance indices (0-based)")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--rewrite-only", action="store_true",
                    help="re-run only the rewrite from each instance's existing record/tree (no orchestrator)")
    ap.add_argument("--timeout-s", type=int, default=14400)
    a = ap.parse_args()

    base = os.environ.get("OPENAI_BASE_URL"); key = os.environ.get("OPENAI_API_KEY")
    if not base or not key:
        print("OPENAI_BASE_URL / OPENAI_API_KEY required", file=sys.stderr); return 2
    # knowledge_storm/langfuse_llm.py:34 loads <repo>/secrets.toml into os.environ, which would
    # replace AZURE_OPENAI_ENDPOINT (the meter) with whatever the file names.
    if (DS_DIR / "secrets.toml").exists():
        print(f"refusing: {DS_DIR / 'secrets.toml'} exists and would override the metered endpoint", file=sys.stderr); return 3
    domains_root = Path(os.environ.get("DATATALK_DOMAINS_ROOT", str(DS_DIR / "datatalk_domains")))
    rewrite_effort = effort_from_env("DATASTORM_REWRITE_REASONING_EFFORT")

    adapter_dir = BUILD if (BUILD / "dataset_adapter.py").is_file() else SPEC
    A = _load(adapter_dir / "dataset_adapter.py", "insightbench_adapter")
    idx = [int(x) for x in a.only.split(",")] if a.only else list(range(a.n or A.n_instances()))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for i in idx:
        d = a.output_dir / str(i); d.mkdir(exist_ok=True)
        rp = d / "record.json"
        if a.resume and rp.exists() and not a.rewrite_only:
            prev = json.loads(rp.read_text())
            if prev.get("success") is True:
                recs.append(prev); print(f"  [{i}] resume", flush=True); continue
            # A timed-out or failed record must not be skipped as if it were done.
            # Keep it beside the run for the record and run the instance again.
            rp.rename(d / f"record.failed_{int(time.time())}.json")
            print(f"  [{i}] previous record was not a success; re-running", flush=True)
        inst = A.load_instance(i); ir = inst["instance_result"]
        flag = int(ir.get("flag") or ir.get("instance_id", "").split("-")[-1] or i + 1)
        goal = str(inst.get("goal") or ir.get("goal") or "")
        domain = f"insight_bench/insight_bench_{flag}"
        if a.rewrite_only:
            rec = json.loads(rp.read_text(encoding="utf-8"))
        else:
            if not (domains_root / domain / "db_details.json").is_file():
                print(f"  [{i}] refusing: no domain {domains_root / domain} (run insightbench_pg_load.py --only {flag})",
                      file=sys.stderr); return 3
            env = build_env(base, key, flag, d)
            rec = {"instance": i, "flag": flag, "instance_id": ir.get("instance_id"), "goal": goal,
                   "domain": domain, "model": MODEL, "adapter_dir": str(adapter_dir),
                   "reasoning_effort": env["DATASTORM_REASONING_EFFORT"], "db_description": DB_DESCRIPTION,
                   "search_flags": SEARCH_FLAGS, "insight_source": "follow_up",
                   "pg_user": env["DATASTORM_PG_USER"], "sql_results_dir": env["DATASTORM_SQL_RESULTS_DIR"],
                   "web_mode": "serper" if env.get("SERPER_API_KEY") else "none"}
            cmd = [str(DS_VENV / "bin" / "python"), str(DS_DIR / "datatalk_basic_article_generation_costorm.py"),
                   "--output_dir", str(d / "run"), "--topic", goal, "--domain", domain,
                   "--db_description", DB_DESCRIPTION, "--datatalk_engine", MODEL, "--datastorm_main_model", MODEL,
                   *SEARCH_FLAGS]
            t0 = time.time()
            with (d / "stdout.log").open("w") as out, (d / "stderr.log").open("w") as err:
                try:
                    p = subprocess.run(cmd, cwd=str(DS_DIR), env=env, stdout=out, stderr=err, timeout=a.timeout_s)
                    rec["rc"] = p.returncode
                except subprocess.TimeoutExpired:
                    rec["rc"] = None; rec["error"] = f"timeout after {a.timeout_s}s"
            rec["orchestrator_elapsed_s"] = round(time.time() - t0, 1)
            rec["designations"] = count_designations(d / "stdout.log")
            rec["n_internet_retrievals"] = rec["designations"].get("internet", 0)
            trees = sorted(glob.glob(str(d / "run" / "*" / "tree.json")))
            if trees:
                tree = json.loads(Path(trees[-1]).read_text(encoding="utf-8"))
                rec.update(tree_path=trees[-1], n_nodes=count_nodes(tree), insights_raw=extract_follow_up_insights(tree))
            else:
                rec.update(tree_path=None, n_nodes=None, insights_raw=[])
                rec.setdefault("error", f"no tree.json (rc={rec.get('rc')}); see stderr.log")
            rec["n_insights_raw"] = len(rec["insights_raw"])
        # The released driver grades the rewritten insights (run_datastorm_ablation.py:260-262).
        t1 = time.time()
        try:
            rw, info = summarize_each_insight(rec.get("insights_raw") or [], base_url=base, api_key=key,
                                              model=REWRITE_MODEL, effort=rewrite_effort)
            rec.update(info); rec["insights"] = rw; rec["rewrite_error"] = None
        except Exception as e:                                                     # noqa: BLE001
            rec["insights"] = []; rec["rewrite_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rec["rewrite_elapsed_s"] = round(time.time() - t1, 1)
        rec["n_rewrites"] = len(rec["insights"])
        rec["elapsed_s"] = round((rec.get("orchestrator_elapsed_s") or 0) + rec["rewrite_elapsed_s"], 1)
        rec["success"] = bool(rec["insights"]) and rec["n_rewrites"] == rec.get("n_insights_raw") and not rec["rewrite_error"]
        rp.write_text(json.dumps(rec, ensure_ascii=False, indent=2))
        recs.append(rec)
        msg = rec.get("error") or rec.get("rewrite_error")
        print(f"  [{i}] flag-{flag} rc={rec.get('rc')} nodes={rec.get('n_nodes')} raw={rec.get('n_insights_raw')} "
              f"rewritten={rec['n_rewrites']} internet={rec.get('n_internet_retrievals')} {rec['elapsed_s']}s"
              + (f"  ERR: {msg[:100]}" if msg else ""), flush=True)
        # Stop on a run of consecutive failures. The rewrite above runs on a
        # DIFFERENT model with the released decoding parameters, so a refusal there is likely to be
        # systematic rather than per-instance; without this the run pays for every orchestrator tree
        # and grades none of them, because `success` requires a clean rewrite.
        _max_consec = int(os.environ.get("DATASTORM_MAX_CONSECUTIVE_FAILURES", "3"))
        _tail = recs[-_max_consec:]
        if _max_consec > 0 and len(_tail) == _max_consec and not any(r.get("success") for r in _tail):
            print(f"aborting: {_max_consec} consecutive failures; last error: {str(msg)[:200]}",
                  file=sys.stderr, flush=True)
            break
    if len(recs) != len(idx):
        print(f"stopped early: {len(recs)} of {len(idx)} instances", file=sys.stderr, flush=True)
    ok = sum(1 for r in recs if r.get("success"))
    (a.output_dir / "_summary.json").write_text(json.dumps({"n": len(recs), "success": ok, "model": MODEL,
                                                            "rewrite_model": REWRITE_MODEL}, indent=2))
    print(json.dumps({"n": len(recs), "success": ok})); return 0 if ok == len(recs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
