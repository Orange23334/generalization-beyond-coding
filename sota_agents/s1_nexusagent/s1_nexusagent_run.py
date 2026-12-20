#!/usr/bin/env python3
"""Batch runner for S1-NexusAgent: biomni_eval1, chembench, matscibench.

Upstream ships no batch runner. `nexus_cli.py` is an interactive terminal interface that writes conversation
logs, not per-question answer files. The programmatic entry is
`workflow.graph.get_enhanced_science_graph()`, a compiled LangGraph; this script builds it once and
`astream`s it per question.

Run from the S1-NexusAgent checkout (it imports `workflow.*`); run.sh of this recipe does that inside the
per-question jail:

    cd "$AGENT_DIR"
    "$AGENT_VENV/bin/python" /path/to/s1_nexusagent_run.py \
        --questions questions.jsonl --output-dir out --limit 1

Environment (NOTES.md says why each is what it is):
    DEEPSEEK_BASE_URL, DEEPSEEK_API_KEY, DEEPSEEK_V3_MODEL, DEEPSEEK_V3_2_MODEL   backbone
    OPENAI_API_KEY                any non-empty string; an OpenAIEmbeddings object is constructed
                                  at import time and never issues a request
    SANDBOX_URL                   default http://localhost:9001
    NEXUS_USE_RESPONSES_API=0     restore upstream's ChatDeepSeek

## Two rules this runner follows deliberately

**Every question gets a record, including the ones that fail.** A runner that drops a question when its
session dies exits 0 and lets the score be computed over the survivors. A failure that leaves no trace is
worse than a failure. Errors are recorded with `status: "error"` and the traceback, and are never scored
as answers.

**The run asserts it wrote as many records as it read samples** before printing a summary. That
assertion is the whole defence against the above.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import os
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

# Node names the graph emits. A record that lacks one of them did not traverse the whole scaffold;
# a generic pattern such as "tool|plan" proves nothing, because both words occur in ordinary prose.
EXPECTED_NODES = {
    "unknown_talk_check", "unknown_intent_detect", "skill_match",
    "unknown_retrieval_tools", "unknown_planner", "unknown_execute", "unknown_report",
}


def load_samples(path: Path) -> list[dict]:
    samples = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "question" not in obj:
            raise SystemExit(f"{path}:{i+1} has no 'question' field: {sorted(obj)[:8]}")
        obj.setdefault("id", str(i))
        samples.append(obj)
    return samples


def _text_of(message: Any) -> str:
    """Content may be a str or a list of Responses-API blocks; join the text blocks.

    Not defensive dressing: binding tools on gpt-5.6-sol requires /v1/responses, and on that path
    langchain-openai >=1.0 returns `content` as a list of blocks. `str()` on it would produce a
    Python repr of the list rather than the model's text, without raising.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return str(content)


async def run_one(graph: Any, sample: dict, timeout_s: float) -> dict:
    from langchain_core.callbacks import UsageMetadataCallbackHandler
    from workflow.graph import get_traced_run_config

    thread_id = str(uuid.uuid4())
    usage_cb = UsageMetadataCallbackHandler()
    config = get_traced_run_config(
        base_config={"configurable": {"thread_id": thread_id}, "recursion_limit": 200},
        session_id=thread_id,
    )
    # AFTER get_traced_run_config: it assigns cfg["callbacks"] outright when Langfuse is
    # configured, so a handler placed in base_config would be dropped.
    config["callbacks"] = list(config.get("callbacks") or []) + [usage_cb]

    record: dict[str, Any] = {
        "id": sample["id"],
        "question": sample["question"],
        "gold": sample.get("gold", sample.get("answer")),
        "thread_id": thread_id,
        # Carried through from the question file. The evaluators need it: biomni_eval1's dispatches
        # on `task_name` and every spec's reads `kind`/`expected` from here. Without it a record
        # could not be scored without re-reading the question file and matching by id, which is one
        # more place for the two to drift apart.
        "instance_result": sample.get("instance_result"),
        "answer_field": sample.get("answer_field"),
        "output_names": sample.get("output_names"),
    }
    node_path: list[str] = []
    final_state: dict[str, Any] = {}
    custom_events: list[dict] = []
    started = time.time()
    try:
        async def _drive() -> None:
            async for mode, data in graph.astream(
                {"messages": [{"role": "user", "content": sample["question"]}]},
                stream_mode=["updates", "custom"],
                config=config,
            ):
                if mode == "updates" and isinstance(data, dict):
                    for node, payload in data.items():
                        node_path.append(node)
                        if isinstance(payload, dict):
                            final_state.update(payload)
                elif mode == "custom" and isinstance(data, dict):
                    custom_events.append(data)

        await asyncio.wait_for(_drive(), timeout=timeout_s)
        record["status"] = "ok"
    except asyncio.TimeoutError:
        record["status"] = "timeout"
        record["error"] = f"exceeded {timeout_s}s"
    except Exception as exc:  # recorded, never dropped
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()

    # Record assembly is inside its own guard. `messages` can come back as a single AIMessage rather
    # than a list (the add_messages reducer accepts either); an exception raised here, outside a guard,
    # would escape and NO record would be written, which is precisely the failure this runner exists
    # to prevent.
    try:
        # THE ANSWER IS NOT IN THE MESSAGE LIST. report_node's last AIMessage carries
        # `summary_output` -- `{"title": ..., "url": ...}` -- while `report_content`, the actual
        # answer, goes out only as a custom stream event (`report.py:136`,
        # `writer({"type": "report", ..., "content": report_content, ...})`).
        #
        # Reading the last message instead yields the title object for every question while the status
        # is "ok" and all seven scaffold nodes are present. A completed traversal is not an answer.
        report = next((e for e in reversed(custom_events)
                       if isinstance(e, dict) and e.get("type") == "report"), None)
        if report and report.get("content"):
            record["answer"] = str(report["content"])
            record["answer_source"] = "custom report event"
        else:
            messages = final_state.get("messages") or final_state.get("all_messages") or []
            if not isinstance(messages, list):
                messages = [messages]
            record["answer"] = _text_of(messages[-1]) if messages else ""
            record["answer_source"] = "last message (no report event seen)"
        record["report_title"] = (report or {}).get("title")
    except Exception as exc:
        record["answer"] = ""
        record.setdefault("status", "error")
        record["record_error"] = f"{type(exc).__name__}: {exc}"
        record["record_traceback"] = traceback.format_exc()
    record["node_path"] = node_path
    # The scaffold gate: a run that never reached the planner or the executor is not this system,
    # whatever number it produced.
    record["nodes_seen"] = sorted(set(node_path) & EXPECTED_NODES)
    record["nodes_missing"] = sorted(EXPECTED_NODES - set(node_path))
    # THE STATE KEY IS `candidate_tools`, not `selected_tools`. retrieval.py:50 binds
    # `selected_tools` as a LOCAL and returns `Command(update={"candidate_tools": tool_infos, ...})`
    # -- the name that looks right never reaches the state, and reading it records 0 tools on every run.
    tools = final_state.get("candidate_tools") or []
    if not isinstance(tools, list):
        tools = [tools]
    record["candidate_tools"] = [t.get("name") if isinstance(t, dict) else str(t) for t in tools]
    record["n_candidate_tools"] = len(tools)
    # The retrieval node also announces them on the custom stream; keep both so a divergence
    # between the two is visible rather than silent.
    tool_ev = next((e for e in custom_events
                    if isinstance(e, dict) and e.get("type") == "tools"), None)
    record["tools_event"] = (tool_ev or {}).get("tools")
    # The intent node writes `intent_tool_retrieval_context` (domain_filter + search_queries), not
    # `intent`; reading the wrong key records null on every run.
    record["intent"] = final_state.get("intent_tool_retrieval_context") or final_state.get("intent")
    record["usage"] = dict(getattr(usage_cb, "usage_metadata", {}) or {})
    # The executed code and each subtask are kept so a run can answer "which tools did the agent
    # actually call" from its own artifacts; `tools_event` only says which tools the retriever
    # OFFERED, which is a different question.
    record["exec_events"] = [
        {k: (str(v)[:4000] if k == "content" else v) for k, v in e.items()}
        for e in custom_events
        if isinstance(e, dict) and e.get("type") in ("execute_start", "execute_stream", "execute_done", "subtask")
    ]
    record["custom_event_types"] = sorted({str(e.get("type")) for e in custom_events
                                           if isinstance(e, dict)})
    record["elapsed_s"] = round(time.time() - started, 2)
    return record


ANSWER_FILE_DEFAULT = "/workspace/answer.json"


def _answer_file_client(answer_file: str):
    """The benchmark's answer channel, made real in the agent's sandbox.

    The instruction of every question -- the text the coding agent receives -- says to write the answer to
    /workspace/answer.json, and the coding agent is graded from exactly that file. The sandbox runs as
    `gem`; `/workspace` is not in its image and that user cannot create it. Without the directory the
    executor still reports writing the file and no file exists anywhere. The directory has to exist
    before a run -- recreate it after any container restart:

        docker exec -u root nexus-aio-sandbox sh -c 'mkdir -p /workspace && chown gem:gem /workspace'

    The runner clears the file before each question and reads it after, so each record holds what
    that question left there. Sound only one question at a time: the sandbox is shared.
    """
    from agent_sandbox import Sandbox

    client = Sandbox(base_url=os.environ.get("SANDBOX_URL", "http://localhost:9001"))
    d = os.path.dirname(answer_file)
    probe = client.shell.exec_command(
        command=f"test -d {shlex.quote(d)} && test -w {shlex.quote(d)} && echo writable || echo missing")
    if (probe.data.output or "").strip() != "writable":
        raise SystemExit(f"{d} is not a writable directory in the sandbox; create it first:\n"
                         f"    docker exec -u root nexus-aio-sandbox sh -c 'mkdir -p {d} && chown gem:gem {d}'")
    return client


S1_DIR = Path(os.environ.get("S1_DIR") or os.environ.get("AGENT_DIR") or Path.cwd())
SANDBOX_CONTAINER = os.environ.get("S1_SANDBOX_CONTAINER", "nexus-aio-sandbox")
# S1's executor writes `from workflow.tools.<module> import ...` inside <execute>, and that code runs in
# the sandbox, where no `workflow` package exists unless it is mounted; without it the agent runs without its
# 101 tools. The package is mounted read-only (workflow/ ONLY: the checkout root holds nexus_agent.log with
# earlier questions' answers, .git and .env.template), and its dependencies are a pip --target layer built for
# the sandbox image's own Python 3.10 inside a throwaway container of that image (sandbox_site/ of this recipe).
S1_SANDBOX_SITE = Path(os.environ.get("S1_SANDBOX_SITE")
                       or Path(os.environ.get("COMPARE_WORK", "work")) / "services" / "s1_nexusagent" / "sandbox-site")
_SBX_S1 = "/opt/s1"             # /opt/s1/workflow
_SBX_SITE = "/opt/s1-site"      # boot/sitecustomize.py + py310/
_SANDBOX: dict[str, Any] = {"state_dir": None, "container_id": None, "tools": False, "preflight_done": False}


def _sandbox_override(proxy: str) -> str:
    """Compose override for S1's sandbox service: egress-proxy environment and, with the tool layer on, S1's
    package, its dependencies and the environment its tools need at import and at call time.

    No secret VALUE is written to the file: DEEPSEEK_API_KEY, TAVILY_API_KEY and MP_API_KEY appear as
    ${NAME}, which docker compose fills from this process's environment when it creates the container.
    """
    # host.docker.internal is the usage meter (SANDBOX_METER_URL): straight to the Docker bridge, never via the proxy.
    no_proxy = "localhost,127.0.0.1,host.docker.internal"
    env = {k: proxy for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "PROXY_SERVER")}
    env.update({"NO_PROXY": no_proxy, "no_proxy": no_proxy})
    volumes: list[str] = []
    if _SANDBOX["tools"]:
        meter = os.environ["SANDBOX_METER_URL"].rstrip("/")
        model = os.environ.get("DEEPSEEK_V3_MODEL") or os.environ.get("BACKBONE_MODEL", "gpt-5.6-sol")
        env.update({
            # Version-neutral on purpose: python-server and jupyter-lab (Python 3.12) inherit it too, so it names
            # only boot/, whose sitecustomize adds /opt/s1 and py310/ for CPython 3.10 (the kernel) alone.
            "PYTHONPATH": f"{_SBX_SITE}/boot",
            # In-sandbox LLM clients -- tools_config.py:17, bio_database.py:35, bio_literature.py, bio_genomics.py,
            # biomini_eval_tools.py:38 -- reach the model endpoint only through the run's usage meter.
            "DEEPSEEK_BASE_URL": f"{meter}{os.environ.get('OPENAI_BASE_PATH', '')}",
            "OPENAI_BASE_URL": f"{meter}{os.environ.get('OPENAI_BASE_PATH', '')}",
            "DEEPSEEK_V3_MODEL": model,
            "DEEPSEEK_V3_2_MODEL": os.environ.get("DEEPSEEK_V3_2_MODEL") or model,
            "SEARCH_MODEL": os.environ.get("SEARCH_MODEL") or model,
            "DEEPSEEK_API_KEY": "${DEEPSEEK_API_KEY:?DEEPSEEK_API_KEY must be set for S1's sandbox tools}",
            # Constructor-only: tools/__init__.py:398 builds an OpenAIEmbeddings that never sends
            # a request; OPENAI_API_KEY is read only by normal.py's provider-search shim, which Tavily replaces.
            "EMBEDDING_API_KEY": "dummy-not-used",
            "OPENAI_API_KEY": "dummy-not-used",
            # S1's published Tavily search. web_search runs only as code in
            # this container, so exporting it on the host alone changes nothing.
            "NEXUS_UPSTREAM_SEARCH": "1",
            "TAVILY_API_KEY": "${TAVILY_API_KEY:?TAVILY_API_KEY must be set: NEXUS_UPSTREAM_SEARCH=1}",
            # Patch 0005 applies to the in-sandbox clients as well: unset -> medium, explicitly empty -> omitted.
            "S1_REASONING_EFFORT": os.environ.get("S1_REASONING_EFFORT", "medium"),
        })
        if os.environ.get("MP_API_KEY"):   # the ten Materials Project tools
            env["MP_API_KEY"] = "${MP_API_KEY}"
        volumes = [f"{S1_DIR / 'workflow'}:{_SBX_S1}/workflow:ro", f"{S1_SANDBOX_SITE}:{_SBX_SITE}:ro"]
    for k, v in env.items():
        if '"' in v or "\n" in v or ("$" in v and not v.startswith("${")):
            raise SystemExit(f"refusing to write sandbox env {k}: its value would need YAML/compose escaping")
    text = "services:\n  aio-sandbox:\n    environment:\n" + "".join(f"      {k}: \"{v}\"\n" for k, v in env.items())
    if volumes:
        text += "    volumes:\n" + "".join(f"      - \"{v}\"\n" for v in volumes)
    return text


def _check_sandbox_site() -> None:
    """Refuse before any container exists if the tool layer is incomplete or unreadable by the sandbox user."""
    need = [S1_SANDBOX_SITE / "boot" / "sitecustomize.py", S1_SANDBOX_SITE / "py310" / ".complete",
            S1_DIR / "workflow" / "__init__.py", S1_DIR / "workflow" / "tools" / "__init__.py"]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise SystemExit(f"S1 sandbox tool layer incomplete, missing: {missing}")
    # The sandbox runs as gem (uid 1000): read-only bind mounts are read through the 'other' permission bits.
    unreadable = []
    for root in (S1_DIR / "workflow", S1_SANDBOX_SITE / "boot"):
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d != "__pycache__"]
            if os.stat(dp).st_mode & 0o005 != 0o005:
                unreadable.append(dp)
            unreadable += [os.path.join(dp, n) for n in fns
                           if n.endswith(".py") and not os.stat(os.path.join(dp, n)).st_mode & 0o004]
    if unreadable:
        raise SystemExit(f"{len(unreadable)} path(s) under the sandbox mounts are not readable by the sandbox user, "
                         f"e.g. {unreadable[:3]}; run: chmod -R o+rX {S1_DIR / 'workflow'} {S1_SANDBOX_SITE}")


def _remove_recorded_sandbox() -> None:
    """Remove the container this run created, by ID (end of run, error, or SIGTERM from a cost watchdog)."""
    cid = _SANDBOX.get("container_id")
    if cid:
        import subprocess
        subprocess.run(["docker", "rm", "-f", cid], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[s1] removed sandbox container {cid[:12]}", flush=True)
        _SANDBOX["container_id"] = None


def _fresh_sandbox(timeout_s: float = 120.0) -> float:
    """Remove the sandbox container and re-create it from S1's own compose file.

    The coding agent answers every question in a fresh container. S1's released deployment runs ONE
    long-lived sandbox for all sessions, so files, installed packages and kernels would carry from
    question to question; that is a deployment choice, not the method, so each question gets a
    fresh container. A restart would keep the container's writable layer -- hence rm + up. The two
    directories the released code and the benchmark instruction need are re-created.
    Returns the seconds it took.
    """
    import subprocess
    import urllib.request

    t0 = time.time()
    # By the recorded ID once this run has created one; the first call clears a container left by earlier runs.
    subprocess.run(["docker", "rm", "-f", _SANDBOX["container_id"] or SANDBOX_CONTAINER], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _SANDBOX["container_id"] = None
    compose = ["docker", "compose", "-f", str(S1_DIR / "docker-compose.sandbox.yml")]
    proxy = os.environ.get("SANDBOX_PROXY_URL")
    state_dir = Path(_SANDBOX["state_dir"]) if _SANDBOX["state_dir"] else None
    if proxy:
        # S1's tools run inside this container, which otherwise reaches the internet directly and
        # never appears in the run's egress log. Point the container at the run's egress proxy
        # (the metering wrapper exports SANDBOX_PROXY_URL when PROXY_SANDBOX_BIND is set). PROXY_SERVER is the
        # sandbox's own browser proxy setting from S1's compose file; NO_PROXY keeps the sandbox's
        # internal API (localhost:8080, used by sandbox_tools.bash_exec) and the meter off the proxy.
        # The override is written beside the run's records and kept as an artifact.
        if state_dir is None:
            raise RuntimeError("_SANDBOX['state_dir'] is unset: main() sets it to --output-dir")
        override = state_dir / "_sandbox_override.yml"
        override.write_text(_sandbox_override(proxy), encoding="utf-8")
        compose += ["-f", str(override)]
    up = subprocess.run(compose + ["up", "-d"], cwd=str(S1_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if up.returncode != 0:
        raise RuntimeError(f"docker compose up failed ({up.returncode}): {up.stderr.decode('utf-8', 'replace')[-800:]}")
    cid = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", SANDBOX_CONTAINER], capture_output=True, text=True,
                         check=True).stdout.strip()
    _SANDBOX["container_id"] = cid
    if state_dir is not None:
        (state_dir / "_sandbox_container.id").write_text(cid + "\n", encoding="utf-8")
    base = os.environ.get("SANDBOX_URL", "http://localhost:9001").rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # local; never via the egress proxy
    while True:
        try:
            with opener.open(f"{base}/v1/sandbox", timeout=3) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"fresh sandbox not ready after {timeout_s}s")
        time.sleep(1)
    subprocess.run(["docker", "exec", "-u", "root", cid, "sh", "-c",
                    "mkdir -p /home/work /workspace && chown gem:gem /home/work /workspace"], check=True)
    if proxy and _SANDBOX["tools"] and not _SANDBOX["preflight_done"]:
        # Once per run: the kernel's interpreter, as the kernel's user, imports the tool registry. Constructs
        # clients only; sends no request.
        pf = subprocess.run(
            ["docker", "exec", "-u", "gem", "-w", "/home/gem", cid, "/usr/bin/python3.10", "-c",
             "import sys, time; t = time.time(); import workflow.tools.tools_config as c; from workflow.tools import tools; "
             "print('s1-tools-ok', sys.version.split()[0], len(tools), round(time.time() - t, 1), "
             "(c.DEEPSEEK_CHAT.reasoning or {}).get('effort'))"],
            capture_output=True, text=True, timeout=600)
        if pf.returncode != 0 or "s1-tools-ok" not in pf.stdout:
            raise RuntimeError("S1's tool layer does not import in the sandbox: " + (pf.stderr or pf.stdout)[-1500:])
        print(f"[s1] sandbox tool preflight: {pf.stdout.strip()}", flush=True)
        _SANDBOX["preflight_done"] = True
    return round(time.time() - t0, 1)

def _clear_answer_file(client, answer_file: str) -> None:
    client.shell.exec_command(command=f"rm -f {shlex.quote(answer_file)}")


def _collect_answer_file(client, answer_file: str, record: dict) -> None:
    exists = client.shell.exec_command(command=f"test -f {shlex.quote(answer_file)} && echo yes || echo no")
    if (exists.data.output or "").strip() != "yes":
        record["answer_json"] = None
        record["answer_json_status"] = "absent"
        return
    try:
        text = client.file.read_file(file=answer_file).data.content
    except Exception as exc:  # recorded, never dropped
        record["answer_json"] = None
        record["answer_json_status"] = f"unreadable: {type(exc).__name__}: {exc}"[:300]
        return
    record["answer_json_raw"] = str(text)[:20000]
    try:
        obj = json.loads(text)
    except Exception as exc:
        record["answer_json"] = None
        record["answer_json_status"] = f"invalid JSON: {exc}"[:300]
        return
    record["answer_json"] = obj
    record["answer_json_status"] = "ok" if isinstance(obj, dict) else "not a JSON object"


async def main() -> int:
    ap = argparse.ArgumentParser(description="S1-NexusAgent batch runner")
    ap.add_argument("--questions", required=True, type=Path, help="JSONL with id/question/gold")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None, help="comma-separated ids to include")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=1800.0, help="per question, seconds")
    ap.add_argument("--resume", action="store_true", help="skip ids that already have a record")
    ap.add_argument("--allow-unproxied-sandbox", action="store_true",
                    help="rebuild the sandbox even without SANDBOX_PROXY_URL (its tools then reach the internet "
                         "unlogged); default: refuse")
    ap.add_argument("--no-fresh-sandbox", dest="fresh_sandbox", action="store_false",
                    help="do NOT re-create the sandbox container before each question (default: fresh per question)")
    ap.add_argument("--external-sandbox", action="store_true",
                    help="the sandbox was created, jailed and will be removed by the caller (run.sh): "
                         "this process makes no docker call, SANDBOX_URL must name the sandbox, and the tool layer is "
                         "taken as mounted by the caller")
    ap.add_argument("--no-sandbox-tools", dest="sandbox_tools", action="store_false",
                    help="do NOT mount S1's workflow/ package and its dependency layer into the sandbox (every "
                         "`from workflow.tools...` in executed code then fails); default: mount")
    ap.add_argument("--answer-file", default=ANSWER_FILE_DEFAULT,
                    help="sandbox path cleared before and collected after each question -- the file the "
                         "benchmark's instruction asks for and the coding agent is graded from; '' disables")
    args = ap.parse_args()
    if args.external_sandbox:
        args.fresh_sandbox = False
        if not os.environ.get("SANDBOX_URL"):
            print("--external-sandbox needs SANDBOX_URL (the jail's sandbox, http://127.0.0.1:8080 inside it)", file=sys.stderr)
            return 2

    samples = load_samples(args.questions)
    if args.ids:
        keep = {s.strip() for s in args.ids.split(",") if s.strip()}
        samples = [s for s in samples if str(s["id"]) in keep]
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        print("no samples selected", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        done = {p.stem for p in args.output_dir.glob("*.json") if p.stem != "_summary"}
        before = len(samples)
        samples = [s for s in samples if str(s["id"]) not in done]
        print(f"[resume] {before - len(samples)} already recorded, {len(samples)} to run")

    # Python puts the SCRIPT's directory on sys.path, not the working directory, and this script
    # lives in the recipe folder while `workflow` lives in the agent's checkout. Running from
    # the checkout is not enough on its own.
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    from workflow.graph import get_enhanced_science_graph

    # Stateless per question: no checkpointer. Sharing one across questions would let a thread's
    # state leak into the next, and each question is an independent trial.
    graph = await get_enhanced_science_graph(checkpointer=None)
    print(f"[s1] graph built; {len(samples)} questions, concurrency={args.concurrency}")

    # S1_TRACE_SANDBOX=<jsonl>: instrumentation only. Every script CodeAct's sandbox node
    # sends is logged with what the Jupyter kernel returned and whether --answer-file exists straight
    # after it. The node looks the tool up as a module global at call time, so the wrapper is installed by
    # replacing that global; the model, prompts and routing are untouched.
    trace_path = os.environ.get("S1_TRACE_SANDBOX")
    if trace_path:
        import workflow.codeact_remote as _cr
        from langchain_core.tools import StructuredTool as _ST
        from agent_sandbox import Sandbox as _SB
        _orig_tool = _cr.sandbox_code_executor_tool
        _probe = _SB(base_url=os.environ.get("SANDBOX_URL", "http://localhost:9001"))

        from langchain_core.runnables import RunnableConfig as _RC

        async def _traced(code: str, config: _RC) -> Any:
            t0 = time.time()
            err = None
            try:
                out = await _orig_tool.ainvoke({"code": code}, config=config)
            except Exception as exc:
                out, err = None, f"{type(exc).__name__}: {exc}"
            exists = None
            if args.answer_file:
                try:
                    r = _probe.shell.exec_command(command=f"test -f {shlex.quote(args.answer_file)} && echo yes || echo no")
                    exists = (r.data.output or "").strip()
                except Exception as exc:
                    exists = f"check failed: {type(exc).__name__}"
            with open(trace_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_s": round(time.time() - t0, 2),
                    "session_id": ((config or {}).get("configurable") or {}).get("session_id"),
                    "code": code[:20000], "outputs": repr(out)[:20000], "error": err,
                    "answer_file_exists_after": exists,
                }, ensure_ascii=False) + "\n")
            if err:
                raise RuntimeError(err)
            return out

        # This file uses `from __future__ import annotations`, so `config: _RC` above is the STRING "_RC",
        # naming a local LangChain cannot resolve: it then does not inject the run config and every call
        # raises "missing 1 required positional argument: 'config'" before the body runs. Real objects fix it.
        _traced.__annotations__ = {"code": str, "config": _RC, "return": Any}
        _cr.sandbox_code_executor_tool = _ST.from_function(
            coroutine=_traced, name=_orig_tool.name, description=_orig_tool.description,
            args_schema=_orig_tool.args_schema)
        print(f"[s1] sandbox trace -> {trace_path}")

    if args.fresh_sandbox and args.concurrency != 1:
        print("the fresh sandbox per question needs --concurrency 1 (one shared container)", file=sys.stderr)
        return 2
    if args.fresh_sandbox and not os.environ.get("SANDBOX_PROXY_URL") and not args.allow_unproxied_sandbox:
        print("SANDBOX_PROXY_URL is not set: the sandbox's tools would reach the internet outside the egress log. "
              "Launch through the metering wrapper with PROXY_SANDBOX_BIND and PROXY_SANDBOX_CIDR set, "
              "or pass --allow-unproxied-sandbox.", file=sys.stderr)
        return 2
    _SANDBOX["state_dir"] = args.output_dir
    _SANDBOX["tools"] = bool((args.fresh_sandbox or args.external_sandbox) and args.sandbox_tools)
    if _SANDBOX["tools"] and not args.external_sandbox:
        if not (os.environ.get("SANDBOX_PROXY_URL") and os.environ.get("SANDBOX_METER_URL")):
            print("S1's sandbox tool layer needs SANDBOX_PROXY_URL and SANDBOX_METER_URL: the tools build LLM "
                  "clients inside the container, and those calls must reach the usage meter. Launch through the metering "
                  "wrapper with PROXY_SANDBOX_BIND/PROXY_SANDBOX_CIDR (meter listening on the bridge), or pass --no-sandbox-tools.",
                  file=sys.stderr)
            return 2
        _check_sandbox_site()
    if args.fresh_sandbox:
        print(f"[s1] fresh sandbox before every question ({SANDBOX_CONTAINER}, re-created from docker-compose.sandbox.yml)"
              f"; S1 tool layer {'mounted' if _SANDBOX['tools'] else 'NOT mounted'}")
        _fresh_sandbox()
    answer_client = None
    if args.answer_file:
        if args.concurrency != 1:
            print("--answer-file needs --concurrency 1: the sandbox is shared, so the file could belong to "
                  "another question (pass --answer-file '' to run concurrently without it)", file=sys.stderr)
            return 2
        answer_client = _answer_file_client(args.answer_file)
        print(f"[s1] answer file {args.answer_file}: cleared before and collected after each question")

    sem = asyncio.Semaphore(args.concurrency)
    written = 0

    async def _one(sample: dict) -> dict:
        nonlocal written
        async with sem:
            window0 = time.time()
            fresh_s = await asyncio.to_thread(_fresh_sandbox) if args.fresh_sandbox else None
            if answer_client is not None:
                _clear_answer_file(answer_client, args.answer_file)
            rec = await run_one(graph, sample, args.timeout)
            rec["fresh_sandbox_s"] = fresh_s
            rec["sandbox_mode"] = ("external_jail" if args.external_sandbox
                                   else "fresh_per_question" if args.fresh_sandbox else "shared")
            if args.external_sandbox:
                rec["jail_sandbox_id"] = os.environ.get("S1_JAIL_SANDBOX_ID", "")[:12] or None
                rec["jail_sidecar_id"] = os.environ.get("S1_JAIL_SIDECAR_ID", "")[:12] or None
            rec["sandbox_proxy"] = (os.environ.get("SANDBOX_PROXY_URL")
                                    if (args.fresh_sandbox or args.external_sandbox) else None)
            rec["sandbox_meter"] = os.environ.get("SANDBOX_METER_URL") if _SANDBOX["tools"] else None
            rec["sandbox_tools"] = _SANDBOX["tools"]
            rec["sandbox_container_id"] = (_SANDBOX["container_id"] or "")[:12] or None
            rec["reasoning_effort_env"] = os.environ.get("S1_REASONING_EFFORT", "<unset: medium>")
            if answer_client is not None:
                try:
                    _collect_answer_file(answer_client, args.answer_file, rec)
                except Exception as exc:  # recorded, never dropped
                    rec["answer_json"] = None
                    rec["answer_json_status"] = f"collection failed: {type(exc).__name__}: {exc}"[:300]
            # Epoch seconds around this question (fresh sandbox to answer collection): lets a check attribute
            # usage.jsonl calls -- host and in-sandbox -- to the question that made them.
            rec["window_ts"] = [round(window0, 3), round(time.time(), 3)]
        (args.output_dir / f"{sample['id']}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        written += 1
        flag = "" if rec["status"] == "ok" else f"  <{rec['status']}>"
        miss = f"  missing={rec['nodes_missing']}" if rec["nodes_missing"] else ""
        if "answer_json_status" in rec:
            miss += f"  answer.json={rec['answer_json_status']}"
        print(f"[{written}/{len(samples)}] {sample['id']}  {rec['elapsed_s']}s{flag}{miss}", flush=True)
        return rec

    records = await asyncio.gather(*(_one(s) for s in samples))

    # The assertion this runner exists to make.
    assert len(records) == len(samples), f"wrote {len(records)} records for {len(samples)} samples"

    by_status: dict[str, int] = {}
    for r in records:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    total_usage: dict[str, dict] = {}
    for r in records:
        for model, u in (r.get("usage") or {}).items():
            acc = total_usage.setdefault(model, {})
            for k, v in u.items():
                if isinstance(v, (int, float)):
                    acc[k] = acc.get(k, 0) + v
    incomplete = [r["id"] for r in records if r["nodes_missing"]]

    summary = {
        "n_samples": len(samples),
        "n_records": len(records),
        "by_status": by_status,
        "usage_total": total_usage,
        "median_elapsed_s": sorted(r["elapsed_s"] for r in records)[len(records) // 2],
        "ids_missing_scaffold_nodes": incomplete,
        "answer_file": {"path": args.answer_file or None,
                        "by_status": {k: sum(1 for r in records if r.get("answer_json_status") == k)
                                      for k in sorted({str(r.get("answer_json_status")) for r in records if "answer_json_status" in r})}},
    }
    (args.output_dir / "_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if incomplete:
        print(f"\nWARNING: {len(incomplete)} run(s) never reached every scaffold node. "
              f"A number from those is not a number from S1-NexusAgent.", file=sys.stderr)
    return 0 if by_status.get("ok") == len(samples) else 1


def _on_sigterm(signum, frame):  # a cost watchdog's TERM still reaches the finally below
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        raise SystemExit(asyncio.run(main()))
    finally:
        _remove_recorded_sandbox()
