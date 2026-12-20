#!/usr/bin/env python3
"""Read one Claude Code trial: final message, tool calls, web calls, usage per model, API errors.

Every reader of Claude Code trials (final message, web audit, cost, the rule for lost trials, the
checks of check_trials.py) goes through this one module, so a format detail is decided once.
Python 3.8+, standard library only.

WHAT A HARBOR claude-code TRIAL HOLDS (checked on Claude Code 2.1.319 against a scripted stand-in for
the Messages API, tools/mock_anthropic.py):

  agent/claude-code.txt   stream-json, one event per line: `system/init` (model, tools, version,
                          mcp_servers, memory_paths), `assistant` / `user` messages, `system/api_retry`
                          on every retried API call (error_status 429/529/5xx), and a final `result`
                          (subtype, is_error, result = the final text, usage, modelUsage per model with
                          5-minute / 1-hour cache-write split and costUSD, safety_stops,
                          api_error_status, terminal_reason).
  agent/sessions/projects/<cwd-slug>/<session>.jsonl
                          the main transcript: the prompt as the first user message, assistant events
                          (one per content block, sharing message.id; usage repeated, last value
                          wins), user events with tool_result blocks (+ toolUseResult), attachments
                          (environment, model identity, deferred tool list, system prompt snapshot).
  agent/sessions/projects/<cwd-slug>/<session>/subagents/[<subdir>/]agent-*.jsonl
                          one transcript per subagent (Task/Agent tool; Workflow agents may sit in a
                          subdirectory); older versions inline them in the main file with
                          isSidechain = true. All are read.

    python -m compare.coding_agents.claude_code.trace <trial_dir>          # summary as JSON
"""
import glob
import json
import os
import re
import sys

# An MCP search tool named `serper` can stand in for WebSearch where the backend has no server-side search
# (`run_stages.py --mcp-config`); Claude Code names an MCP tool mcp__<server>__<tool>.
SERPER_SEARCH_TOOL = "mcp__serper__web_search"
WEB_TOOLS = ("WebSearch", "WebFetch", SERPER_SEARCH_TOOL)
SEARCH_TOOLS = ("WebSearch", SERPER_SEARCH_TOOL)
_API_ERR_RX = re.compile(
    r"API Error|overloaded|rate.?limit|too many requests|\b(429|500|502|503|504|529)\b|"
    r"Internal server error|Connection error|Request timed out|ECONNRESET|ETIMEDOUT|socket hang up|"
    r"fetch failed|stream closed|Connection closed mid-response|Response stalled", re.I)
_REFUSAL_RX = re.compile(r"violate our Usage Policy|unable to respond to this request|"
                         r"model_refusal|safety measures that flagged", re.I)
_MEMORY_RX = re.compile(r"Contents of [^\n]*(CLAUDE(\.local)?\.md|AGENTS\.md|MEMORY\.md)", re.I)


def _read_jsonl(path):
    """(events, raw_non_json_lines). A missing file reads as empty."""
    ev, raw = [], []
    if not path or not os.path.exists(path):
        return ev, raw
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                o = json.loads(s)
            except ValueError:
                raw.append(s)
                continue
            if isinstance(o, dict):
                ev.append(o)
            else:
                raw.append(s)
    return ev, raw


def _blocks(message):
    c = (message or {}).get("content")
    if isinstance(c, list):
        return [b for b in c if isinstance(b, dict)]
    if isinstance(c, str):
        return [{"type": "text", "text": c}]
    return []


def result_text(content):
    """The text of a tool_result's content (a string, or a list of text/image blocks)."""
    if isinstance(content, str):
        return content
    out = []
    for b in content or []:
        if isinstance(b, dict):
            if b.get("type") == "text":
                out.append(b.get("text") or "")
            elif b.get("type") == "image":
                out.append("[image]")
        elif isinstance(b, str):
            out.append(b)
    return "\n".join(out)


class ToolCall(dict):
    """name, id, input, result (text), is_error (None = no result recorded), raw_result
    (toolUseResult), side (True for a subagent's call), file (the transcript it was read from),
    model, ts. A dict, so it serialises as is."""

    @property
    def completed(self):
        return self.get("is_error") is False


class ClaudeTrial(object):
    def __init__(self, trial_dir):
        self.dir = os.path.abspath(trial_dir)
        self.agent_dir = os.path.join(self.dir, "agent")
        self.stream_path = os.path.join(self.agent_dir, "claude-code.txt")
        self.stream_events, self.stream_raw = _read_jsonl(self.stream_path)
        proj = os.path.join(self.agent_dir, "sessions", "projects")
        self.main_files = sorted(f for f in glob.glob(os.path.join(proj, "*", "*.jsonl")))
        # Recursive: 2.1.319 writes <session>/subagents/<subdir>/agent-<id>.jsonl when a transcript
        # subdirectory is registered (Workflow agents), else <session>/subagents/agent-<id>.jsonl.
        self.subagent_files = sorted(glob.glob(os.path.join(proj, "*", "*", "subagents", "**", "*.jsonl"),
                                               recursive=True))
        self.events = []          # transcript events, each tagged with _file and _side
        seen = set()
        for f in self.main_files + self.subagent_files:
            side_file = f in self.subagent_files
            evs, _ = _read_jsonl(f)
            for e in evs:
                u = e.get("uuid")
                if isinstance(u, str) and u:
                    if u in seen:
                        continue
                    seen.add(u)
                e["_file"] = os.path.relpath(f, self.agent_dir)
                e["_side"] = bool(side_file or e.get("isSidechain"))
                self.events.append(e)
        self._calls = None

    # -- the stream ------------------------------------------------------------------------------
    @property
    def init_event(self):
        for e in self.stream_events:
            if e.get("type") == "system" and e.get("subtype") == "init":
                return e
        return None

    @property
    def result_event(self):
        r = None
        for e in self.stream_events:
            if e.get("type") == "result":
                r = e
        return r

    @property
    def retry_events(self):
        return [e for e in self.stream_events
                if e.get("type") == "system" and "retry" in str(e.get("subtype") or "")]

    # -- messages ----------------------------------------------------------------------------------
    def _assistant_events(self, side=None):
        """Assistant events from the transcripts, else from the stream (no transcript written)."""
        src = [e for e in self.events if e.get("type") == "assistant"]
        if not src:
            src = [dict(e, _side=bool(e.get("parent_tool_use_id"))) for e in self.stream_events
                   if e.get("type") == "assistant"]
        if side is not None:
            src = [e for e in src if bool(e.get("_side")) == side]
        return src

    def assistant_texts(self, include_side=True):
        out = []
        for e in self._assistant_events(None if include_side else False):
            for b in _blocks(e.get("message")):
                if b.get("type") == "text" and (b.get("text") or "").strip():
                    out.append({"text": b["text"], "side": bool(e.get("_side")),
                                "model": (e.get("message") or {}).get("model"),
                                "msg_id": (e.get("message") or {}).get("id")})
        return out

    def thinking_texts(self):
        out = []
        for e in self._assistant_events():
            for b in _blocks(e.get("message")):
                if b.get("type") == "thinking" and (b.get("thinking") or "").strip():
                    out.append(b["thinking"])
        return out

    @property
    def last_assistant_text(self):
        """Last non-empty text block of the MAIN chain (not a subagent's)."""
        t = self.assistant_texts(include_side=False)
        return t[-1]["text"] if t else None

    @property
    def final_message(self):
        """The 'final message' of the answer-file-else-final-message rule.

        The `result` text of the last stream-json result event (Claude Code's final answer text)
        when the run did not end in an error and the text is non-empty; else the last text block
        of the main transcript. `final_message_source` says which.
        """
        return self._final()[0]

    @property
    def final_message_source(self):
        return self._final()[1]

    def _final(self):
        r = self.result_event
        if r and not r.get("is_error") and isinstance(r.get("result"), str) and r["result"].strip():
            return r["result"], "result"
        t = self.last_assistant_text
        if t:
            return t, "transcript"
        return None, None

    @property
    def first_user_text(self):
        """The prompt as Claude Code recorded it (first non-meta user message of the main chain)."""
        for e in self.events:
            if e.get("type") != "user" or e.get("_side") or e.get("isMeta"):
                continue
            c = (e.get("message") or {}).get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list) and not any(isinstance(b, dict) and b.get("type") == "tool_result"
                                               for b in c):
                return "".join(b.get("text") or "" for b in c
                               if isinstance(b, dict) and b.get("type") == "text")
        return None

    # -- tools -------------------------------------------------------------------------------------
    @property
    def tool_calls(self):
        if self._calls is not None:
            return self._calls
        calls, by_id = [], {}
        src = self.events if any(e.get("type") == "assistant" for e in self.events) else [
            dict(e, _side=bool(e.get("parent_tool_use_id"))) for e in self.stream_events]
        for e in src:
            t = e.get("type")
            if t == "assistant":
                m = e.get("message") or {}
                for b in _blocks(m):
                    if b.get("type") == "tool_use" and b.get("id") not in by_id:
                        tc = ToolCall(name=b.get("name"), id=b.get("id"),
                                      input=b.get("input") if isinstance(b.get("input"), dict) else {},
                                      result=None, is_error=None, raw_result=None,
                                      side=bool(e.get("_side")), file=e.get("_file"),
                                      model=m.get("model"), ts=e.get("timestamp"))
                        by_id[b.get("id")] = tc
                        calls.append(tc)
            elif t == "user":
                for b in _blocks(e.get("message")):
                    if b.get("type") != "tool_result":
                        continue
                    tc = by_id.get(b.get("tool_use_id"))
                    if tc is None:
                        continue
                    tc["result"] = result_text(b.get("content"))
                    tc["is_error"] = bool(b.get("is_error"))
                    raw = e.get("toolUseResult", e.get("tool_use_result"))
                    if raw is not None:
                        tc["raw_result"] = raw
        self._calls = calls
        return calls

    @property
    def web_calls(self):
        return [c for c in self.tool_calls if c.get("name") in WEB_TOOLS]

    @property
    def web_searches_completed(self):
        return sum(1 for c in self.tool_calls if c.get("name") in SEARCH_TOOLS and c.completed)

    @property
    def bash_commands(self):
        return [c["input"].get("command") or "" for c in self.tool_calls if c.get("name") == "Bash"]

    # -- usage and models --------------------------------------------------------------------------
    def calls_by_message(self):
        """{message id: (model, usage, side)} over every transcript, last usage per id."""
        out = {}
        for e in self._assistant_events():
            m = e.get("message") or {}
            mid, u = m.get("id"), m.get("usage")
            if mid and isinstance(u, dict):
                out[mid] = (m.get("model"), u, bool(e.get("_side")))
        return out

    @property
    def model_usage(self):
        r = self.result_event or {}
        mu = r.get("modelUsage")
        return mu if isinstance(mu, dict) else {}

    @property
    def models_seen(self):
        ms = {(e.get("message") or {}).get("model") for e in self._assistant_events()}
        ms |= set(self.model_usage)
        return sorted(m for m in ms if m and m != "<synthetic>")

    @property
    def main_models(self):
        return sorted({(e.get("message") or {}).get("model") for e in self._assistant_events(False)}
                      - {None, "<synthetic>"})

    @property
    def efforts(self):
        """Effort values the transcript records per assistant event (Claude Code writes `effort`)."""
        return sorted({str(e.get("effort")) for e in self.events
                       if e.get("type") == "assistant" and e.get("effort") is not None})

    # -- outcome signals -----------------------------------------------------------------------------
    @property
    def n_model_replies(self):
        return len(self.calls_by_message())

    @property
    def stop_reasons(self):
        return [((e.get("message") or {}).get("stop_reason")) for e in self._assistant_events(False)]

    @property
    def refused(self):
        r = self.result_event or {}
        if (r.get("safety_stops") or 0) > 0 or r.get("stop_reason") == "refusal":
            return True
        if any(s == "refusal" for s in self.stop_reasons):
            return True
        txt = (r.get("result") or "") if r.get("is_error") else ""
        return bool(_REFUSAL_RX.search(txt))

    @property
    def refusal_fallbacks(self):
        """Claude Code's switch to another model after a refusal: system messages of subtype
        `model_refusal_fallback` (2.1.319) in the stream or the transcripts. The comparison turns the switch off
        (adapter.py, 'refusal'); a trial that has one is not a record of the comparison (infra.py)."""
        out, seen = [], set()
        for e in self.stream_events + self.events:
            if e.get("type") == "system" and e.get("subtype") == "model_refusal_fallback":
                k = e.get("uuid") or id(e)
                if k not in seen:
                    seen.add(k)
                    out.append(e)
        return out

    @property
    def api_errors(self):
        """Every sign of an API-side failure: retry events, API-error messages, an errored result."""
        out = []
        for e in self.retry_events:
            out.append("api_retry status=%s error=%s attempt=%s" % (
                e.get("error_status"), e.get("error"), e.get("attempt")))
        for e in self.events + self.stream_events:
            if e.get("isApiErrorMessage"):
                out.append(result_text((e.get("message") or {}).get("content"))[:300])
        r = self.result_event or {}
        if r.get("is_error"):
            out.append("result is_error subtype=%s status=%s: %s" % (
                r.get("subtype"), r.get("api_error_status"), str(r.get("result") or "")[:300]))
        for line in self.stream_raw:
            if _API_ERR_RX.search(line):
                out.append(line[:300])
        return out

    @property
    def memory_loaded(self):
        """True if any memory/instruction file (CLAUDE.md, AGENTS.md, MEMORY.md) was injected.

        Claude Code injects such a file as 'Contents of <path> ...' into the context, or as a
        memory attachment. The system prompt's own mention of CLAUDE.md (auto-memory instructions)
        is not a load and is not matched.
        """
        for e in self.events:
            a = e.get("attachment") if e.get("type") == "attachment" else None
            if isinstance(a, dict):
                at = str(a.get("type") or "")
                if at in ("nested_memory", "relevant_memories", "memory", "claude_md", "claudeMd"):
                    if a.get("memories") or a.get("content") or a.get("path"):
                        return True
                if at == "prompt_snapshot":
                    if any(_MEMORY_RX.search(x) for x in a.get("systemPrompt") or [] if isinstance(x, str)):
                        return True
            if e.get("type") == "user" and not e.get("_side"):
                c = (e.get("message") or {}).get("content")
                txt = c if isinstance(c, str) else result_text(c)
                if _MEMORY_RX.search(txt or ""):
                    return True
        return False

    def summary(self):
        r = self.result_event or {}
        init = self.init_event or {}
        wc = self.web_calls
        return {
            "trial": self.dir,
            "stream_events": len(self.stream_events), "main_files": len(self.main_files),
            "subagent_files": len(self.subagent_files),
            "version": init.get("claude_code_version"), "init_model": init.get("model"),
            "init_tools": init.get("tools"), "mcp_servers": init.get("mcp_servers"),
            "permission_mode": init.get("permissionMode"),
            "result_subtype": r.get("subtype"), "is_error": r.get("is_error"),
            "terminal_reason": r.get("terminal_reason"), "api_error_status": r.get("api_error_status"),
            "num_turns": r.get("num_turns"), "duration_ms": r.get("duration_ms"),
            "total_cost_usd_client": r.get("total_cost_usd"),
            "final_message": self.final_message, "final_message_source": self.final_message_source,
            "n_model_replies": self.n_model_replies, "models_seen": self.models_seen,
            "main_models": self.main_models, "efforts": self.efforts,
            "n_tool_calls": len(self.tool_calls),
            "tools_used": sorted({c.get("name") for c in self.tool_calls if c.get("name")}),
            "web_calls": [{"name": c["name"], "input": c["input"], "is_error": c["is_error"],
                           "side": c["side"]} for c in wc],
            "web_searches_completed": self.web_searches_completed,
            "refused": self.refused, "safety_stops": r.get("safety_stops"),
            "refusal_fallbacks": len(self.refusal_fallbacks),
            "api_errors": self.api_errors[:20], "memory_loaded": self.memory_loaded,
        }


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    print(json.dumps(ClaudeTrial(argv[1]).summary(), indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
