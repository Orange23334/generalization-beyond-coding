#!/usr/bin/env python3
"""Prove, without a model call, that MoCA's client pins reasoning_effort.

The test of patches/0002-reasoning-effort-medium.patch. run.sh runs it on the host before the run
and INSIDE the container as a pre-flight, before mocafin.evaluate makes its first billable call, so
a client that is not patched, or a container that mounted an unpatched copy, costs nothing.

Method: build the real AzureChatClient on the vllm backend, replace the bound
`client.chat.completions.create` with a recorder that raises, and call the real `_request`. Nothing
is sent anywhere; the OpenAI constructor opens no connection. What is asserted is the kwargs the
client WOULD have put on the wire.

Usage:  python effort_guard.py <clone_root>
"""
from __future__ import annotations

import os
import sys


# Any model name will do: no request is ever made.
MODEL = os.environ.get("BACKBONE_MODEL", "gpt-5.6-sol")


class _Captured(Exception):
    pass


def _capture(client):
    seen = {}

    def create(**kwargs):
        seen.clear()
        seen.update(kwargs)
        raise _Captured
    client.client.chat.completions.create = create
    return seen


def main() -> int:
    clone = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
    sys.path.insert(0, clone)
    # Any base_url will do: no request is ever made.
    os.environ.setdefault("VLLM_BASE_URL", "http://127.0.0.1:1/v1")
    os.environ.setdefault("VLLM_API_KEY", "EMPTY")
    from mocafin.llm_client import AzureChatClient  # noqa: E402

    where = sys.modules["mocafin.llm_client"].__file__
    msgs = [{"role": "user", "content": "x"}]
    failures = []

    def check(label, env, expect_effort, expect_temp_absent=True, backend="vllm"):
        prev = os.environ.get("MOCAFIN_REASONING_EFFORT")
        if env is None:
            os.environ.pop("MOCAFIN_REASONING_EFFORT", None)
        else:
            os.environ["MOCAFIN_REASONING_EFFORT"] = env
        try:
            if backend == "vllm":
                c = AzureChatClient(deployment_name=MODEL, backend="vllm")
            else:
                c = AzureChatClient(deployment_name="gpt-4o", api_key="dummy",
                                    endpoint="https://example.invalid", backend="azure")
            seen = _capture(c)
            try:
                c.chat_text(msgs, max_tokens=16)
            except _Captured:
                pass
            got = seen.get("reasoning_effort", "<ABSENT>")
            if got != expect_effort:
                failures.append(f"{label}: reasoning_effort={got!r}, expected {expect_effort!r}")
            if expect_temp_absent and "temperature" in seen:
                failures.append(f"{label}: temperature={seen['temperature']!r} was sent (0001 broken)")
            print(f"  {label:<46} reasoning_effort={got!r} temperature="
                  f"{seen.get('temperature', '<ABSENT>')!r}")
        finally:
            os.environ.pop("MOCAFIN_REASONING_EFFORT", None)
            if prev is not None:
                os.environ["MOCAFIN_REASONING_EFFORT"] = prev

    print(f"[effort_guard] client under test: {where}")
    # The rule of the comparison: unset OR empty both mean medium, and it is ALWAYS sent.
    check("unset                    -> medium", None, "medium")
    check("empty string             -> medium", "", "medium")
    check("whitespace only          -> medium", "   ", "medium")
    check("explicit medium          -> medium", "medium", "medium")
    # Genuinely env-driven, not a hardcoded literal: a deliberate change still travels.
    check("explicit high            -> high", "high", "high")
    # Scoping, stated so it cannot be mistaken for an omission bug: the azure branch targets gpt-4o.
    check("azure backend            -> absent", None, "<ABSENT>", backend="azure")

    # chat_json takes the same path; assert it rather than assume it.
    c = AzureChatClient(deployment_name=MODEL, backend="vllm")
    seen = _capture(c)
    try:
        c.chat_json(msgs, max_tokens=16)
    except _Captured:
        pass
    except Exception as exc:                      # chat_json may wrap; the capture still happened
        if not seen:
            failures.append(f"chat_json: no request was built ({exc!r})")
    if seen.get("reasoning_effort") != "medium":
        failures.append(f"chat_json: reasoning_effort={seen.get('reasoning_effort', '<ABSENT>')!r}")
    print(f"  {'chat_json path           -> medium':<46} "
          f"reasoning_effort={seen.get('reasoning_effort', '<ABSENT>')!r}")

    if failures:
        print("[effort_guard] FAILED:")
        for f in failures:
            print("   -", f)
        return 1
    print("[effort_guard] OK: reasoning_effort is pinned and always sent on the vllm path")
    return 0


if __name__ == "__main__":
    sys.exit(main())
