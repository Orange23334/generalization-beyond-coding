#!/usr/bin/env python3
"""Check patch 0002 (Claude Code prompt via an uploaded, unlinked file) on the Harbor you run.

Free: no Docker, no network, no model. It drives the PATCHED `ClaudeCode.run()` itself against a
stand-in environment that runs each command with local bash (paths under a temporary root), with a
stub `claude` first on PATH that records what it receives. It then requires, for every prompt:

  1. the bytes on claude's stdin equal the instruction exactly (sizes up to 951 KB, the largest
     OOLONG prompt, plus shell metacharacters, unicode, CRLF, leading dashes);
  2. the uploaded prompt file is gone when claude reads its first byte, and none of claude's own
     descriptors points at it (the /proc part is Linux-only);
  3. no argv or environment string of the exec carries the instruction or exceeds 131072 bytes
     (Linux's MAX_ARG_STRLEN, the limit that made long prompts fail before the patch);
  4. Claude Code's output still reaches /logs/agent/claude-code.txt through tee.

Run it with the Python that runs Harbor (Harbor needs Python >= 3.12):

    <harbor python> verify_claude_prompt_patch.py                     # the harbor it imports
    <harbor python> verify_claude_prompt_patch.py --harbor /path/to/harbor-checkout --base 66af050
    <harbor python> verify_claude_prompt_patch.py --instruction tasks/oolong/oolong-00011/instruction.md

With a git checkout and --base, it also requires that the claude invocation after the pipe (flags,
--print, tee) is byte-identical to the base revision's, i.e. the patch changed only how the prompt
gets into the pipe. Exit 0 means every check passed.
"""
import argparse
import asyncio
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

REL = "src/harbor/agents/installed/claude_code.py"
REMOTE_PROMPT = "/tmp/claude_prompt.txt"
ARG_MAX_STRLEN = 131072

STUB = r'''#!/usr/bin/env python3
import json, os, sys
P = {prompt!r}
rec = {{"argv": sys.argv[1:], "file_at_start": os.path.exists(P)}}
first = sys.stdin.buffer.read(1)
rec["file_at_first_byte"] = os.path.exists(P)
data = first + sys.stdin.buffer.read()
fds = []
if os.path.isdir("/proc/self/fd"):
    for fd in os.listdir("/proc/self/fd"):
        try:
            fds.append(os.readlink("/proc/self/fd/" + fd))
        except OSError:
            pass
rec["fds"] = fds
rec["proc"] = os.path.isdir("/proc/self/fd")
with open({stdin_out!r}, "wb") as f:
    f.write(data)
with open({rec_out!r}, "w") as f:
    json.dump(rec, f)
print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "result": "stub-ok"}}))
'''


class LocalEnv:
    """The three things ClaudeCode.run() uses from an environment, done with local bash.

    Absolute container paths the agent writes to (/logs/..., the prompt path) are mapped under a
    temporary root, in commands, env values and upload targets alike.
    """

    def __init__(self, root, default_user=None):
        self.root = Path(root)
        self.default_user = default_user
        self.calls = []

    def _map(self, s):
        return (s.replace(REMOTE_PROMPT, f"{self.root}{REMOTE_PROMPT}")
                 .replace("/logs/", f"{self.root}/logs/"))

    async def upload_file(self, source_path, target_path):
        dst = Path(self._map(str(target_path)))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, dst)
        self.calls.append(("upload", str(target_path), None, None))

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None, **_):
        self.calls.append(("exec", command, dict(env or {}), user))
        if str(user) == "root":
            # Ownership is a container concern (the stand-in has no agent user); drop the chown
            # and keep the rest, e.g. the chmod.
            command = re.sub(r"\bchown \S+ \S+ &&\s*", "", command)
            command = re.sub(r"\bchown \S+ \S+\s*$", "true", command)
        run_env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(self.root / "home"),
                   "LANG": "C.UTF-8"}
        run_env.update({k: self._map(str(v)) for k, v in (env or {}).items()})
        p = subprocess.run(["bash", "-c", self._map(command)], env=run_env, cwd=cwd or self.root,
                           capture_output=True, timeout=timeout_sec or 120)
        return types.SimpleNamespace(return_code=p.returncode,
                                     stdout=p.stdout.decode("utf-8", "replace"),
                                     stderr=p.stderr.decode("utf-8", "replace"))


def load_claude_code(harbor_src=None):
    if harbor_src:
        sys.path.insert(0, str(harbor_src))
    from harbor.agents.installed import claude_code
    return claude_code


def cases(extra_files):
    out = [
        ("plain", "Solve the task and write /workspace/answer.json."),
        ("shell-metachars", "it's \"quoted\" $HOME $(id) `id` \\ ; | & > < * ? ! # % ^ ~ ' end\n"),
        ("unicode", "\u4e2d\u6587\u8868\u683c — café ✓   tabs\tand\vvt\n"),
        ("crlf-and-blank-lines", "line one\r\nline two\r\n\r\n\n\nlast"),
        ("leading-dashes", "--help -p --model x\nnot flags"),
        ("no-trailing-newline", "ends here"),
        ("just-over-cap", "a" * (ARG_MAX_STRLEN + 1)),
        ("elaipbench-size-157KB", ("Paper text with 'quotes' and $vars.\n" * 4400)[:157_000]),
        ("oolong-size-951KB", ("Date: 2023-01-01 || User: 42 || Instance: x\n" * 22200)[:951_000]),
    ]
    for f in extra_files:
        out.append((f"file:{f}", Path(f).read_text()))   # as Harbor reads instruction.md
    return out


async def one_case(cc, label, instruction, default_user):
    with tempfile.TemporaryDirectory(prefix="verify0002_") as td:
        root = Path(td)
        (root / "home/.local/bin").mkdir(parents=True)
        (root / "tmp").mkdir()
        stdin_out, rec_out = root / "stdin.bin", root / "stub.json"
        stub = root / "home/.local/bin/claude"
        stub.write_text(STUB.format(prompt=f"{root}{REMOTE_PROMPT}", stdin_out=str(stdin_out),
                                    rec_out=str(rec_out)))
        stub.chmod(0o755)
        env = LocalEnv(root, default_user=default_user)
        agent = cc.ClaudeCode(logs_dir=root / "hostlogs", model_name="anthropic/claude-opus-5-5",
                              reasoning_effort="medium", disallowed_tools="WebSearch,WebFetch")
        (root / "hostlogs").mkdir()
        await agent.run(instruction, env, types.SimpleNamespace())

        problems = []
        want = instruction.encode("utf-8")
        got = stdin_out.read_bytes() if stdin_out.exists() else None
        if got != want:
            problems.append(f"stdin differs: got {None if got is None else len(got)} bytes, "
                            f"want {len(want)}")
        rec = json.loads(rec_out.read_text()) if rec_out.exists() else {}
        if rec.get("file_at_first_byte", True):
            problems.append("the prompt file still existed when claude read its first byte")
        if any("claude_prompt" in t for t in rec.get("fds", [])):
            problems.append(f"claude holds a descriptor on the prompt file: {rec['fds']}")
        if Path(f"{root}{REMOTE_PROMPT}").exists():
            problems.append("the prompt file survived the run")
        for kind, cmd, e, _user in env.calls:
            if kind != "exec":
                continue
            strings = [cmd] + [f"{k}={v}" for k, v in e.items()]
            if any(len(s.encode()) >= ARG_MAX_STRLEN for s in strings):
                problems.append("an exec argv/env string reaches MAX_ARG_STRLEN")
            if len(instruction) >= 40 and any(instruction[:40] in s for s in strings):
                problems.append("an exec argv/env string carries the instruction")
        log = root / "logs/agent/claude-code.txt"
        if not log.exists() or "stub-ok" not in log.read_text():
            problems.append("claude-code.txt did not receive claude's output")
        run_cmd = [c for c in env.calls if c[0] == "exec" and "claude --verbose" in c[1]]
        return problems, rec, (run_cmd[-1][1] if run_cmd else "")


def tail_after_pipe(command):
    return command.split("| claude ", 1)[1] if "| claude " in command else None


def base_tail(harbor, base, cc_new):
    """The claude invocation of the base revision, rendered with the same agent settings."""
    src = subprocess.check_output(["git", "-C", str(harbor), "show", f"{base}:{REL}"], text=True)
    spec = importlib.util.spec_from_loader("harbor.agents.installed._claude_code_base", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__["__file__"] = f"<{base}:{REL}>"
    exec(compile(src, mod.__dict__["__file__"], "exec"), mod.__dict__)
    from unittest.mock import AsyncMock

    async def render(module):
        agent = module.ClaudeCode(logs_dir=Path(tempfile.mkdtemp(prefix="verify0002_base_")),
                                  model_name="anthropic/claude-opus-5-5",
                                  reasoning_effort="medium", disallowed_tools="WebSearch,WebFetch")
        envm = AsyncMock()
        envm.default_user = "agent"
        envm.exec.return_value = types.SimpleNamespace(return_code=0, stdout="", stderr="")
        await agent.run("hello", envm, AsyncMock())
        return envm.exec.call_args_list[-1].kwargs["command"]

    old = asyncio.run(render(mod))
    new = asyncio.run(render(cc_new))
    return old, new


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--harbor", help="a Harbor git checkout to test (default: the importable harbor)")
    ap.add_argument("--base", help="with --harbor: the revision before 0002, e.g. 66af050")
    ap.add_argument("--instruction", action="append", default=[],
                    help="also test this instruction.md (repeatable), e.g. the largest OOLONG prompt")
    a = ap.parse_args()

    cc = load_claude_code(Path(a.harbor) / "src" if a.harbor else None)
    src_text = Path(cc.__file__).read_text()
    print(f"  harbor claude_code.py: {cc.__file__}")
    if REMOTE_PROMPT not in src_text:
        print("  patch 0002 is NOT applied (no /tmp/claude_prompt.txt in claude_code.py)")
        return 1

    bad = 0
    for default_user in ("agent", None):
        for label, text in cases(a.instruction):
            problems, rec, _ = asyncio.run(one_case(cc, label, text, default_user))
            tag = f"user={default_user or 'root'} {label}"
            if problems:
                bad += 1
                print(f"  FAIL {tag}: " + "; ".join(problems))
            else:
                print(f"  ok   {tag} ({len(text.encode('utf-8')):,} bytes; file gone before first "
                      f"byte; fd check {'done' if rec.get('proc') else 'skipped (no /proc)'})")

    if a.harbor and a.base:
        old, new = base_tail(Path(a.harbor), a.base, cc)
        to, tn = tail_after_pipe(old), tail_after_pipe(new)
        if to is None or to != tn:
            bad += 1
            print(f"\n  FAIL the claude invocation after the pipe differs from {a.base}:\n"
                  f"    before: {old}\n    after:  {new}")
        else:
            print(f"\n  claude invocation after the pipe is byte-identical to {a.base}:\n"
                  f"    | claude {tn}")

    if bad:
        print(f"\n  {bad} check(s) failed.")
        return 1
    print("\n  patch 0002 delivers every prompt byte for byte, and the file is gone before claude reads it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
