# Patches against the Harbor task runner

The comparison system runs every coding-agent trial through [Harbor](https://github.com/harbor-framework/harbor)
(Apache-2.0). Harbor is a separate project and is not copied into this repository. The two changes
the comparison needs live here as patch files against one fixed commit, so that a run can be reproduced
from this repository and a public Harbor checkout.

| | |
|---|---|
| Project | Harbor, https://github.com/harbor-framework/harbor |
| License | Apache-2.0 (the patch files are derived from Harbor's source and are distributed under the same license) |
| Base commit | `66af0501016cb69dd1bb186010d7b02632c7f63b` (Harbor 0.20.0) |
| Files | `0001-codex-stdin-prompt.patch`, `0002-claude-code-prompt-via-file.patch`, `0002-claude-code-prompt-via-file.wheel.patch`, `verify_stdin_patch.py`, `verify_claude_prompt_patch.py` |

Each patch file starts with a short note (project, base commit, license, the file it modifies)
followed by an unchanged `git diff`.

## What each patch changes, and why

### 0001: Codex prompts over the argv limit

Modifies `src/harbor/agents/installed/codex.py` (74 lines added, 3 removed).

Harbor starts Codex as `codex exec ... -- <prompt>`, with the instruction as one argv entry. Linux
caps one argv entry at `MAX_ARG_STRLEN` = 131072 bytes. Above that, `execve` fails before Codex
starts, the trial has no trajectory, and the failure reads as the model's rather than the
harness's. Long-document benchmarks reach this limit: on ELAIPBench the longest of the 403
instructions is 157 KB and 4 are over the cap.

With the patch, an instruction whose quoted length exceeds 125 KB is uploaded to the container
and read by `codex exec -- -` from standard input:

    { exec 3< /tmp/codex_prompt.txt; rm -f /tmp/codex_prompt.txt; cat <&3 3<&-; } | codex exec ... -- -

- **Below the threshold nothing changes.** The command is byte-identical to the unpatched one, so
  a result measured without the patch is comparable with one measured with it.
  `verify_stdin_patch.py` checks this.
- **The uploaded file is unlinked before Codex starts.** The file is opened, removed, and copied
  into a pipe by a subshell that exits when it is done, so no process holds a descriptor on the
  deleted file while the agent runs. Without the `rm`, the agent can find the prompt file on disk
  and work from it, which turns an in-prompt task into a staged-file task.
- **The threshold is measured after `shlex.quote`.** Quoting rewrites every apostrophe as five
  bytes, so 120 KB of apostrophe-dense prose can reach the kernel as more than 200 KB. A threshold
  on the raw length would let exactly that text through to the failure.

### 0002: Claude Code prompts as an uploaded, unlinked file on standard input

Modifies `src/harbor/agents/installed/claude_code.py`; adds one unit-test file and adjusts four
existing unit tests so that they ignore the additional upload. It touches no file that 0001
touches and applies with or without it.

Harbor's `claude-code` agent carries the whole instruction in one environment variable of the
exec call. The same 131072-byte limit applies to an environment string, so a longer prompt fails
with `Argument list too long` before Claude Code starts. In the paper's Claude Code configuration
this affects every OOLONG prompt (579 to 951 KB) and four ELAIPBench prompts.

With the patch the instruction is uploaded to `/tmp/claude_prompt.txt` (owned by the agent user,
mode 600) and the run command becomes

    { exec 3< /tmp/claude_prompt.txt; rm -f /tmp/claude_prompt.txt; cat <&3 3<&-; } | claude --verbose --output-format=stream-json <flags> --print 2>&1 | tee /logs/agent/claude-code.txt

`cat` starts only after `rm` has returned, so the file no longer exists when Claude Code reads its
first byte. Unlike 0001 there is no threshold: every Claude Code prompt travels this way, so all
trials of that configuration receive their prompt through one transport. Everything after the
pipe is unchanged.

`0002-claude-code-prompt-via-file.wheel.patch` is the same change to `claude_code.py` without the
test files, for a Harbor that was installed as a package.

## Applying

**A git checkout of Harbor** (recommended; this is the base the patches were written against):

    git clone https://github.com/harbor-framework/harbor && cd harbor
    git checkout 66af0501016cb69dd1bb186010d7b02632c7f63b
    git apply --check /path/to/compare/third_party/harbor/0001-codex-stdin-prompt.patch
    git apply         /path/to/compare/third_party/harbor/0001-codex-stdin-prompt.patch
    git apply --check /path/to/compare/third_party/harbor/0002-claude-code-prompt-via-file.patch
    git apply         /path/to/compare/third_party/harbor/0002-claude-code-prompt-via-file.patch
    git commit -am "Prompt transport patches 0001 and 0002"

`git apply --check` refuses a base that does not match and changes nothing, which is the wanted
behaviour: a patch forced onto a different Harbor is a run of unknown provenance. Committing the
result matters because Harbor writes `harbor.git_commit_hash` into every job's `lock.json`; after
the commit that hash identifies the patched code. Install the checkout (`uv sync` or
`pip install -e .`, Python 3.12 or newer) and point the `HARBOR` variable at its `harbor`
executable.

**An installed package** (`pip install harbor`, `uv tool install harbor`): there is no repository,
and the installed tree has no `src/` prefix. From the `site-packages` directory that holds
`harbor/`, strip two path components:

    patch -p2 -i /path/to/0001-codex-stdin-prompt.patch                    # or: git apply -p2 ...
    patch -p2 -i /path/to/0002-claude-code-prompt-via-file.wheel.patch

Afterwards `grep -c /tmp/codex_prompt.txt harbor/agents/installed/codex.py` prints 2 and
`grep -c /tmp/claude_prompt.txt harbor/agents/installed/claude_code.py` prints 1.

## Checking the patches

Both checks are free: no Docker, no network, no model call. Run them with the Python that runs
Harbor (3.12 or newer).

    python verify_stdin_patch.py --harbor /path/to/harbor --base 66af050
    python verify_claude_prompt_patch.py --harbor /path/to/harbor --base 66af050
    python verify_claude_prompt_patch.py --instruction /path/to/a/long/instruction.md

- `verify_stdin_patch.py` extracts the Codex command expression from the base revision and from
  the patched file, evaluates both under the same bindings (plain text, apostrophes, newlines,
  80 KB, with and without resume), and requires the argv-path commands to be identical.
- `verify_claude_prompt_patch.py` drives the patched `ClaudeCode.run()` against local `bash` with
  a stub `claude` and requires, for prompts up to 951 KB (shell metacharacters, unicode, CRLF,
  leading dashes, one byte over the cap): standard input equals the instruction byte for byte;
  the file is gone before the first byte is read and the process holds no descriptor on it; no
  argv or environment string carries the prompt or reaches the cap; the output still reaches
  `claude-code.txt`. With `--base` it also requires the `claude` invocation after the pipe to be
  byte-identical to the base revision's.

## Harbor versions

The patches are written against Harbor 0.20.0 at the base commit above. Patch 0001 and the
`.wheel.patch` form of 0002 also apply to the 0.21.0 package.
