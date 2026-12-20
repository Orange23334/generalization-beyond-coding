"""Coding-agent adapters: one small module per coding agent, all with the same members.

`compare/harness/run_stages.py`, the lost-trial library and the audits call a coding agent only through
its adapter. `README.md` in this folder documents the members and how to add an agent.
"""
import importlib

# Harbor agent name -> adapter module.
ADAPTERS = {
    "codex": "compare.coding_agents.codex.adapter",
    "claude-code": "compare.coding_agents.claude_code.adapter",
}


def names():
    return sorted(ADAPTERS)


def get(name):
    """The adapter module of a coding agent, or None when there is none for this Harbor agent name."""
    mod = ADAPTERS.get(name)
    return importlib.import_module(mod) if mod else None


def detect(trial_dir):
    """The adapter whose trace files a trial directory holds, or None."""
    for name in names():
        ad = get(name)
        if ad.wrote(trial_dir):
            return ad
    return None
