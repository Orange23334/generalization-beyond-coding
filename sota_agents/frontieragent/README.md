# FrontierAgent

FrontierAgent is the released scaffold of Apodex 1.1, run in Agent Team mode: a coordinator delegates to sub-agents
that search the web, read pages and run code, and synthesizes their reports. In the paper it is the purpose-built
agent of the FrontierScience row (`frontierscience_research`).

Upstream: https://github.com/ApodexAI/FrontierAgent at commit `9e533db6f6c34d16037ee5ec964c479d0eb51cde`, Apache-2.0.

This folder holds `recipe.yaml`, `patches/` (eight patches against that commit; one adds a profile derived from
upstream's `benchmark.yaml`), `requirements.lock`, `prepare.sh` (host side, one sandbox per question), `run.sh`
(inside the sandbox), `tool_env_probe.py`, `score.py` (the benchmark's evaluator on the agent's answers), `NOTES.md`.

    python -m compare sota check frontieragent
    python -m compare sota setup frontieragent
    python -m compare sota run   frontieragent frontierscience_research [--ids <ids.json>] [--name <run name>] [--dry-run]
    FRONTIERSCIENCE_JUDGE_MODEL=gpt-5 FRONTIERSCIENCE_JUDGE_EFFORT=high \
    python -m compare sota score frontieragent frontierscience_research --run <run name> --metered

Without `--ids`, `run` takes the instances of the paper (`benchmarks/frontierscience_research/paper_sample.json`).
A run needs `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `SERPER_API_KEY`, `JINA_API_KEY`, `SIDECAR_IMAGE`
(`compare/metering/README.md`) and the image `python:3.12-slim`; it has open web access, as the coding
agent's tasks do. The runner starts one sandbox per question: each id gets its own run folder `<run name>.<id>`, and
`<run name>/` links to them and is the folder to score. Scoring calls the judge once per answer, so it runs
behind the usage meter (`--metered`) and needs the two judge variables with exactly these values.

Not included: the agent's dataset (upstream distributes it as a password-protected archive; see `NOTES.md`),
and Apodex 1.1's model weights (not released by its authors).
