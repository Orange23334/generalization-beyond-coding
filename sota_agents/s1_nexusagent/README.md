# S1-NexusAgent

S1-NexusAgent is a hierarchical Plan-and-CodeAct agent for scientific questions with a registry of 101 tools
and a code sandbox. In the paper it is the purpose-built agent of three rows: Biomni-Eval1 (`biomni_eval1`),
ChemBench (`chembench`) and MatSciBench (`matscibench`).

- Upstream: https://github.com/CASIA-LM/S1-NexusAgent at commit `be56be5e22b2ca1f4e28011bd81a8e55796b4b73`,
  Apache-2.0. The files in `patches/` are diffs against that commit and contain upstream context lines.
- This folder: `recipe.yaml` (what the system reads), `patches/` (ten patches, applied in the listed order),
  `requirements.lock` (Python 3.14), `run.sh` with its helpers (`build_questions.py`, `s1_jail_inputs.py`,
  `s1_jail_stamp.py`, `s1_nexusagent_run.py`, `s1_jail_verify*.py`), `score.py`, `sandbox_site/` (the tool
  layer of the agent's sandbox), and `NOTES.md` (each patch, the operating point, services, checks).

Commands (`<benchmark>` is `biomni_eval1`, `chembench` or `matscibench`):

    python -m compare sota check s1_nexusagent
    python -m compare sota setup s1_nexusagent
    python -m compare sota run   s1_nexusagent <benchmark> [--ids <ids.json>] [--name <run name>] [--dry-run]
    python -m compare sota score s1_nexusagent <benchmark> --run <run name or folder>

Without `--ids`, `run` takes the instances of the paper (`benchmarks/<benchmark>/paper_sample.json`).
On all three benchmarks the agent has open web access, as the coding agent's tasks do. On Biomni-Eval1 it
runs in the benchmark's official setting, like the coding agent: open web access and Biomni's E1 data lake,
mounted read-only in its sandbox; the questions are the prompts of the coding agent's task set of that
setting (`NOTES.md`, "Services and data to prepare").

Before the first run, pull the sandbox image and build the tool layer (`NOTES.md`). A run needs Docker, the
egress-control sidecar image (`SIDECAR_IMAGE`), `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `TAVILY_API_KEY` and, for
the Materials Project tools, `MP_API_KEY`; each question runs in its own network jail of three containers.
`NOTES.md` lists every setting `run.sh` reads.

Not included: benchmark questions and reference answers (the question file is built at run time from the
benchmark folder), the E1 data lake (downloaded with `benchmarks/biomni_eval1/tools/biomni_lake.py`), the sandbox
image and the built tool layer (large binaries; the build script and package lists are here), and the
configuration for a second backbone model.
