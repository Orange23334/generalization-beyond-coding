# AgentSPEX

AgentSPEX is a language for agent workflows (typed steps, branching, loops, explicit state) with a
harness that executes them. Its ELAIPBench workflow answers a question about an AI research paper in
five steps and uses no tools. In the paper it is the purpose-built agent of the row **ELAIPBench**.

- Upstream: https://github.com/ScaleML/AgentSPEX at commit `b36677cee53eb5f2557f13bdf25dfb906b862fd1`,
  Apache License 2.0.
- This folder: `recipe.yaml`; `elaipbench_agent_medium.template.yaml` (the workflow file of the run: a
  modified copy of upstream's ELAIPBench workflow, three settings changed); `patches/` (one patch, for the
  MCP tool server) and `Dockerfile.slim` (the image of that server); `prepare.sh` (fetches the dataset
  into a local cache before the run); `run.sh`; `score.py`;
  `requirements.lock`; `NOTES.md`.

```
python -m compare sota check agentspex                               # static check of the recipe
python -m compare sota setup agentspex                               # clone at the pinned commit, apply and verify the patches, print the environment commands
python -m compare sota run   agentspex elaipbench --name <run name> [--ids <ids.json>] [--dry-run]
python -m compare sota score agentspex elaipbench --run <run name>
```

`run` takes the instances of `benchmarks/<benchmark>/paper_sample.json` unless `--ids` names another
list, and writes the run folder `$COMPARE_WORK/runs/<benchmark>/<run name>/`; `score` writes
`scores.jsonl` and `scores.aggregate.json` into it. `--dry-run` prints every command and variable and
starts nothing.

`run` first calls `prepare.sh` on the host, which downloads the Hugging Face dataset
`KangKang625/ELAIPBench` into `$COMPARE_WORK/datasets/agentspex_hf` (once) and checks that it loads
offline; the agent then reads the questions from that cache, and the run's egress proxy admits only
the model endpoint.

Not included: the ELAIPBench data, which `prepare.sh` downloads from the Hugging Face Hub, and everything
AgentSPEX offers beyond this benchmark (its WritingBench workflow and the search service it needs are not
part of the paper).
