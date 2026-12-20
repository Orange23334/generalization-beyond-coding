#!/usr/bin/env python3
"""Write the EnSI-RAG configuration of one OOLONG run from upstream's own example configuration.

    make_config.py --upstream <clone>/ensi-rag-oolong-eval/configs/oolong_openai.yaml --out <config.yaml>
                   --base-url <endpoint> --work-dir <dir> --output-root <dir>
                   --backbone <model> --small <model> [--local-jsonl <slice>] [--start 0] [--limit 1]

The run uses upstream's configuration with the values below changed and nothing else. They are
applied to the file in the clone, so this folder ships no copy of it. Needs PyYAML (run it with the
agent's interpreter).

  openai.base_url            the endpoint of the comparison (the usage meter)
  openai.timeout_seconds     180 -> 600, openai.max_retries 5 -> 10 (long extraction calls)
  dataset.start / limit      one query per invocation: run.sh passes --start <i> --limit 1
  dataset.local_jsonl        the offline slice (upstream's own offline input branch)
  paths.output_root, paths.work_dir
  models.record_extractor    model = the small model of the comparison; temperature null;
                             reasoning_effort medium
  models.answer              model = the backbone; temperature null; reasoning_effort medium;
                             max_output_tokens 512 -> 8192 (room for the backbone's reasoning)
  models.judge, models.numeric_extractor   temperature null; not called by the run (score.py
                             grades with the benchmark's checker)

Unchanged, and essential: execution.record_batch_size 24, record_workers 4, evaluation_workers 4,
query_order sequential, resume true; embedding.enabled false, retrieval_strategy all_records.
"""
import argparse

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--upstream", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base-url", required=True)
ap.add_argument("--work-dir", required=True)
ap.add_argument("--output-root", required=True)
ap.add_argument("--backbone", required=True)
ap.add_argument("--small", required=True)
ap.add_argument("--local-jsonl", default=None)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--limit", type=int, default=1)
a = ap.parse_args()

cfg = yaml.safe_load(open(a.upstream, encoding="utf-8"))
cfg["openai"]["base_url"] = a.base_url
cfg["openai"]["timeout_seconds"] = 600
cfg["openai"]["max_retries"] = 10
cfg["dataset"]["start"] = a.start
cfg["dataset"]["limit"] = a.limit
cfg["dataset"]["local_jsonl"] = a.local_jsonl
cfg["paths"]["output_root"] = a.output_root
cfg["paths"]["work_dir"] = a.work_dir
cfg["models"]["record_extractor"].update(model=a.small, temperature=None, reasoning_effort="medium")
cfg["models"]["answer"].update(model=a.backbone, temperature=None, reasoning_effort="medium", max_output_tokens=8192)
cfg["models"]["judge"]["temperature"] = None
cfg["models"]["numeric_extractor"]["temperature"] = None
with open(a.out, "w", encoding="utf-8") as fh:
    yaml.safe_dump(cfg, fh, sort_keys=False)
print("[config]", a.out)
