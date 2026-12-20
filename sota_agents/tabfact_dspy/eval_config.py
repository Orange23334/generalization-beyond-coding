#!/usr/bin/env python3
"""Write the evaluation config of one run. Run with the agent's interpreter (needs PyYAML).

    eval_config.py <clone> <run dir> <threads> <config out .yaml>

Upstream's config/config.yaml with the keys taken from the environment, the SciTab test path pointed
at THIS run's subset, and every path absolute and inside the run folder (the clone is mounted
read-only and upstream's relative ./artifacts/* would resolve against the working directory inside
the container).
"""
import sys, yaml, pathlib
clone, r, threads, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3]), pathlib.Path(sys.argv[4])
cfg = yaml.safe_load((clone / "config/config.yaml").read_text())
cfg.setdefault("api_keys", {})
for k in list(cfg.get("api_keys") or {}): cfg["api_keys"][k] = "unused"   # TABFACT_LM_API_KEY supplies the real one
cfg["datasets"]["scitab"]["test_path"] = str(r / "inputs/subset.json")
# train/dev must not resolve to anything real: this run evaluates, it does not optimise.
cfg["datasets"]["scitab"]["train_path"] = "UNUSED_BY_THIS_RUN"
cfg["datasets"]["scitab"]["dev_path"] = "UNUSED_BY_THIS_RUN"
cfg["paths"] = {"models_dir": str(r / "inputs/models"), "results_dir": str(r / "results"), "logs_dir": str(r / "logs")}
cfg["params"]["num_threads"] = threads
cfg["params"]["tracking"] = "none"
out.write_text(yaml.safe_dump(cfg, sort_keys=False))
print("[config]", out, "| test_path", cfg["datasets"]["scitab"]["test_path"], "| num_threads", threads)
