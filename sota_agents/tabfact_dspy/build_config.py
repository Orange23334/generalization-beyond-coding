#!/usr/bin/env python3
"""Write the config of the optimizer build. Run with the agent's interpreter (needs PyYAML).

    build_config.py <clone> <config out .yaml>

Two edits to upstream's config/config.yaml: keys come from the environment, and the hybrid dataset
paths are real instead of the repository's placeholders. Nothing else is touched, so the optimizer's
own defaults (miprov2, auto_mode medium, seed 0) hold.
"""
import sys, yaml, pathlib
clone, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
cfg = yaml.safe_load((clone / "config/config.yaml").read_text())
cfg.setdefault("api_keys", {})
for k in list(cfg.get("api_keys") or {}): cfg["api_keys"][k] = "unused"
# BOTH hybrid paths: optimise.py opens train_path AND dev_path, and the repository ships dev_path
# as the literal placeholder PATH_TO_HYBRID_DEV_JSON; filling only train_path ends in FileNotFoundError.
cfg["datasets"]["hybrid"]["train_path"] = str(clone / "data/hybrid/hybrid_train.json")
cfg["datasets"]["hybrid"]["dev_path"] = str(clone / "data/hybrid/hybrid_dev.json")
for _k in ("train_path", "dev_path"):
    _v = pathlib.Path(cfg["datasets"]["hybrid"][_k])
    assert _v.is_file(), f"hybrid {_k} missing: {_v}"
out.write_text(yaml.safe_dump(cfg, sort_keys=False))
print("[build] config written:", out)
