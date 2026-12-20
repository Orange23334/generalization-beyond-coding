"""Gold-free stand-in for the InsightBench dataset adapter, used by datastorm_run.py during a run.

The benchmark's own adapter (benchmarks/insightbench/dataset_adapter.py) sits beside its source
cache, which holds the benchmark's planted gold insights and gold summaries AND DataSTORM's
published per-instance scores. Mounting it would put both inside the sandbox. The goal is therefore
resolved on the host (instance_card.py) and only {instance, flag, goal} is written into
instance_card.json, which this module reads. It implements the two entry points datastorm_run.py
calls and nothing else.
"""
import json
import os
from pathlib import Path

_CARD = Path(os.environ["INSIGHTBENCH_INSTANCE_CARD"])
_D = json.loads(_CARD.read_text(encoding="utf-8"))


def n_instances(split: str = "test") -> int:
    # The full set is 100; this stub only carries the requested ids, so a caller that asks for the
    # whole set must be refused rather than silently given a short run.
    raise RuntimeError("stub adapter: this run is restricted to the requested ids; pass --only")


def load_instance(index: int, split: str = "test") -> dict:
    k = str(int(index))
    if k not in _D:
        raise KeyError(f"stub adapter: instance {index} is not in {_CARD} (requested ids: {sorted(_D)})")
    e = _D[k]
    return {"global_index": e["instance"], "split": split, "flag": e["flag"], "goal": e["goal"],
            "instance_result": {"flag": e["flag"], "instance_index": e["instance"]}}
