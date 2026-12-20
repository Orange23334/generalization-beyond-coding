#!/usr/bin/env python3
"""Write the instance card of a run: {instance, flag, goal} for each requested InsightBench id.

    instance_card.py <ids, comma-separated> <out: instance_card.json>

Runs on the host, before the agent starts. The goal is resolved by the benchmark's own adapter, so
the sandbox never sees the gold that lives beside it; only these three fields cross.
"""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compare.paths import benchmark_dir  # noqa: E402

spec = importlib.util.spec_from_file_location("ib_adapter", str(benchmark_dir("insightbench") / "dataset_adapter.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
out = {}
for s in sys.argv[1].split(","):
    i = int(s)
    inst = m.load_instance(i); ir = inst["instance_result"]
    goal = str(inst.get("goal") or "").strip()
    flag = int(ir["flag"])
    assert goal, f"instance {i}: empty goal"
    assert flag == i + 1, f"instance {i}: flag {flag} is not i+1"
    # ONLY these three fields. ir also holds insights / summary / comparator_published -- the gold --
    # and they are deliberately not copied.
    out[str(i)] = {"instance": i, "flag": flag, "goal": goal}
open(sys.argv[2], "w").write(json.dumps(out, ensure_ascii=False, indent=2))
print(f"  instance card: {len(out)} instance(s), goal lengths {[len(v['goal']) for v in out.values()]}")
