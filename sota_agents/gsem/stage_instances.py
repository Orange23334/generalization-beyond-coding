"""Write the gold-free view of the requested MedAgentsBench instances for the sandboxed agent.

    stage_instances.py <benchmarks/medagentsbench/dataset_adapter.py> <ids, comma-separated> <out json> <id file name>

The view holds exactly what the benchmark's zero-shot prompt gives a model (question and options)
plus dataset and realidx for the record. The answer key is not written, and that is asserted.
"""
import importlib.util, json, sys
from pathlib import Path
adapter_path, ids_csv, out, sample = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
spec = importlib.util.spec_from_file_location("real_medagentsbench_adapter", adapter_path)
Ad = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = Ad          # dataclasses resolves cls.__module__ through sys.modules (py3.12+)
spec.loader.exec_module(Ad)
ids = [int(x) for x in ids_csv.split(",")]
rows = {}
for i in ids:
    inst = Ad.load_instance(i)
    ir = inst["instance_result"]
    # question and options VERBATIM -- GSEM's retrieval query and its prompt are built from these two
    # and nothing else (gsem_run.py, main), so the run is bit-identical to the unsandboxed one.
    rows[str(i)] = {"question": inst["question"], "options": dict(inst["options"]),
                    "dataset": ir["dataset"], "realidx": ir.get("realidx")}
    # the gold is dropped here, on the host, and never crosses the mount
    assert "answer" not in rows[str(i)] and "answer_idx" not in rows[str(i)]
payload = {"n_instances": Ad.n_instances(), "ids": ids, "sample": sample,
           "note": "question + options + dataset + realidx only; answer_idx deliberately absent"}
payload["instances"] = rows
blob = json.dumps(payload, ensure_ascii=False, indent=1)
# structural gold check: no instance may carry any key but these four
for k, v in rows.items():
    assert set(v) == {"question", "options", "dataset", "realidx"}, (k, sorted(v))
out.write_text(blob, encoding="utf-8")
print(f"[stage] {len(rows)} gold-free instances -> {out} ({', '.join(sorted({v['dataset'] for v in rows.values()}))})")
