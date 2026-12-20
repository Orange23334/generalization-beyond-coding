# Asserts what upstream's OWN loader resolved, from `03_run_oolong_qa.py --dry-run`.
#
#     assert_resolved.py <dry-run output> <slice> <base url> <work dir> <first id> <backbone model> <small model>
#
# A grep proves the text of the config; this proves what ensi_oolong.config.load_config actually
# produced from it: the offline slice (not the dataset stream, which a closed container cannot
# reach), one query, and the whole operating point. No network, no API call.
import json, sys
dump, slice_path, base_url, work, first = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
backbone, small = sys.argv[6], sys.argv[7]
text = open(dump, encoding="utf-8").read()
start = text.find("\n{")
assert start != -1, f"--dry-run printed no JSON config:\n{text[-2000:]}"
cfg = json.loads(text[start + 1:])
ds = cfg["dataset"]
assert ds.get("local_jsonl") == slice_path, (
    f"resolved dataset.local_jsonl is {ds.get('local_jsonl')!r}, not the pinned slice {slice_path!r} "
    "-- step 0 would stream oolongbench/oolong-synth from huggingface.co, which this container cannot reach")
assert int(ds["start"]) == first and int(ds["limit"]) == 1, f"slice is start={ds['start']} limit={ds['limit']}, not {first}/1"
assert int(ds["context_len"]) == 262144, f"context_len {ds['context_len']} is not 262144"
assert ds["split"] == "test", f"split {ds['split']} is not test"
assert ds.get("dataset_filter") is None and ds.get("task_group") is None, "an extra filter would shift --start"
ex = cfg["execution"]
assert ex["query_order"] == "sequential", ex["query_order"]
assert ex["resume"] is True, "resume must stay on: it is what lets a later run on the same work dir skip answered queries"
assert cfg["embedding"]["enabled"] is False, "embedding must stay off (no model to download in a closed container)"
assert cfg["embedding"]["retrieval_strategy"] == "all_records", cfg["embedding"]["retrieval_strategy"]
m = cfg["models"]
assert m["answer"]["model"] == backbone, m["answer"]["model"]
assert m["record_extractor"]["model"] == small, m["record_extractor"]["model"]
assert m["answer"]["reasoning_effort"] == "medium" and m["record_extractor"]["reasoning_effort"] == "medium", \
    "both backbone roles must be at effort medium"
assert cfg["openai"]["base_url"] == base_url, (
    f"base_url {cfg['openai']['base_url']} is not this run's metered endpoint {base_url} -- "
    "an unmetered call would leave no token or cost record")
assert cfg["paths"]["work_dir"] == work, f"work_dir {cfg['paths']['work_dir']} is not {work}"
assert cfg["evaluation"]["require_complete_qa"] is True, "the scorer's completeness precondition must stay on"
print("[resolve] upstream's loader resolved: local_jsonl=<pinned slice>, start=%d limit=1, "
      "context_len=262144, strict sequential + resume, both backbone roles medium, base_url=<this run's meter>" % first)
