# Per query, BEFORE the paid step: what step 0 selected from the offline slice must be exactly the
# query the benchmark says that id is. Appends one receipt line per query.
#
#     selcheck.py <work dir>/selected_queries.jsonl <id> <inputs/expected_selection.json> <receipts out .jsonl>
import json, sys
selected, q, expected_path, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
rows = [json.loads(l) for l in open(selected, encoding="utf-8") if l.strip()]
assert len(rows) == 1, f"step 0 selected {len(rows)} rows for --start {q} --limit 1"
r = rows[0]
assert int(r["selected_query_index"]) == q, f"step 0 selected query {r['selected_query_index']}, not {q}"
exp = json.load(open(expected_path, encoding="utf-8"))[str(q)]
got = {"id": r.get("id"), "context_window_id": str(r.get("context_window_id")),
       "context_len": r.get("context_len"), "task_group": r.get("task_group"),
       "answer_type": r.get("answer_type"), "dataset": r.get("dataset")}
assert got == exp, f"query {q}: step 0 selected {got}, the benchmark expects {exp}"
rec = dict(got, query=q, run_query_index=r.get("run_query_index"),
           source_split_index_written_by_step0=r.get("source_split_index"))
with open(out_path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec, sort_keys=True) + "\n")
print(f"[selection] query {q} -> id {got['id']}, context window {got['context_window_id']}, "
      f"context_len {got['context_len']} (matches the benchmark instance)")
