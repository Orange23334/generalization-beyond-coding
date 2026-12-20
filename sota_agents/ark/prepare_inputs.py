"""The ids of a run and the question file ARK is given: every `answer_ids` emptied.

    prepare_inputs.py <ids.json> <STaRK PRIME qa dir> <run dir>

<ids.json> is a JSON list of instance ids, or an object with the key "ids" (or "instances") and
optionally "query_ids". The id space is the benchmark's instance index: instance i is the i-th line
of PRIME's split/test.index, and query_id = test.index[i]. Patch 0003 makes ARK_INSTANCE_INDICES
select exactly those positions, in the given order, so a record joins the coding agent's trial by id.

Writes <run dir>/inputs/qa_prime/{stark_qa/stark_qa.csv, split/test.index} and
<run dir>/inputs/ids.json, and prints the ids as a comma-separated list.
"""
import csv, json, pathlib, sys
ids_file, qa, run = sys.argv[1], sys.argv[2], sys.argv[3]
sample = json.load(open(ids_file))
draw = [int(i) for i in (sample.get("ids") or sample.get("instances") if isinstance(sample, dict) else sample)]
k = len(draw)
assert k > 0, "no ids"
want_q = sample.get("query_ids") if isinstance(sample, dict) else None

test_index = [int(l.strip()) for l in open(f"{qa}/split/test.index") if l.strip()]
assert len(test_index) == 2801, f"test.index has {len(test_index)} lines, expected 2801"
got_q = [test_index[i] for i in draw]
assert want_q is None or got_q == want_q, f"instance->query_id mapping drifted: {got_q[:5]} vs {want_q[:5]}"

# The question file without answers. Every row keeps its id and its query and loses its answer_ids,
# so iterate_qas returns the same questions in the same iloc order and the answer key never enters
# the sandbox. All 11,204 rows are rewritten, not just the sampled ones: iterate_qas indexes by POSITION.
src = pathlib.Path(qa) / "stark_qa" / "stark_qa.csv"
dstdir = pathlib.Path(run) / "inputs" / "qa_prime"
(dstdir / "stark_qa").mkdir(parents=True, exist_ok=True)
(dstdir / "split").mkdir(parents=True, exist_ok=True)
n = 0
with src.open(newline="", encoding="utf-8") as fi, \
     (dstdir / "stark_qa" / "stark_qa.csv").open("w", newline="", encoding="utf-8") as fo:
    r = csv.DictReader(fi)
    assert r.fieldnames == ["id", "query", "answer_ids"], r.fieldnames
    w = csv.DictWriter(fo, fieldnames=r.fieldnames); w.writeheader()
    for row in r:
        row["answer_ids"] = "[]"; w.writerow(row); n += 1
assert n == 11204, f"stark_qa.csv has {n} rows, expected 11204"
(dstdir / "split" / "test.index").write_text("\n".join(str(i) for i in test_index) + "\n", encoding="utf-8")
# Prove the sanitiser, do not assume it.
with (dstdir / "stark_qa" / "stark_qa.csv").open(newline="", encoding="utf-8") as fh:
    leaked = [row["id"] for row in csv.DictReader(fh) if row["answer_ids"].strip() != "[]"]
assert not leaked, f"the sanitiser let gold through on {len(leaked)} rows"

(pathlib.Path(run) / "inputs" / "ids.json").write_text(json.dumps(
    {"k": k, "instances": draw, "query_ids": got_q},
    indent=2), encoding="utf-8")
print(",".join(str(i) for i in draw))
