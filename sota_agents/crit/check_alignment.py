"""Check that row i of the staged questions.csv is instance i of the benchmark, for all 90 rows.

    <clone python> - <benchmarks/mortarbench> <questions.csv> <comma-separated row indexes> < check_alignment.py

`--row_indexes` is an index into eval.py's own dataframe. If the staged rows were in any order but
the released one, every id would silently select a different instance and the output would look
normal. The benchmark's dataset adapter verifies the two released files against their git blob
hashes, so this check also proves the corpus is unmodified. It never reads the network.
"""
import csv, sys, os
spec, qcsv, ids_csv = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, spec)
import urllib.request
urllib.request.urlopen = lambda *a, **k: (_ for _ in ()).throw(
    RuntimeError("the alignment check must read the staged cache, never the network"))
import dataset_adapter as da

rows = list(csv.DictReader(open(qcsv, newline="", encoding="utf-8")))
if len(rows) != da.N_INSTANCES:
    sys.exit("  ALIGNMENT: %s has %d rows; the released set is %d" % (qcsv, len(rows), da.N_INSTANCES))
qid_col = next((c for c in ("question_id", "id", "uid") if c in (rows[0] or {})), None)
if qid_col is None:
    sys.exit("  ALIGNMENT: %s carries no question_id column (has %s)" % (qcsv, sorted(rows[0])))
bad = [(i, rows[i][qid_col], da.load_instance(i)["uid"])
       for i in range(da.N_INSTANCES) if str(rows[i][qid_col]).strip() != da.load_instance(i)["uid"]]
if bad:
    sys.exit("  ALIGNMENT: %d row(s) differ from released order, first 3: %r\n"
             "  --row_indexes would select different instances than the benchmark means." % (len(bad), bad[:3]))

ids = [int(x) for x in ids_csv.split(",") if x.strip()]
arms = sorted({da.load_instance(i)["instance_result"]["answer_type"] for i in ids})
print("  [check] %d rows aligned with released order; %d ids requested, answer types %s"
      % (len(rows), len(ids), arms))
