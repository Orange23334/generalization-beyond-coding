"""Check that the document reaches the model: run eval.py's own loader on the ids of this run.

    (cd <clone> && <clone python> - <benchmarks/mortarbench> <dataset> <question_col> <ids> < check_document.py)

A staged tree can be perfectly aligned and still hand the agent a 48-byte statement, because the
deletion happens inside `load_dataset` (`strip_tags`, eval.py:423-425) and not on disk. So this does
not read the files: it calls `load_dataset` with the arguments the run passes, takes the same
`--row_indexes` slice, and asserts on what comes out:

  (a) the statement string `build_prompt` receives still contains every `plaid-` id of that row's
      gold, and the statement on disk is the statement `load_dataset` returns;
  (b) `flatten_plaid_transactions` over that row is non-empty: it is the reference table the
      extraction stage is handed (eval.py:639-645), without which no `plaid-` id can be produced;
  (c) for the account rows, `extract_plaid_accounts` is non-empty and every gold last-4 appears in
      the account last-4 values (eval.py:646-650).

It imports `eval`, so it runs in the clone with the clone's interpreter, exactly as the run does.
"""
import json, sys
spec, dataset, qcol, ids_csv = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, spec)
import urllib.request
urllib.request.urlopen = lambda *a, **k: (_ for _ in ()).throw(
    RuntimeError("the document check must read the staged cache, never the network"))
import dataset_adapter as da
import eval as E
import prompts

ids = [int(x) for x in ids_csv.split(",") if x.strip()]
# The same three arguments eval.py:1349-1353 builds from --dataset_path / --question_col, and
# include_tags=False because that is what the run uses.
ds = E.load_dataset(test_cases_dir="generated_data/%s/test_cases" % dataset,
                    question_col=qcol, include_tags=False)
if len(ds) != da.N_INSTANCES:
    sys.exit("  DOCUMENT: load_dataset returned %d rows, the released set is %d" % (len(ds), da.N_INSTANCES))
sel = ds.iloc[ids].reset_index(drop=True)          # eval.py:1390, verbatim

bad = []
for pos, i in enumerate(ids):
    row = sel.iloc[pos]
    inst = da.load_instance(i)
    ir = inst["instance_result"]
    obj = row.get("bank_statement")

    # (b) the extraction stage's table
    flat = E.flatten_plaid_transactions(obj)
    accts = E.extract_plaid_accounts(obj)
    last4 = [a.get("account_number_last4") for a in accts if a.get("account_number_last4")]
    if not flat:
        bad.append("idx %d (uid %s): flatten_plaid_transactions returned [] -- the extraction stage "
                   "is blind and cannot produce a plaid- id" % (i, inst["uid"]))

    # (a) the string build_prompt receives -- built exactly as eval.py:655-657 does
    statement = json.dumps(json.loads(json.dumps(obj)), indent=2)
    on_disk = json.load(open("generated_data/%s/test_cases/test_case_%04d/bank_statement.json"
                             % (dataset, i + 1), encoding="utf-8"))
    if on_disk != obj:
        bad.append("idx %d (uid %s): load_dataset changed the staged statement (%d chars on disk -> "
                   "%d in the frame); strip_tags removed it" % (i, inst["uid"],
                   len(json.dumps(on_disk)), len(json.dumps(obj))))
    gold = str(ir["answer"]).strip()
    gold_ids = [t.strip() for t in gold.split(",") if t.strip().startswith("plaid-")]
    missing = [g for g in gold_ids if g not in statement]
    if missing:
        bad.append("idx %d (uid %s): %d of %d gold plaid ids are NOT in the statement the model "
                   "sees: %r" % (i, inst["uid"], len(missing), len(gold_ids), missing[:4]))

    # (c) the account branch
    if ir["answer_type"] == "account_id_list":
        gold_l4 = [t.strip() for t in gold.split(",") if t.strip() and t.strip().lower() != "none"]
        miss4 = [g for g in gold_l4 if g not in last4]
        if not accts:
            bad.append("idx %d (uid %s): extract_plaid_accounts returned []" % (i, inst["uid"]))
        if miss4:
            bad.append("idx %d (uid %s): gold last-4 %r not in account_last4_values %r"
                       % (i, inst["uid"], miss4, last4))

    # The prompt is built, not just the statement, so a change in prompts.build_prompt that drops
    # the document (or appends TAG_TRUST_NOTE) fails here rather than in the run.
    prompt = prompts.build_prompt(row["question"], statement, row["ulad_du"], False,
                                  prompts.model_answer_instruction[row["answer_type"]],
                                  bank_statement_b=None)
    if "TAG_TRUST" in prompt or "perfectly complete and accurate" in prompt:
        bad.append("idx %d: TAG_TRUST_NOTE is in the prompt -- include_tags leaked in; the coding "
                   "agent does not get that instruction" % i)
    if statement not in prompt:
        bad.append("idx %d: the statement is not in the prompt build_prompt returned" % i)
    print("  [document] idx %-3d uid %-5s %-16s statement %6d chars  txns %3d  accounts %d  prompt %6d "
          "chars  gold plaid ids in statement %d/%d"
          % (i, inst["uid"], ir["answer_type"], len(statement), len(flat), len(accts), len(prompt),
             len(gold_ids) - len(missing), len(gold_ids)))

if bad:
    print("  DOCUMENT CHECK FAILED -- the agent would answer from the question and the ULAD alone,")
    print("  and it would still return a number: rows whose gold is `none` or `yes` survive, which")
    print("  is enough to score above the benchmark's constant-answer floor.")
    for b in bad:
        print("   *", b)
    sys.exit(1)
print("  [document] %d/%d instances carry an intact statement and a non-empty extraction table" % (len(ids), len(ids)))
