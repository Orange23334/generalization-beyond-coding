"""Write the copy of SSTQA-zh/test.jsonl that the agent is given: every `label` blanked.

    sanitise_dataset.py <source dir with test.jsonl> <destination SSTQA-zh dir> <proof.json>

ASTRA reads the label when it loads a row, only prints it and copies it into the record: the
functions that build prompts take the tree, the table and the question and nothing else, so blanking
the label changes no prompt. It is blanked because ASTRA executes model-written Python and a run
that does must not hold the answers. The real labels stay on the host and are read by the scorer.
"""
import json, os, sys
from pathlib import Path
src, dst, proof = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
dst.mkdir(parents=True, exist_ok=True)
(dst / "table").mkdir(exist_ok=True)          # the mount point for the workbooks, read-only
rows = [json.loads(l) for l in (src / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
assert len(rows) == 764, "the split has %d rows, expected 764" % len(rows)
golds = [str(r.get("label") or "") for r in rows]
out = []
for r in rows:
    q = dict(r)
    q["label"] = ""                            # the only change; ASTRA prints it and records it
    out.append(json.dumps(q, ensure_ascii=False))
(dst / "test.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")
# Prove the sanitiser rather than trusting it, twice: by field, and by substring per row over
# everything except the question. (Not over the whole file: a label is often a phrase the question
# itself names, and that is the benchmark's question, not a leak introduced here. What must not
# survive is the label reachable from its own row.)
back = [json.loads(l) for l in (dst / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
leaked = [r["id"] for r in back if str(r.get("label") or "").strip()]
assert not leaked, "the sanitiser let %d labels through" % len(leaked)
checked, still = 0, []
for src_row, out_row in zip(rows, back):
    g = str(src_row.get("label") or "")
    if len(g) < 6:
        continue
    checked += 1
    rest = json.dumps({k: v for k, v in out_row.items() if k != "query"}, ensure_ascii=False)
    if g in rest:
        still.append(g)
distinctive = checked
assert all(r["id"] == s["id"] and r["query"] == s["query"] and r["table_id"] == s["table_id"]
           for r, s in zip(rows, back)), "the sanitiser moved a row"
json.dump({"rows": len(back), "labels_non_empty": len(leaked),
           "distinctive_gold_strings_checked": checked,
           "distinctive_gold_strings_still_present": still[:10],
           "n_still_present": len(still),
           "check": "per row, the gold string must not appear anywhere in the sanitised row except in its own `query`",
           "note": ("ASTRA reads the label when it loads a row and only prints it and copies it into "
                    "the record; the functions that build prompts never see it, so blanking it "
                    "changes no prompt. It is blanked because the agent executes model-written "
                    "Python and a run that does must not hold the answers.")},
          open(proof, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
if still:
    print("  %d gold strings are still reachable from their own row (e.g. %r)" % (len(still), still[:3]))
    sys.exit(1)
print("[astra] dataset without labels: %d rows, 0 labels, %d gold strings checked per row and absent "
      "outside their own question" % (len(back), distinctive))
