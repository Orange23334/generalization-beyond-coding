#!/usr/bin/env python3
"""Put the real MultiHiertt gold answers back into a gold-free MoCA-Agent run. Host side, no model call.

    rehydrate_multihiertt.py <agent clone> <raw results .jsonl> <goldmap.json> <rehydrated out .jsonl> <metrics out .json>

The container wrote the sentinel as gold_answer, so MoCA's own verdict is recomputed here with its
own answers_match (the clone's, not a paraphrase) exactly as mocafin/evaluate.py calls it: source
'multihiertt', eval_protocol default, no percent_normalize. is_consistent needs no gold and is left
as the run recorded it. Run it with the agent's interpreter: mocafin.executor imports .config through
the package. score.py takes the rehydrated file unchanged (it refuses any record whose gold_answer
differs from the benchmark's, so it would refuse the sentinel).
"""
import json, sys
clone, raw, goldp, outp, metp = sys.argv[1:6]
sys.path.insert(0, clone)
from mocafin.executor import answers_match          # the agent's own scorer, byte-for-byte
gm = json.load(open(goldp, encoding="utf-8")); gold = gm["gold_by_uid"]; sentinel = gm["sentinel"]
n = ok = code_ok = 0
with open(outp, "w", encoding="utf-8") as out:
    for line in open(raw, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        uid = str(r.get("id"))
        assert str(r.get("gold_answer")) == sentinel, f"{uid}: gold_answer is not the sentinel: this run was not gold-isolated"
        g = gold[uid]
        r["gold_answer"] = g
        r["is_correct"] = bool(r.get("code_success")) and answers_match(
            r.get("code_output") or "", g, source="multihiertt", eval_protocol="default")
        r["gold_rehydrated_on_host"] = True
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
        n += 1; ok += int(r["is_correct"]); code_ok += int(bool(r.get("code_success")))
m = {"n": n, "moca_answer_accuracy": round(100 * ok / n, 2) if n else None,
     "code_execution_rate": round(100 * code_ok / n, 2) if n else None,
     "note": "MoCA's own column, recomputed on the host after gold rehydration; the in-container metrics file is 0.00 by construction"}
json.dump(m, open(metp, "w", encoding="utf-8"), indent=1)
print("[rehydrate]", json.dumps(m))
