"""Refuse to make a model call if the boundary is not what the run claims. Runs where the agent
runs, before ARK is started, and makes no network call."""
import csv, os, sys
fail = []
base = os.environ.get("OPENAI_BASE_URL", "")
if not base:
    fail.append(f"OPENAI_BASE_URL is not set: {base or '<unset>'}")
if not os.environ.get("OPENAI_API_KEY"):
    fail.append("OPENAI_API_KEY is empty where the agent runs")
qa = os.path.join(os.environ.get("AGENT_DIR", "."), "data/qa/prime/stark_qa/stark_qa.csv")
try:
    with open(qa, newline="", encoding="utf-8") as fh:
        bad = [r["id"] for r in csv.DictReader(fh) if r["answer_ids"].strip() != "[]"]
    if bad:
        fail.append(f"the question file given to the agent carries gold on {len(bad)} rows")
except Exception as e:
    fail.append(f"cannot read the question file at {qa}: {e}")
for p in [x for x in os.environ.get("ARK_PREFLIGHT_FORBIDDEN", "").split(":") if x]:
    if os.path.exists(p):
        fail.append(f"gold material is visible where the agent runs: {p}")
if fail:
    print("[preflight] REFUSING:"); [print("  -", f) for f in fail]; sys.exit(3)
print(f"[preflight] ok: meter={base}, question file carries no answer_ids, no gold in reach")
