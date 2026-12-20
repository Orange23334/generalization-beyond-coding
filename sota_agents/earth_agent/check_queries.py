#!/usr/bin/env python3
"""Check that stripping the gold does not change the prompt.

    check_queries.py <earthagent_run.py> <original question.json> <stripped question.json>

Builds every query both ways with the runner's OWN load_questions/build_query and requires all 248
to be byte-identical. Run with the agent's interpreter (the runner imports its packages).
"""
import importlib.util, sys
from pathlib import Path
s = importlib.util.spec_from_file_location("earthagent_run", sys.argv[1])
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
a, b = m.load_questions(Path(sys.argv[2])), m.load_questions(Path(sys.argv[3]))
assert set(a) == set(b) and len(a) == 248
bad = [k for k in a if m.build_query(a[k]) != m.build_query(b[k])]
print(f"[inputs] queries identical for {len(a)} questions" if not bad else f"DIFFER: {bad[:5]}")
sys.exit(1 if bad else 0)
