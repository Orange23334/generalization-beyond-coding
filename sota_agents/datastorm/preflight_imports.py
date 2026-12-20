"""Import-only preflight for a DataSTORM run; it spends nothing.

Several failures of this agent only appear on a lazy import that the run reaches after it has
already made paid calls (rm.py imports knowledge_storm.datatalk_agent.library on the FIRST
DatatalkRM query), and tree_simulator.py catches a failed retrieval and carries on, which leaves a
finished record built on zero data retrievals. This module performs that import and renders one
table through the o200k_base tokenizer path, with the working directory set to the clone the way
the real entry script sets it. No model call, no network, no database.
"""
import os
import sys
import time

# The real entry point is <clone>/datatalk_basic_article_generation_costorm.py, so this is its sys.path[0].
sys.path.insert(0, os.environ["AGENT_DIR"])
t = time.time()
from knowledge_storm.datatalk_agent import library                      # rm.py:1026, on the first query
from knowledge_storm.datatalk_agent.state import json_to_panda_markdown_token_limited as render
n = len(render([{"a": i, "b": "x" * 40, "c": i * 1.5} for i in range(400)]))  # library.py:497 -> o200k_base
print(f"  preflight: datatalk_agent.library + o200k_base render OK "
      f"({n} chars, {time.time() - t:.1f}s, no model call)")
