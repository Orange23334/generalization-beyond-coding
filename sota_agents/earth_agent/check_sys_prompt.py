#!/usr/bin/env python3
"""Check that the runner's system prompt is the one in the clone.

    check_sys_prompt.py <earthagent_run.py> <clone>/scripts/langchain_gpt5_autoplan.py
"""
import sys
def lit(path, name):
    s = open(path).read(); i = s.index(name + " = '''") + len(name + " = '''"); return s[i:s.index("'''", i)]
sys.exit(0 if lit(sys.argv[1], "SYS_PROMPT") == lit(sys.argv[2], "sys_prompt") else 1)
