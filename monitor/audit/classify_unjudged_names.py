#!/usr/bin/env python3
r"""Rows the type judge never reached, settled by name where the name settles it.

Some rows carry no `method_type` at all. `verify_method_type.py --unknown` does not reach them:
it needs a sentence from the paper that is ABOUT the row, and these rows have none -- they come
from official leaderboard tables, where a name and a number are all there is.

Most of them do not need one. `GPT-4o-mini`, `DeepSeek-Chat`, `Gemini-2.5-pro` are models by their
names, and `XGBoost`, `KernelSVM`, `RF`, `Logreg`, `sampleMCTS` are classical algorithms -- neither
has an agent architecture and no reading of any paper would change that. Asking an LLM to confirm
that `XGBoost` is not a multi-agent system spends money to be told what the string already says.

What this does NOT do is guess. A name that is not on one of these lists keeps its empty type,
because "we could not tell" is a state the page already renders and a wrong `model` is not.

  frontier / model names   `FRONTIER` and `NOT_FRONTIER` from tier_by_run_value, the same tests the
                           scaffold-gain baseline pool is drawn with.
  classical algorithms     named methods with no LLM in them at all.

    python classify_unjudged_names.py            # dry run
    python classify_unjudged_names.py --apply
"""
import collections, glob, json, os, re, sys
import config

D = config.D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
VERSION = "unjudged1"

from render_leaderboard import method_kind                      # noqa: E402
from tier_by_run_value import FRONTIER, NOT_FRONTIER            # noqa: E402

# Vendor-prefixed and bare-family names the corpus-wide `FRONTIER` test does not take, because it
# anchors on the family word at the start: `OpenAI o1`, `Anthropic Claude 4`, `Opus 4.7`.
VENDOR_MODEL = re.compile(
    r'^\s*(?:openai|anthropic|google|deepmind|meta|mistral|alibaba|moonshot|zhipu|xai)?\s*'
    r'(?:opus|sonnet|haiku|o[134]|gpt|claude|gemini|llama|qwen|grok|kimi|glm)'
    r'[\s.\-]*[\d.]*\s*(?:\([^)]*\))?\s*$', re.I)

# Classical / statistical methods. Anchored to the WHOLE name: `RF` is a random forest, but
# `RF-Agent` is not, and a substring test would take both.
CLASSICAL = re.compile(
    r'^\s*(?:'
    r'xgboost|lightgbm|catboost|random\s*forest|rf|gbdt|adaboost|decision\s*tree|'
    r'kernel\s*svm|svm|svc|logreg|logistic(?:\s+regression)?|linear(?:\s+regression)?|ridge|lasso|'
    r'knn|k-?means|naive\s*bayes|nb|mlp|irv|multitask|'
    r'sample\s*mcts|mcts|sample\s*rhea|rhea|olets|ga|genetic|greedy|random(?:\s+agent)?|'
    r'bm25|tf-?idf|word2vec|glove|fasttext'
    r')\s*(?:\([^)]*\))?\s*$', re.I)


def main():
    apply = "--apply" in sys.argv
    stat, files, shown = collections.Counter(), {}, []
    for f in sorted(glob.glob(f"{D}/_v3_audit/*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if (d.get("provenance") or {}).get("extract_version") != "e12" or d.get("out_of_scope"):
            continue
        touched = False
        for r in d.get("leaderboard") or []:
            if method_kind(r) is not None:
                continue
            m = str(r.get("method") or "").strip()
            if not m:
                stat["no name at all — left alone"] += 1
                continue
            if FRONTIER.match(m) or VENDOR_MODEL.match(m):
                why = "the name is a general frontier model"
            elif CLASSICAL.match(m):
                why = "the name is a classical algorithm with no language model in it"
            elif NOT_FRONTIER.match(m):
                why = "the name is a non-model baseline (random, human, an oracle)"
            else:
                stat["name settles nothing — type left empty"] += 1
                if len(shown) < 10:
                    shown.append((d.get("benchmark", "")[:22], m[:28], "(left empty)"))
                continue
            r["method_type"] = "model"
            r["method_type_reason"] = f"mechanical, no paper read: {why}"
            r["unjudged_name_version"] = VERSION
            stat["typed as model from the name"] += 1
            touched = True
        if touched:
            files[f] = d

    for k, v in stat.most_common():
        print(f"  {k:44}{v}")
    if shown:
        print("\n  left empty, because the name does not say:")
        for b, m, _ in shown:
            print(f"    {b:24}{m}")
    if apply:
        for f, d in files.items():
            d.setdefault("provenance", {})["unjudged_name_version"] = VERSION
            json.dump(d, open(f, "w"), ensure_ascii=False, indent=1)
        print(f"\n  written to {len(files)} records")
    else:
        print("\n  dry run; pass --apply to write")


if __name__ == "__main__":
    main()
