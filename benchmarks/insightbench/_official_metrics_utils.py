# Origin: InsightBench, https://github.com/ServiceNow/insight-bench, commit
# 33c27c1282cb7ed73267d36fb84e27b6ea8aac2b, file insightbench/utils/metrics_utils.py.
# License of the source: MIT (LICENSE file of the upstream repository).
# Not modified: everything below this header is the upstream file, byte for byte
# (sha256 28aa1426dea667d33cf5d57c3abbf9c73270cdb7228c1b02903aa04e35ab3c45).
from insightbench.utils.eval_utils import (
    compute_rouge_score,
    compute_g_eval,
    compute_llama3_eval,
)


def score_insight(gt_insight, pred_insight, score_name):
    """
    Get the scoring function based on the score_name.

    Returns:
    --------
    score (float): The score of the prediction based on the ground truth.
    """
    if score_name == "rouge1":
        score = compute_rouge_score(pred_insight, gt_insight)
    elif score_name == "g_eval":
        score = compute_g_eval(pred_insight, gt_insight, top_logprobs=5) / 10.0
    elif score_name == "llama3_eval":
        score = compute_llama3_eval(pred_insight, gt_insight, top_logprobs=5) / 10.0
    else:
        raise ValueError(f"Unknown score_name: {score_name}")

    # score has to be between 0 and 1
    assert score >= 0 and score <= 1

    return score
