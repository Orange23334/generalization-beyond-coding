# Origin: MoCA-Agent (UBC-NLP), https://github.com/UBC-NLP/MoCA-Agent,
# commit f8004486749f7061e4f426320f71283e66a649a2, file mocafin/config.py.
# License: MIT, Copyright (c) 2026 The MoCA-Fin Authors (see THIRD_PARTY_NOTICES.md).
# Not modified: the code below this header is the upstream file.
"""Configuration for the standalone MoCA-Fin package."""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# Backend credentials.
#
# MoCA-Fin reads everything from environment variables — NO secrets are baked
# into the source. For the public reproduction path you only need the vLLM
# variables below (LLM_BACKEND=vllm). The Azure variables are optional and
# only used when LLM_BACKEND=azure.
# ---------------------------------------------------------------------------
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_API_VERSION = os.getenv(
    "AZURE_OPENAI_API_VERSION",
    "2025-01-01-preview",
)
AZURE_DEPLOYMENT_NAME = os.getenv(
    "AZURE_DEPLOYMENT_NAME",
    "gpt-4o",
)

# LLM backend selection: "azure" (default) or "vllm" (OpenAI-compatible).
LLM_BACKEND = os.getenv("LLM_BACKEND", "azure").strip().lower()
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL_NAME", "Qwen/Qwen3.6-27B")
VLLM_VISION_BASE_URL = os.getenv("VLLM_VISION_BASE_URL", VLLM_BASE_URL)
VLLM_VISION_MODEL_NAME = os.getenv("VLLM_VISION_MODEL_NAME", VLLM_MODEL_NAME)
# Qwen3 reasoning models emit <think>...</think> via reasoning_content. For
# agent JSON calls this is wasted compute and frequently truncates the final
# JSON. Default OFF; set VLLM_ENABLE_THINKING=1 to re-enable for diagnostics.
VLLM_ENABLE_THINKING = os.getenv("VLLM_ENABLE_THINKING", "0").lower() in {"1", "true", "yes"}
# Mistral's tokenizer rejects any chat_template / chat_template_kwargs params.
# Set VLLM_DISABLE_CHAT_TEMPLATE_KWARGS=1 when serving a Mistral model so we
# skip the automatic enable_thinking=False injection.
VLLM_DISABLE_CHAT_TEMPLATE_KWARGS = os.getenv("VLLM_DISABLE_CHAT_TEMPLATE_KWARGS", "0").lower() in {"1", "true", "yes"}

# Output token budget per LLM call.
#   MOCAFIN_MAX_TOKENS=0  → uncapped: omit the param so the model stops on its
#                           own (bounded only by vllm --max-model-len).
#   any positive int      → hard cap on completion length.
# vLLM default is uncapped; Azure default keeps the historical 2048 cap.
_DEFAULT_MAX_TOKENS_FALLBACK = "0" if LLM_BACKEND == "vllm" else "2048"
DEFAULT_MAX_TOKENS = int(os.getenv("MOCAFIN_MAX_TOKENS", _DEFAULT_MAX_TOKENS_FALLBACK))
DEFAULT_TEMPERATURE = float(os.getenv("MOCAFIN_TEMPERATURE", "0.2"))
EXECUTION_TIMEOUT = int(os.getenv("MOCAFIN_EXECUTION_TIMEOUT", "10"))
MAX_MARKET_REPAIR_ROUNDS = int(os.getenv("MOCAFIN_REPAIR_ROUNDS", "1"))
MAX_CLAIMS = int(os.getenv("MOCAFIN_MAX_CLAIMS", "10"))
ENABLE_BASELINE_PROPOSER = os.getenv("MOCAFIN_ENABLE_BASELINE_PROPOSER", "1").lower() not in {"0", "false", "no"}
BASELINE_FALLBACK_SCORE = float(os.getenv("MOCAFIN_BASELINE_FALLBACK_SCORE", "2.0"))
ALWAYS_RUN_BASELINE = os.getenv("MOCAFIN_ALWAYS_RUN_BASELINE", "1").lower() not in {"0", "false", "no"}
SELECTOR_MIN_MARKET_CONFIDENCE = float(os.getenv("MOCAFIN_SELECTOR_MIN_MARKET_CONFIDENCE", "0.78"))
SELECTOR_MIN_MOCA_SCORE = float(os.getenv("MOCAFIN_SELECTOR_MIN_MOCA_SCORE", "2.20"))
SELECTOR_SWITCH_CONFIDENCE = float(os.getenv("MOCAFIN_SELECTOR_SWITCH_CONFIDENCE", "0.72"))
SELECTOR_MIN_MOCA_VOTES = int(os.getenv("MOCAFIN_SELECTOR_MIN_MOCA_VOTES", "3"))
SELECTOR_WEIGHTED_MARGIN = float(os.getenv("MOCAFIN_SELECTOR_WEIGHTED_MARGIN", "0.65"))
ENABLE_CONFLICT_ARBITER = os.getenv("MOCAFIN_ENABLE_CONFLICT_ARBITER", "1").lower() not in {"0", "false", "no"}
ARBITER_MIN_SCORE = float(os.getenv("MOCAFIN_ARBITER_MIN_SCORE", "2.25"))

SELECTOR_ASPECTS = (
    "general",
    "extraction",
    "formula",
    "scale",
)

_DEFAULT_ROLES_ENV = os.getenv("MOCAFIN_ROLES", "")
if _DEFAULT_ROLES_ENV.strip():
    DEFAULT_ROLES = tuple(r.strip() for r in _DEFAULT_ROLES_ENV.split(",") if r.strip())
else:
    DEFAULT_ROLES = (
        "extractor",
        "formula",
        "accountant",
        "skeptic",
    )

ROLE_WEIGHTS = {
    "extractor": 1.00,
    "formula": 1.00,
    "accountant": 1.10,
    "skeptic": 0.95,
}

CLAIM_ACCEPT_THRESHOLD = float(os.getenv("MOCAFIN_ACCEPT_THRESHOLD", "0.62"))
CLAIM_REJECT_THRESHOLD = float(os.getenv("MOCAFIN_REJECT_THRESHOLD", "0.38"))
