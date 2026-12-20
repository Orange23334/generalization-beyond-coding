"""Configuration shared by every audit script.

The scripts of this folder were written against one data root, one OpenAI-compatible endpoint and a few
key files. This module is the only place where those are decided; nothing here has a machine-specific
default, and credentials come from the environment only.

    AUDIT_ROOT                 data root of an audit run (records, caches, page payload); default ./work/audit
    OPENAI_BASE_URL            the endpoint the model calls go to
    OPENAI_API_KEY             its key; several keys separated by commas are used in rotation
    AUDIT_MODEL_SMALL          model of the per-paper extraction and of most judgments (default openai/gpt-5.4-mini)
    AUDIT_MODEL                model of the strong re-read and of the harder judgments (default openai/gpt-5.4)
    SEMANTIC_SCHOLAR_API_KEY   citation lists (optional; several keys separated by commas are used in
                               rotation; without it the public rate limit applies)
    GITHUB_TOKEN               repository lookups (optional; raises the rate limit)
    PAPERCLIP_BIN              optional full-text search command used as one fallback when resolving a paper
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("AUDIT_ROOT", os.path.join(os.environ.get("COMPARE_WORK", "work"), "audit"))).expanduser().resolve()
D = str(ROOT)                      # the scripts' historical name for the data root

BASE = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
MODEL_SMALL = os.environ.get("AUDIT_MODEL_SMALL", "openai/gpt-5.4-mini")
MODEL = os.environ.get("AUDIT_MODEL", "openai/gpt-5.4")
PAPERCLIP = os.environ.get("PAPERCLIP_BIN", "")

HERE = Path(__file__).resolve().parent          # the folder of the audit scripts


def api_keys():
    """Keys of the model endpoint, from OPENAI_API_KEY (comma-separated for rotation). Never read from a file."""
    return [k.strip() for k in os.environ.get("OPENAI_API_KEY", "").split(",") if k.strip()]


def api_key(i=0):
    """The i-th key in rotation; raises a clear error when none is configured."""
    keys = api_keys()
    if not keys:
        raise RuntimeError("OPENAI_API_KEY is not set (see monitor/audit/config.py)")
    return keys[i % len(keys)]


def semantic_scholar_key():
    return os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")


def github_token():
    return os.environ.get("GITHUB_TOKEN", "")


def require_endpoint():
    """Called by scripts that are about to make a model call."""
    if not BASE:
        raise RuntimeError("OPENAI_BASE_URL is not set (see monitor/audit/config.py)")
    return BASE
