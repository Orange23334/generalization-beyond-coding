"""Load the GISA evaluation set: 373 human-crafted information-seeking queries.

The upstream question file ships encrypted. Each row carries its own decryption password in
the `canary` field, and the cipher is the one published on the dataset card: a SHA-256 digest
of the password, repeated to the ciphertext's length and XOR-ed against it. Decryption
therefore needs nothing that is not already in the row, and happens here, on the host, at
generation time. The canary string exists so that the plaintext never appears online; keeping
the decryption on the host and shipping only the single question a task needs preserves that.

What the agent does not get. The gold answer for query `id` is `answer/<id>.csv` upstream, and
it is a public file. It is read here into `instance_result` -- which the emitter keeps in
`tests/`, not in `environment/` -- and is never staged into the container. The human search
trajectories (`trace/<id>.json`) are not downloaded at all: they are the annotator's own click
and query stream, so they name the exact sources the answer came from.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

HF_REPO = "RUC-NLPIR/GISA"
HF_REVISION = "e7d82d2768e9dde310e0c2c39644636a322ceb5d"
GH_REPO = "RUC-NLPIR/GISA"
GH_COMMIT = "12f615017fd4e8ac0ba853fdac1fe60d5b1296cb"

HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}"
GH_RAW = f"https://raw.githubusercontent.com/{GH_REPO}/{GH_COMMIT}"

SOURCE_URL = f"https://huggingface.co/datasets/{HF_REPO}/tree/{HF_REVISION}"
SCORER_SOURCE = (
    f"{GH_REPO} @{GH_COMMIT} eval_script/run_evaluation.py::SimpleEvaluator.evaluate_one, "
    "vendored verbatim as _official_gisa_eval.py"
)

QUESTION_FILE = "encrypted_question.jsonl"
QUESTION_SHA256 = "c0293e2a2792c19fd3ae9d139ee74b162f4d12e0dfa2793496fe7cfc20472fd0"
# sha256 of _official_gisa_eval.py as shipped here: the upstream file (6c80c9114cca001d...,
# recorded in that file's header) preceded by a five-line origin header.
SCORER_SHA256 = "b744f6d9f138bba96b5b853c1264f55f51caf67b241aa030ac6d42e6e62c4362"

DEFAULT_SPLIT = "test"
N_INSTANCES = 373
N_STABLE = 223
N_LIVE = 150
ANSWER_TYPES = ("item", "set", "list", "table")

_ROWS: list[dict[str, Any]] | None = None
_VERIFIED = False


def _cache_dir() -> Path:
    """The dataset cache: $COMPARE_WORK/datasets/gisa.

    The environment variable GISA_CACHE stays as an override for a shared cache. The import of
    `compare.paths` is local because the evaluator imports this module inside every emitted
    task, where the `compare` package is absent and the cache is never read.
    """
    override = os.environ.get("GISA_CACHE")
    if override:
        return Path(override)
    from compare.paths import DATASETS
    return DATASETS / "gisa"


def _fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    urllib.request.urlretrieve(url, dest)
    return dest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _derive_key(password: str, length: int) -> bytes:
    """The published key schedule, character for character (dataset card, 'Loading Method')."""
    hasher = hashlib.sha256()
    hasher.update(password.encode())
    key = hasher.digest()
    return key * (length // len(key)) + key[: length % len(key)]


def decrypt(ciphertext_b64: str, password: str) -> str:
    encrypted = base64.b64decode(ciphertext_b64)
    key = _derive_key(password, len(encrypted))
    decrypted = bytes(a ^ b for a, b in zip(encrypted, key))
    return decrypted.decode()


def materialize_sources() -> dict[str, str]:
    """Fetch the question file and every gold answer, then verify what was fetched.

    Returns the digest map that `generator_summary.json` records, so a corpus that changed
    upstream shows up as a digest mismatch here rather than as a quietly different score.
    """
    global _VERIFIED
    cache = _cache_dir()
    qfile = _fetch(f"{HF_BASE}/{QUESTION_FILE}", cache / QUESTION_FILE)

    got = _sha256(qfile)
    if got != QUESTION_SHA256:
        raise RuntimeError(
            f"{QUESTION_FILE} digest changed: expected {QUESTION_SHA256}, got {got}. "
            "GISA's live subset is periodically refreshed upstream; pin a new revision "
            "deliberately rather than scoring against a corpus nobody chose."
        )

    scorer = Path(__file__).with_name("_official_gisa_eval.py")
    got_scorer = _sha256(scorer)
    if got_scorer != SCORER_SHA256:
        raise RuntimeError(
            f"_official_gisa_eval.py digest changed: expected {SCORER_SHA256}, got {got_scorer}. "
            "The vendored scorer must stay as shipped: upstream's file under its origin header."
        )

    for row in _raw_rows():
        _fetch(f"{HF_BASE}/answer/{row['id']}.csv", cache / "answer" / f"{row['id']}.csv")

    _VERIFIED = True
    return {
        QUESTION_FILE: QUESTION_SHA256,
        "_official_gisa_eval.py": SCORER_SHA256,
        "hf_revision": HF_REVISION,
        "github_commit": GH_COMMIT,
    }


def _raw_rows() -> list[dict[str, Any]]:
    path = _cache_dir() / QUESTION_FILE
    if not path.exists():
        _fetch(f"{HF_BASE}/{QUESTION_FILE}", path)
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def rows() -> list[dict[str, Any]]:
    """Every query, decrypted, in the upstream file's order.

    Upstream ids are not contiguous (the dataset card says so), so instance index and query id
    are different numbers and both are recorded on every instance.
    """
    global _ROWS
    if _ROWS is None:
        out = []
        for r in _raw_rows():
            r = dict(r)
            r["question"] = decrypt(str(r["question"]), str(r["canary"]))
            out.append(r)
        _ROWS = out
    return _ROWS


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    del split
    return len(rows())


def gold_path(qid: int | str) -> Path:
    return _cache_dir() / "answer" / f"{qid}.csv"


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    del split
    all_rows = rows()
    if not 0 <= index < len(all_rows):
        raise IndexError(f"instance {index} out of range (have {len(all_rows)})")
    row = all_rows[index]
    qid = row["id"]
    gold = gold_path(qid)
    if not gold.exists():
        _fetch(f"{HF_BASE}/answer/{qid}.csv", gold)

    return {
        "question": row["question"],
        "instance_result": {
            "gisa_id": qid,
            "answer_type": row["answer_type"],
            "question_type": row["question_type"],
            "topic": row["topic"],
            "gold_csv": gold.read_text(encoding="utf-8", errors="replace"),
            "instance_index": index,
        },
    }
