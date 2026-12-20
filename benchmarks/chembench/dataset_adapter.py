"""Load ChemBench: 2,785 chemistry questions across nine topics.

The dataset is published as nine parquet configs on Hugging Face, one per topic, and the official
headline is a micro average over every question (total_correct / total_questions), so the topic
split is a reporting axis, not nine separate benchmarks.

Two question shapes live in the same dataset and the scorer treats them differently.
2,542 are multiple choice (`target_scores`, a dict of option -> 0/1) and 243 are numeric
(`target`, with preferred_score `mae`). Upstream's `all_correct` compares the first as set
equality against every option scored 1, and the second as `mae(found, expected) == 0`, which
is exact numeric equality with no tolerance. Both rules are upstream's; its metrics.py is
shipped unchanged as `_official_chembench_metrics.py`.

The canary string in every row exists so that this dataset is not memorised from the open web.
It is never written into a task.

The nine files are downloaded at a pinned revision, checked against SHA-256 digests and cached
under `compare.paths.DATASETS / "chembench"` (or under `CHEMBENCH_CACHE` when it is set).
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

HF_REPO = "jablonkagroup/ChemBench"
HF_REVISION = "6e1d25748952393f44e35b8e85bbe567246a6430"
GH_REPO = "lamalab-org/chembench"
GH_COMMIT = "45f8bad062fe552810c52be3a328d5da8597ed30"
PYPI_VERSION = "0.3.0"

HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}"
SOURCE_URL = f"https://huggingface.co/datasets/{HF_REPO}/tree/{HF_REVISION}"
SCORER_SOURCE = (
    f"lamalab-org/chembench pypi {PYPI_VERSION} src/chembench/metrics.py::all_correct "
    "(+ mae, exact_str_match), vendored verbatim as _official_chembench_metrics.py; "
    "the micro average is the leaderboard Space's own "
    "src/submission/submit.py::compute_topic_scores, overall_score = total_correct / total_questions"
)
# Digest of `_official_chembench_metrics.py` as shipped in this folder: the upstream file preceded
# by the origin header. The upstream file alone has the digest 81efb30f...a212 given in that header.
SCORER_SHA256 = "7e1afbb713d1b935af5edb4d43034f9f4b8ddf660c67ee38c29352cfc78fbb12"
# SHA-256 of the nine parquet files at HF_REVISION.
PARQUET_SHA256 = {
    "analytical_chemistry": "a1b2937e5e99bb16f4a7767964ed78232706e33cc2eedfbe3ab39e00525f8e76",
    "chemical_preference": "b1cdc9f1133372dc3d70d11a757906464bcbf573b146c7c81512b3b37e4f8822",
    "general_chemistry": "0bdbd0d11552d115e0f9605a59eab40b28b31a5ffa267ad5a610e6aec6dace47",
    "inorganic_chemistry": "811ccd0ae78f3a5c2102bf41471278047656ff2e28c90f24bef7c0585f2572bd",
    "materials_science": "bcc0d38aad237cffd51a47646ddc383e2f8ee4ba3dae1ef5abe30b2a2aca0bfd",
    "organic_chemistry": "33ec1914041d3744e78ae588e1820035ef33eae5374f007c07c3f6dc89da2444",
    "physical_chemistry": "d57c713ebb6133c5524f5f64619b551262863a912a9dc4fd0c9752612059c0e6",
    "technical_chemistry": "ade685ec1a02a3ca4e7b7c220e1b0329af9b97e9ab1303bb77c9afceb9a85e1c",
    "toxicity_and_safety": "e67b72a859d77321520852a3477a86c6a18f251f20ac74bdbe8001c9025d39a4",
}

TOPICS = ("analytical_chemistry", "chemical_preference", "general_chemistry",
          "inorganic_chemistry", "materials_science", "organic_chemistry",
          "physical_chemistry", "technical_chemistry", "toxicity_and_safety")
DEFAULT_SPLIT = "train"          # upstream publishes every config under a `train` split; it is the test set
N_INSTANCES = 2785

_ROWS: list[dict[str, Any]] | None = None


def _cache_dir() -> Path:
    """The dataset cache of this benchmark; `CHEMBENCH_CACHE` overrides it for a shared cache."""
    override = os.environ.get("CHEMBENCH_CACHE")
    if override:
        return Path(override)
    from compare.paths import DATASETS
    return DATASETS / "chembench"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _digests() -> dict[str, str]:
    return dict(PARQUET_SHA256)


def materialize_sources() -> dict[str, str]:
    cache = _cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    want = _digests()
    for topic in TOPICS:
        dest = cache / f"{topic}.parquet"
        if not (dest.exists() and dest.stat().st_size > 0):
            urllib.request.urlretrieve(
                f"{HF_BASE}/{topic}/train-00000-of-00001.parquet", dest)
        got = _sha256(dest)
        if got != want[topic]:
            raise RuntimeError(f"{topic}.parquet digest changed: expected {want[topic]}, got {got}")
    scorer = Path(__file__).with_name("_official_chembench_metrics.py")
    got = _sha256(scorer)
    if got != SCORER_SHA256:
        raise RuntimeError(
            f"_official_chembench_metrics.py digest changed: expected {SCORER_SHA256}, got {got}")
    out = {f"{t}.parquet": want[t] for t in TOPICS}
    out.update({"_official_chembench_metrics.py": SCORER_SHA256,
                "hf_revision": HF_REVISION, "chembench_pypi": PYPI_VERSION})
    return out


def rows() -> list[dict[str, Any]]:
    """Every question, ordered by (topic, uuid) so that each topic is contiguous and the order is stable."""
    global _ROWS
    if _ROWS is None:
        import pandas as pd
        out = []
        for topic in TOPICS:
            df = pd.read_parquet(_cache_dir() / f"{topic}.parquet")
            df = df.sort_values("uuid").reset_index(drop=True)
            for r in df.to_dict("records"):
                r["_topic"] = topic
                out.append(r)
        _ROWS = out
    return _ROWS


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    del split
    return len(rows())


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    del split
    all_rows = rows()
    if not 0 <= index < len(all_rows):
        raise IndexError(f"instance {index} out of range (have {len(all_rows)})")
    r = all_rows[index]
    ex = r["examples"][0]

    target_scores = ex.get("target_scores")
    if target_scores:
        # Upstream's own lettering, from utils.py::get_answer_list:
        #   enumerations   = [chr(65 + i) for i in range(len(answers_texts))]
        #   answer_to_score = {enum: score for enum, score in zip(enumerations, answers_scores)}
        # so the dict `all_correct` compares against is keyed by LETTER, not by option text, and
        # the letters follow the ORDER the parquet stores the options in. `permute_options`
        # defaults to False in the prompter, so that order is not shuffled and is reproducible.
        scores = json.loads(target_scores) if isinstance(target_scores, str) else dict(target_scores)
        texts = list(scores.keys())
        letters = [chr(65 + i) for i in range(len(texts))]
        expected: Any = {let: scores[t] for let, t in zip(letters, texts)}
        kind = "multiple_choice"
        options = [f"{let}. {t}" for let, t in zip(letters, texts)]
    else:
        expected = ex.get("target")
        kind = "numeric"
        options = None

    return {
        "question": str(ex["input"]),
        "options": options,
        "instance_result": {
            "uuid": str(r["uuid"]),
            "name": str(r["name"]),
            "topic": str(r["_topic"]),
            "subfield": str(r.get("subfield") or ""),
            "kind": kind,
            "preferred_score": str(r["preferred_score"]),
            "expected": expected,
            "instance_index": index,
        },
    }
