"""Row loader for MultiHiertt: numerical reasoning over multiple hierarchical tables plus text.

The split is dev. The answers of the official test split are private (the 1,566 test records carry
`qa` keys == ['question'] only) and are scored only through the benchmark's CodaLab competition.
The 1,044-item dev split is the whole of what recent work, including the SOTA agent, reports on.
The benchmark paper's Table 3 gives "Development Set Size 1,044 (10%)", and the file holds 1,044
entries with 1,044 unique uids.

The gold ships inside the input record, so this loader splits it in two.
multihiertt_data/dev.json stores each item's answer in the same record as its document:
qa.answer, qa.program (the full gold DSL), qa.table_evidence and qa.text_evidence (gold supporting
cell ids), and qa.question_type (which tells whether the answer is a span or an arithmetic
result). `document` below carries the input fields only -- uid, paragraphs, tables,
table_description and qa.question -- and every gold field goes to `instance_result`, which the
emitter writes to tests/gold.json and Harbor copies into the container only after the agent phase.
_assert_gold_free() re-checks that split on every instance.

The source is pinned and fetched at materialize time. The Hugging Face revision below is a commit
sha, not a branch, and the download is checked against the md5 of the file the paper's instances
were built from. Nothing is fetched at instance-load time: by then the container's egress is closed.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

HF_REPO = "yilunzhao/MultiHiertt"
HF_REVISION = "f18473da528dede3d9ce2274366d9ee8102ea0fd"      # lastModified 2024-10-22
HF_FILE = "multihiertt_data/dev.json"
SOURCE_URL = (f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{HF_FILE}")
SOURCE_MD5 = "aa73b7ebb90f93de0f7ae13381055921"
SOURCE_BYTES = 36118558
OFFICIAL_REPO = "https://github.com/psunlpgroup/MultiHiertt"
OFFICIAL_COMMIT = "45bd9ccdf3142ea059bd5e69c0afb83437fa539c"

DEFAULT_SPLIT = "dev"
N_INSTANCES = 1044
GOLD_KEYS = ("answer", "program", "table_evidence", "text_evidence", "question_type")
_TABLE_MARKER = re.compile(r"^##\s*Table\s+(\d+)\s*##$")
_CACHE: list[dict[str, Any]] | None = None


def _cache_path() -> Path:
    # The dataset cache lives under the work root ($COMPARE_WORK/datasets). The import is local
    # because this module is also copied into every emitted task, where the `compare` package is
    # absent and the cache is never read.
    from compare.paths import DATASETS
    return DATASETS / "multihiertt" / "multihiertt_dev.json"


def _rows() -> list[dict[str, Any]]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    p = _cache_path()
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        with urllib.request.urlopen(SOURCE_URL, timeout=900) as r:
            tmp.write_bytes(r.read())
        tmp.replace(p)
    raw = p.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    if md5 != SOURCE_MD5:
        raise RuntimeError(
            f"{p} has md5 {md5} ({len(raw)} bytes); this build was measured on {SOURCE_MD5} "
            f"({SOURCE_BYTES} bytes) from {SOURCE_URL}. Delete the cache and re-materialize.")
    rows = json.loads(raw.decode("utf-8"))
    if len(rows) != N_INSTANCES:
        raise RuntimeError(f"expected {N_INSTANCES} MultiHiertt dev records, got {len(rows)}")
    uids = {r.get("uid") for r in rows}
    if len(uids) != N_INSTANCES:
        raise RuntimeError(f"expected {N_INSTANCES} unique uids, got {len(uids)}")
    _CACHE = rows
    return rows


def render_document(record: dict[str, Any]) -> str:
    """The document as continuous text: the released paragraph stream with each table spliced in
    where its own '## Table k ##' marker sits.

    This is the shape the SOTA agent's loader builds (mocafin/data.py::load_multihiertt joins the
    paragraphs into `context` and the tables into `table`), so the prompt carries the same
    information that agent receives. Across all 1,044 records the markers enumerate exactly
    range(len(tables)), so no table is dropped and none is inserted twice.
    """
    tables = record.get("tables") or []
    out: list[str] = []
    for para in record.get("paragraphs") or []:
        m = _TABLE_MARKER.match(str(para).strip())
        if m:
            k = int(m.group(1))
            out.append(f"## Table {k} ##")
            if 0 <= k < len(tables):
                out.append(str(tables[k]))
        else:
            out.append(str(para))
    return "\n\n".join(out)


def _assert_gold_free(document: dict[str, Any], index: int) -> None:
    blob = json.dumps(document, sort_keys=True, default=str)
    qa = document.get("qa")
    if isinstance(qa, dict) and set(qa) - {"question"}:
        raise RuntimeError(f"instance {index}: qa carries more than the question: {sorted(qa)}")
    for key in GOLD_KEYS:
        if f'"{key}"' in blob:
            raise RuntimeError(f"instance {index}: gold key {key!r} reached the agent-visible document")


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    return N_INSTANCES


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    if not 0 <= index < N_INSTANCES:
        raise IndexError(f"index {index} out of range; MultiHiertt dev holds {N_INSTANCES} items")
    row = _rows()[index]
    qa = row.get("qa") or {}
    uid = str(row.get("uid"))

    document = {
        "uid": uid,
        "question": str(qa.get("question", "")),
        "paragraphs": list(row.get("paragraphs") or []),
        "tables": list(row.get("tables") or []),
        "table_description": dict(row.get("table_description") or {}),
    }
    _assert_gold_free(document, index)

    answer = qa.get("answer")
    program = qa.get("program") or ""
    question_type = str(qa.get("question_type") or ("arithmetic" if program else "span_selection"))

    inst = {
        "global_index": index,
        "split": split,
        "uid": uid,
        "question": document["question"],
        "document": document,
        "document_text": render_document(row),
        "instance_result": {
            "answer": answer,
            "program": program,
            # `arm` is the emitter's own stratification key: it refuses a prefix that would drop an
            # entire arm. MultiHiertt divides into 842 arithmetic and 202 span_selection items,
            # interleaved in the released order. This lives in gold, never in the document, because
            # knowing which arm an item is in tells the agent the shape of the answer.
            "arm": question_type,
            "uid": uid,
            "upstream": {
                "dataset": f"hf:{HF_REPO}@{HF_REVISION}",
                "file": HF_FILE,
                "split": DEFAULT_SPLIT,
                "index": index,
                "official_scorer": f"{OFFICIAL_REPO}@{OFFICIAL_COMMIT}",
            },
        },
    }
    json.dumps(inst, sort_keys=True, default=str)
    return inst
