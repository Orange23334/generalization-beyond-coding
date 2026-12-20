"""Row loader for OOLONG-synth at a 262,144-token context, labels-off condition.

Source: huggingface.co/datasets/oolongbench/oolong-synth, `test` split, filtered to
context_len == 262144, the FIRST 192 rows IN DATASET ORDER. That is the slice the paired SOTA agent
(EnSI-RAG) evaluates: 8 distinct context windows over five source datasets.

The slice is extracted once into `$COMPARE_WORK/datasets/oolong/` (columns preserved verbatim,
except that the with-labels context column is not kept) and read from there afterwards.

Label condition. OOLONG's own runner (abertsch72/oolong, src/eval/eval_script_batched.py) reads
`context_window_text` and switches to `context_window_text_with_labels` only under its optional
`--labels` flag. With labels the per-item classification is already done and the task is pure
aggregation, so the two conditions are not the same difficulty and their scores must not be pooled.
This build holds the labels-off condition only: it is OOLONG's default, and it is the column
EnSI-RAG reads.
"""
from __future__ import annotations
import urllib.request
from pathlib import Path
from typing import Any

HF_DATASET = "oolongbench/oolong-synth"
SOURCE_SPLIT = "test"
CONTEXT_LEN = 262144
N_ROWS = 192
# Labels-off only: the SOTA agent reads `context_window_text`, and labels-off is also OOLONG's own
# default condition.
CONDITIONS = ("labels_off",)
N_INSTANCES = N_ROWS * len(CONDITIONS)
DEFAULT_SPLIT = "test"
_CACHE: list[dict[str, Any]] | None = None


def _cache_path() -> Path:
    # Imported here so that the module itself loads where the `compare` package is not installed.
    from compare.paths import DATASETS
    return DATASETS / "oolong" / "oolong_synth_test_262144_first192.parquet"


PARQUET_BASE = (f"https://huggingface.co/datasets/{HF_DATASET}/resolve/refs%2Fconvert%2Fparquet"
                f"/default/{SOURCE_SPLIT}/")
# Dataset order is the selection rule, so the shards are read in order and the scan stops at 192
# rows; sorting afterwards would select a different 192 than the SOTA agent's. The test split ships
# 41 shards and the eligible rows are scattered through them, so they are walked in name order and
# rows are accumulated until N_ROWS is reached.
PARQUET_SHARDS = tuple(f"{i:04d}.parquet" for i in range(41))


def _build_cache(dest: Path) -> None:
    """Materialize the 262144-token slice of the published test split.

    Everything is derived from the public dataset, so no separate hosting is required. The shards
    are fetched one at a time and discarded after reading; the cached slice is about 2 MB.
    """
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
    import tempfile
    dest.parent.mkdir(parents=True, exist_ok=True)
    tabs, have = [], 0
    with tempfile.TemporaryDirectory() as td:
        for shard in PARQUET_SHARDS:          # name order == dataset order
            if have >= N_ROWS:
                break
            local = Path(td) / shard
            try:
                with urllib.request.urlopen(PARQUET_BASE + shard, timeout=3600) as r:
                    local.write_bytes(r.read())
            except urllib.error.HTTPError as e:
                if e.code == 404:             # fewer shards than the upper bound assumed
                    break
                raise
            f = pq.ParquetFile(local)
            for rg in range(f.num_row_groups):
                if have >= N_ROWS:
                    break
                t = f.read_row_group(rg)
                m = pc.equal(t.column("context_len"), CONTEXT_LEN)
                if pc.sum(pc.cast(m, pa.int32())).as_py():
                    sel = t.filter(m)
                    if have + sel.num_rows > N_ROWS:
                        sel = sel.slice(0, N_ROWS - have)
                    tabs.append(sel)
                    have += sel.num_rows
            local.unlink()
    if have != N_ROWS:
        raise RuntimeError(f"expected {N_ROWS} rows at context_len {CONTEXT_LEN} in the "
                           f"{SOURCE_SPLIT} split, found {have}")
    all_t = pa.concat_tables(tabs)            # no sort: dataset order is the selection rule
    keep = [c for c in all_t.column_names if c != "context_window_text_with_labels"]
    tmp = dest.with_suffix(".part")
    pq.write_table(all_t.select(keep), tmp, compression="zstd")
    tmp.replace(dest)


def _rows() -> list[dict[str, Any]]:
    global _CACHE
    if _CACHE is None:
        p = _cache_path()
        if not p.is_file():
            _build_cache(p)
        import pyarrow.parquet as pq
        rows = pq.read_table(p).to_pylist()
        if len(rows) != N_ROWS:
            raise RuntimeError(f"expected {N_ROWS} rows at context_len {CONTEXT_LEN}, got {len(rows)}")
        bad = {r["context_len"] for r in rows} - {CONTEXT_LEN}
        if bad:
            raise RuntimeError(f"cache holds foreign context lengths: {sorted(bad)}")
        _CACHE = rows
    return _CACHE


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    return N_INSTANCES


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    if not 0 <= index < N_INSTANCES:
        raise IndexError(f"index {index} out of range; this build holds {N_INSTANCES} instances "
                         f"({N_ROWS} questions, labels_off only)")
    row_index, cond_index = index % N_ROWS, index // N_ROWS
    condition = CONDITIONS[cond_index]
    row = _rows()[row_index]
    context = row["context_window_text"]
    if not context:
        raise RuntimeError(f"row {row_index} has no context for condition {condition}")
    return {
        "global_index": index,
        "split": split,
        "condition": condition,
        "context": context,
        "question": row["question"],
        "instance_result": {
            # Field names match the upstream datapoint dict so the scorer reads them directly.
            "answer": row["answer"],
            "answer_type": row["answer_type"],
            "id": row["id"],
            "context_window_id": row["context_window_id"],
            "dataset": row["dataset"],
            "task": row["task"],
            "task_group": row["task_group"],
            "num_labels": row["num_labels"],
            "input_subset": row["input_subset"],
            "context_len": row["context_len"],
            "condition": condition,
            "labels_pre_applied": condition == "labels_on",
            "row_index": row_index,
            "upstream": {"hf_dataset": HF_DATASET, "split": SOURCE_SPLIT,
                         "context_len": CONTEXT_LEN, "row_index": row_index},
        },
    }
