"""Row loader for Earth-Bench: 248 expert-curated Earth-observation analysis questions.

What this builds, and why it is 247 and not 248
-----------------------------------------------
The paper advertises 248 questions. The file the official scorer uses as its key,
``extracted_tool_calls_GT.json``, is a 247-element list: ``question43`` is absent.
``evaluate/end_to_end.py::calculate_accuracy`` iterates the key, so question43 can never be
scored by the official grader and is not emitted here. The published Earth-Bench accuracy
figures are over these same 247.

Two gold keys ship in the same repository and they disagree
-----------------------------------------------------------
``benchmark/question.json`` stores ``evaluation[i].gt_answer.whitelist``; ``extracted_tool_calls_
GT.json`` stores ``final_answer``. They disagree on 29 of the 247 scorable questions -- 23 of the 29
fall inside the 59-question RGB block. The scorer reads ``final_answer``, and only
that key reproduces the Earth-Agent paper: scoring the repository's own released ``gpt5_AP``
predictions against it gives 162/247 = 65.59%, matching arXiv v1/v2 Table 1 exactly, while the
whitelist key gives 67.61%. So:

    ground_truth          <- extracted_tool_calls_GT.json.final_answer   primary, the scorer's key
    ground_truth_whitelist<- question.json evaluation[AP].gt_answer.whitelist  reported alongside

Two sources, both pinned, both fetched at materialize time
-----------------------------------------------------------
Questions, choices and both keys are in the GitHub repository; the 13,655 rasters and images
(16.595 GB) are on Hugging Face and are not in the GitHub repository. Both are pinned by revision
and cached under ``$COMPARE_WORK/datasets/earthbench/``. Nothing here reaches the network at run
time: the generator calls this at materialize time, and the evaluator never imports this module.

The prompt is the SOTA agent's, recovered from its own released trajectories
----------------------------------------------------------------------------
``scripts/langchain_gpt5_autoplan.py`` builds its query as

    AP_INDEX = 0 if question_info['evaluation'][0]['type'] == 'autonomous planning' else 1
    query = question['auto'] + question['data']            # note: no separator
    query += '\\n'.join([''] + ['{}.{}'.format(chr(ord('A') + i), choice) ...])
    full_query = f"{sys_prompt}\\n\\nQuestion: {query}"

and that string is reproduced byte-for-byte in the released
``evaluate_langchain/gpt5_AP/extracted_tool_calls.json[*].query``. The AP_INDEX test is copied
rather than reimplemented because the casing of ``evaluation[0]['type']`` is inconsistent upstream:
188 questions read "Instruction Following" and 60 read "autonomous planning" (lower case). Only the
AP phrasing is reproduced here, because the published 65.59% is the AP column; the IF phrasing
spells the tool sequence out and is a different column (63.16%).

Third-party origin
------------------
``COMPARATOR_PREAMBLE`` and the test in ``_ap_index`` are taken from Earth-Agent,
https://github.com/opendatalab/Earth-Agent at commit ca1dfaef750654331308a434966d307f1728fd90,
file scripts/langchain_gpt5_autoplan.py. License: MIT, Copyright (c) 2026 OpenDataLab
(licenses/MIT-Earth-Agent.txt). Modified: the preamble omits its ATTENTION item 1, as the comment
above it says; the test is unchanged.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------- pinned sources
GITHUB_REPO = "opendatalab/Earth-Agent"
SOURCE_COMMIT = "ca1dfaef750654331308a434966d307f1728fd90"
SOURCE_URL = f"https://github.com/{GITHUB_REPO}/tree/{SOURCE_COMMIT}"
_RAW = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"

HF_REPO_ID = "Sssunset/Earth-Bench"
HF_REVISION = "49ce6b784c038b63b0817cbfa8211eb053b47e37"
_HF_TREE = "https://huggingface.co/api/datasets/{repo}/tree/{rev}/{path}?recursive=true"
_HF_RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"

DEFAULT_SPLIT = "test"
N_INSTANCES = 247               # the key's length: 248 advertised, question43 has no gold
MISSING_QUESTION = 43

# Modality boundaries as the official scorer slices them: positional slices of the 247-element
# key, which is how the paper's own Appendix Tables 8/9/10 numbers were produced (the released
# gpt5_AP predictions score 61.00 / 75.00 / 59.32 under exactly these slices, matching the paper).
# Because question43 is missing from the key, these positional slices are shifted by one relative
# to the modality ranges the paper's prose gives (Spectrum q1-q101, Products q102-q188,
# RGB q189-q248): question189 is an RGB question that the scorer counts inside Products.
_MODALITY_SLICES = (("Spectrum", 0, 100), ("Products", 100, 188), ("RGB", 188, 247))

# Earth-Agent's system preamble, verbatim from scripts/langchain_gpt5_autoplan.py, minus its
# ATTENTION item 1, which is an instruction about Earth-Agent's own tool return convention
# ("Result saved at /path/to/file") and is meaningless to a system that is not calling those tools.
# Everything else, including the answer format that the official extractor's branch 2 keys on, is
# unchanged.
COMPARATOR_PREAMBLE = (
    "You are a geoscientist, and you need to use tools to answer multiple-choice questions about "
    "Earth observation data analysis. Note that if a tool returns an error, you can only try again "
    "once. Ultimately, you only need to explicitly tell me the correct choice.\n"
    "ATTENTION:\n"
    "1. For each question, you must provide the choice you think is most appropriate."
    "Don't gibe me another format. Your final answer format must be:\n"
    "<Answer>Your choice<Answer>"
)

# Where the question text's own data path is rewritten to. The upstream strings say
# "benchmark/data/questionN" because that is where the files sit in a checkout; in the task
# container the emitter's `COPY data /workspace/data` puts them here.
CONTAINER_DATA_ROOT = "/workspace/data"
UPSTREAM_DATA_ROOT = "benchmark/data"

_QUESTIONS: dict[str, Any] | None = None
_GT: list[dict[str, Any]] | None = None


# ---------------------------------------------------------------------------- source fetching
def _cache_dir() -> Path:
    # Imported here so that the module itself loads where the `compare` package is not installed.
    from compare.paths import DATASETS
    return DATASETS / "earthbench"


def _fetch(url: str, dest: Path, *, expected_size: int | None = None, tries: int = 4) -> Path:
    """Download once into the cache. Materialize-time only; nothing is fetched at run time."""
    if dest.is_file() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".tmp.{os.getpid()}")
    last: Exception | None = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "earthbench-materialize/1.0"})
            with urllib.request.urlopen(req, timeout=300) as r, tmp.open("wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 20)
            if expected_size is not None and tmp.stat().st_size != expected_size:
                raise RuntimeError(f"{url}: got {tmp.stat().st_size} bytes, expected {expected_size}")
            os.replace(tmp, dest)
            return dest
        except Exception as exc:                       # noqa: BLE001 - retried, then re-raised
            last = exc
            tmp.unlink(missing_ok=True)
            if attempt + 1 < tries:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}: {last}")


def _github_json(path: str) -> Any:
    dest = _cache_dir() / "github" / SOURCE_COMMIT[:12] / Path(path).name
    _fetch(_RAW.format(repo=GITHUB_REPO, commit=SOURCE_COMMIT, path=path), dest)
    return json.loads(dest.read_text(encoding="utf-8"))


def questions() -> dict[str, Any]:
    """benchmark/question.json -- 248 entries keyed "1".."248"."""
    global _QUESTIONS
    if _QUESTIONS is None:
        data = _github_json("benchmark/question.json")
        if not isinstance(data, dict) or len(data) != 248:
            raise RuntimeError(f"expected 248 questions, got {type(data).__name__} of "
                               f"{len(data) if hasattr(data, '__len__') else '?'}")
        _QUESTIONS = data
    return _QUESTIONS


def gold_key() -> list[dict[str, Any]]:
    """extracted_tool_calls_GT.json -- the 247-element list the official scorer reads."""
    global _GT
    if _GT is None:
        data = _github_json("extracted_tool_calls_GT.json")
        if not isinstance(data, list) or len(data) != N_INSTANCES:
            raise RuntimeError(f"expected {N_INSTANCES} gold entries, got "
                               f"{len(data) if hasattr(data, '__len__') else '?'}")
        ids = [d["question_index"] for d in data]
        missing = [i for i in range(1, 249) if f"question{i}" not in set(ids)]
        if missing != [MISSING_QUESTION]:
            raise RuntimeError(f"gold key no longer has exactly one hole at question"
                               f"{MISSING_QUESTION}; missing={missing}")
        _GT = data
    return _GT


# ---------------------------------------------------------------------------- HF image assets
def _hf_files(question_key: str) -> list[dict[str, Any]]:
    """Every file under one question's directory at the pinned HF revision, with sizes."""
    cache = _cache_dir() / "hf_tree" / HF_REVISION[:12] / f"{question_key}.json"
    if not cache.is_file():
        url = _HF_TREE.format(repo=urllib.parse.quote(HF_REPO_ID, safe="/"),
                              rev=HF_REVISION, path=urllib.parse.quote(question_key, safe="/"))
        _fetch(url, cache)
    data = json.loads(cache.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RuntimeError(f"HF tree for {question_key} is not a list")
    out = []
    prefix = question_key + "/"
    for item in data:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        path = item.get("path") or ""
        if not path.startswith(prefix):
            continue
        size = item.get("size")
        if not isinstance(size, int):
            size = ((item.get("lfs") or {}).get("size"))
        out.append({"path": path, "rel": path[len(prefix):],
                    "size": size if isinstance(size, int) else None})
    out.sort(key=lambda d: d["rel"])
    if not out:
        raise RuntimeError(f"no image assets listed for {question_key} at {HF_REVISION[:12]}")
    return out


def asset_dir(question_number: int) -> Path:
    """The shared, revision-pinned copy of one question's rasters. Downloaded once, symlinked
    into every instance that needs it, so the work folder holds one copy rather than 247."""
    qkey = f"question{int(question_number)}"
    root = _cache_dir() / "hf" / HF_REVISION[:12] / qkey
    stamp = root.with_name(qkey + ".complete")
    if stamp.is_file():
        return root
    total = 0
    for entry in _hf_files(qkey):
        url = _HF_RESOLVE.format(repo=urllib.parse.quote(HF_REPO_ID, safe="/"),
                                 rev=HF_REVISION, path=urllib.parse.quote(entry["path"], safe="/"))
        _fetch(url, root / entry["rel"], expected_size=entry["size"])
        total += entry["size"] or 0
    stamp.write_text(json.dumps({"question": qkey, "revision": HF_REVISION,
                                 "files": len(_hf_files(qkey)), "bytes": total}) + "\n",
                     encoding="utf-8")
    return root


def asset_manifest(question_number: int) -> dict[str, Any]:
    """File count and byte total for one question, from the pinned tree listing. No download."""
    files = _hf_files(f"question{int(question_number)}")
    return {"n_files": len(files),
            "bytes": sum(f["size"] or 0 for f in files),
            "names": [f["rel"] for f in files]}


# ---------------------------------------------------------------------------- rows
def _ap_index(record: dict[str, Any]) -> int:
    """The repository's own AP/IF test, copied rather than reimplemented -- see module docstring."""
    return 0 if record["evaluation"][0]["type"] == "autonomous planning" else 1


def modality(index: int) -> str:
    for name, lo, hi in _MODALITY_SLICES:
        if lo <= index < hi:
            return name
    raise IndexError(index)


def _norm_whitelist(value: Any) -> str:
    """question.json's whitelist field is a string on 243 questions and a ONE-ELEMENT LIST on five
    (q211-q215). ``str(['D'])`` is ``"['D']"``, which the official ``pred == gt`` comparison can
    never match, so leaving it unnormalised silently scores those five as permanently wrong and
    moves the secondary key's number: 66.40% rather than the correct 67.61%, and RGB 64.41 rather
    than 69.49 (on the released gpt5_AP predictions)."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        # No question upstream has more than one accepted letter. If one ever does, the joined
        # form cannot match under the official `==` and the row reads as wrong, which is visible
        # rather than silent.
        return ",".join(str(v).strip() for v in value)
    return str(value).strip()


def nominal_modality(question_number: int) -> str:
    """The modality the paper's prose assigns (Spectrum q1-q101, Products q102-q188,
    RGB q189-q248). Differs from `modality()` for question189 only, because the missing
    question43 shifts every positional boundary by one."""
    n = int(question_number)
    return "Spectrum" if n <= 101 else ("Products" if n <= 188 else "RGB")


def n_instances(split: str = DEFAULT_SPLIT) -> int:
    return N_INSTANCES


def comparator_query(index: int) -> tuple[str, str]:
    """(question_body, data_path) for one index, in Earth-Agent's own construction."""
    gt = gold_key()[index]
    num = gt["question_index"].replace("question", "")
    rec = questions()[num]
    ap = _ap_index(rec)
    data = rec["evaluation"][ap].get("data") or rec["evaluation"][1 - ap].get("data")
    if not data:
        raise RuntimeError(f"question{num} has no data path")
    # Upstream strings are relative to a checkout root; only the root is rewritten. Trailing
    # whitespace is preserved where upstream has it (question209 ends with two spaces) so the
    # string the agent reads differs from Earth-Agent's by the root and nothing else.
    if not data.startswith(UPSTREAM_DATA_ROOT):
        raise RuntimeError(f"question{num}: unexpected data root {data!r}")
    container_path = CONTAINER_DATA_ROOT + data[len(UPSTREAM_DATA_ROOT):]
    body = rec["evaluation"][ap]["question"] + container_path
    choices = rec.get("choices")
    if choices:
        body += "\n".join([""] + [f"{chr(ord('A') + i)}.{c}" for i, c in enumerate(choices)])
    return body, container_path


def load_instance(index: int, split: str = DEFAULT_SPLIT) -> dict[str, Any]:
    if not 0 <= index < N_INSTANCES:
        raise IndexError(f"index {index} out of range; Earth-Bench holds {N_INSTANCES} "
                         f"scorable questions")
    gt = gold_key()[index]
    qindex = gt["question_index"]                       # "questionN", the scorer's own row id
    num = qindex.replace("question", "")
    rec = questions()[num]
    ap = _ap_index(rec)

    raw_gold = gt.get("final_answer")
    gold = "" if raw_gold is None else str(raw_gold).strip()
    whitelist = _norm_whitelist(rec["evaluation"][ap].get("gt_answer", {}).get("whitelist"))

    body, data_path = comparator_query(index)
    manifest = asset_manifest(int(num))

    inst = {
        "global_index": index,
        "split": split,
        "question": body,
        "data_path": data_path,
        "question_number": int(num),
        "instance_result": {
            # The scored field. The oracle writes exactly this string, and branch 2 of the
            # official extractor turns it back into the letter.
            "answer": f"<Answer>{gold}<Answer>" if gold else "",
            "ground_truth": gold,
            "ground_truth_whitelist": whitelist,
            "keys_disagree": gold != whitelist,
            "gold_is_letter": gold in tuple("ABCDEF"),
            "question_index": qindex,
            "question_number": int(num),
            # Named `subset` on purpose: the emitter treats it as a stratum and refuses a
            # prefix that drops one. The 247 are ordered question1..question248, so `--n 100`
            # would otherwise emit an all-Spectrum set whose count still matches eval_n.
            "subset": modality(index),
            "subset_nominal": nominal_modality(int(num)),
            "n_choices": len(rec.get("choices") or []),
            "n_data_files": manifest["n_files"],
            "data_bytes": manifest["bytes"],
            "data_path": data_path,
            "upstream": {
                "repo": GITHUB_REPO, "commit": SOURCE_COMMIT,
                "gold_key": f"github:{GITHUB_REPO}@{SOURCE_COMMIT[:12]} "
                            f"extracted_tool_calls_GT.json::final_answer",
                "whitelist_key": f"github:{GITHUB_REPO}@{SOURCE_COMMIT[:12]} "
                                 f"benchmark/question.json::evaluation[AP].gt_answer.whitelist",
                "images": f"hf:{HF_REPO_ID}@{HF_REVISION[:12]}",
                "prompt_regime": "Auto-Planning (AP)",
            },
        },
    }
    json.dumps(inst, sort_keys=True, default=str)       # must be serialisable, and is
    return inst
