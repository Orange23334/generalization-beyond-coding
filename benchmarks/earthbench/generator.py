"""Materializes Earth-Bench instances: the question in Earth-Agent's Auto-Planning phrasing, a
link to the question's raster and image files, and the gold record."""
from __future__ import annotations

import json
import os
from pathlib import Path

from dataset_adapter import (
    COMPARATOR_PREAMBLE,
    DEFAULT_SPLIT,
    asset_dir,
    load_instance,
)


TASK_SIGNATURE = {
    "name": "answer_earth_observation_question",
    "description": (
        "Answer one Earth-Bench multiple-choice Earth-observation analysis question by analysing "
        "the raster and image files supplied with it. Return FINAL(answer=..., rationale=...). "
        "Only `answer` is scored, by the benchmark's own end-to-end extractor, so it must carry "
        "the choice in the format <Answer>X<Answer>."
    ),
    "spec": {"output": [
        {"name": "answer", "type": "str",
         "description": "The chosen option, formatted exactly as <Answer>X<Answer> where X is "
                        "the option letter."},
        {"name": "rationale", "type": "str",
         "description": "How the files were analysed and why that option follows."},
    ]},
}


# Earth-Agent's own system preamble (minus its tool-return convention), followed by what changes
# when the solver is a shell-and-python agent instead of a 104-tool ReAct loop: where the files
# are, that there is no network, and which libraries are installed in the task image.
#
# The answer format matters. The official pipeline runs a per-question GPT-4o rewrite
# (process/polish_answer.py) before its extractor, and that step cannot run in an agent phase
# that reaches only the model endpoint. Asking for <Answer>X<Answer> makes branch 2 of the
# official extractor fire on the raw output instead.
_ENVIRONMENT_NOTE = (
    "The data files for this question are already on disk inside the container, at the path given "
    "in the question below. There is no network access, so do not try to download anything and do "
    "not try to install packages. Analyse the files yourself with the shell and with python. These "
    "are already installed and import cleanly: numpy, scipy, pandas, tifffile and imagecodecs (read "
    "GeoTIFF rasters with `tifffile.TiffFile(path)`; `.pages[0].asarray()` gives the pixel array and "
    "`.geotiff_metadata` gives ModelPixelScale, ModelTiepoint and the GeoKeys, including the CRS), "
    "pyproj (coordinate transforms and CRS lookup by EPSG code), scikit-image, "
    "opencv-python-headless (cv2), statsmodels, matplotlib and Pillow. Note that rasterio and GDAL "
    "are NOT available in this image, so read rasters with tifffile rather than looking for them. "
    "Most files are GeoTIFF rasters (.tif); some questions ship .jpg or .png images instead. A "
    "question may come with anything from two files to several hundred, so list the directory "
    "before you start and plan the work over all of the files the question refers to."
)

_ANSWER_FORMAT = (
    "The value of \"answer\" must be exactly <Answer>X<Answer>, where X is the single letter of "
    "the option you are choosing (for example <Answer>B<Answer>). Put every word of your "
    "reasoning in \"rationale\" and nothing but that tag in \"answer\"."
)


def _instructions() -> str:
    return COMPARATOR_PREAMBLE + "\n\n" + _ENVIRONMENT_NOTE


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _variable_module(instance: dict) -> str:
    """Written with ascii() rather than repr().

    50 of the 247 question strings carry non-ASCII characters -- en dashes, micro and delta signs,
    superscript two, a curly apostrophe. The emitter loads a variable module with
    `exec(open(path).read(), ns)`, and a bare open() decodes using the process locale, so a runner
    whose locale is not UTF-8 would raise UnicodeDecodeError on a fifth of this benchmark and the
    emitter would report those variables as dropped. ascii() escapes them, the module stays pure
    ASCII, and the string exec() rebuilds is identical."""
    lines = [
        f"instance_id = {ascii(instance['split'] + '_' + str(instance['global_index']))}",
        f"question = {ascii(instance['question'])}",
        f"instructions = {ascii(_instructions())}",
        f"answer_format = {ascii(_ANSWER_FORMAT)}",
    ]
    return "\n".join(lines) + "\n"


def _stage_data(instance: dict, inst_dir: Path) -> None:
    """Put this question's rasters where the emitter will find them.

    The emitter copies `<instance>/data` to `environment/data` and writes `COPY data /workspace/data`
    into the Dockerfile; without that COPY the directory is only build context and the container
    gets nothing, which is a failure no oracle can detect (the oracle answers without opening a
    file). What is written here is a symlink to the shared, revision-pinned download -- the emitter
    copies with symlinks=False and therefore dereferences it into real files, so the work folder
    holds one 16.6 GB copy of the corpus instead of 247 partial ones.
    """
    q = int(instance["question_number"])
    src = asset_dir(q)
    if not src.is_dir():
        raise RuntimeError(f"question{q}: asset directory {src} was not created")
    if not any(src.iterdir()):
        raise RuntimeError(f"question{q}: asset directory {src} is empty")
    data_dir = inst_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    link = data_dir / f"question{q}"
    if link.is_symlink() or link.exists():
        if link.is_symlink():
            link.unlink()
        else:
            return
    os.symlink(src, link, target_is_directory=True)


def generate_instance(index: int, benchmark_root: str | Path) -> Path:
    """Materialize one benchmark instance's slice of a shared benchmark root."""
    root = Path(benchmark_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    instance = load_instance(index, DEFAULT_SPLIT)
    inst_dir = root / "variables" / f"instance_{index}"
    inst_dir.mkdir(parents=True, exist_ok=True)

    module_name = "inputs.py"
    (inst_dir / module_name).write_text(_variable_module(instance), encoding="utf-8")
    variable_configs = [
        {"name": "instance_id", "type": "str", "description": "Stable instance identifier.",
         "var_file": module_name},
        {"name": "question", "type": "str",
         "description": "The Earth-Bench question, its data path and its lettered options, in the "
                        "comparator's own Auto-Planning phrasing.",
         "var_file": module_name},
        {"name": "instructions", "type": "str", "description": "What to produce.",
         "var_file": module_name},
        {"name": "answer_format", "type": "str",
         "description": "The exact shape the scored field must take.", "var_file": module_name},
    ]
    _write_json(inst_dir / "variable_configs.json", variable_configs)
    _write_json(inst_dir / "instance_result.json", instance["instance_result"])
    _write_json(root / "task_signatures" / f"task_signature_instance_{index}.json", TASK_SIGNATURE)

    _stage_data(instance, inst_dir)
    return root


if __name__ == "__main__":
    generate_instance(0, "smoke_test")
