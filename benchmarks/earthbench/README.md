# EarthBench (`earthbench`)

## What it measures

Earth-Bench tests Earth-observation analysis: each multiple-choice question comes with a folder of
satellite rasters or images, and answering it requires computing something from those files (an
index, a trend, a change between dates) or reading the images. Its questions cover three
modalities: spectral data, derived products and RGB imagery.

A made-up illustration of a question: "Using the monthly temperature rasters of region R for 2019,
in which month is the mean value highest? A. March B. July C. August D. October"

## Data

- Questions, options and gold answers: `opendatalab/Earth-Agent` on GitHub
  (https://github.com/opendatalab/Earth-Agent), commit
  `ca1dfaef750654331308a434966d307f1728fd90`; license MIT.
- Raster and image files: the Hugging Face dataset `Sssunset/Earth-Bench`
  (https://huggingface.co/datasets/Sssunset/Earth-Bench), revision
  `49ce6b784c038b63b0817cbfa8211eb053b47e37`; license Apache-2.0 as stated on its card.
- Neither is part of this repository. On first use `dataset_adapter.py` downloads the two key
  files and, per question, that question's files into `$COMPARE_WORK/datasets/earthbench/`. The
  full set is 16.6 GB; a single question ranges from under 1 MB to 1.8 GB.
  You download the data yourself under the licenses above.

## Instances

The build holds 247 instances: the Earth-Agent paper lists 248 questions, and one (question 43) has no
entry in the gold file the official scorer reads. They are ordered by modality (Spectrum 100,
Products 88, RGB 59), so the emitter refuses a prefix of the materialized instances that leaves a
modality out. The paper's row uses 54: a 25% sample drawn by modality has 61 instances, and the
54 of them on which the repository's two gold keys agree are counted.

The instance ids of the paper's row are in `paper_sample.json`; `python -m compare.harness.materialize earthbench --ids benchmarks/earthbench/paper_sample.json` materializes exactly these instances. The prompts of the row are in prompt form v1: emit with `python -m compare.harness.emit_tasks earthbench --prompt-form v1` (the `emit_options` of that file).

The repository ships two gold keys that disagree on 29 of the 247 questions. The scorer's key
(`extracted_tool_calls_GT.json`) is the primary one because it is the key that reproduces the
published numbers; the other (`benchmark/question.json`) is reported alongside. Three gold values
are not option letters, so the highest reachable score on the full set is 244 of 247.

## Metric and scorer

Accuracy of the chosen option. `_official_end_to_end.py` is the benchmark's own scorer
(`evaluate/end_to_end_single.py`, MIT), unmodified; `evaluator.py` calls its answer extractor and
its accuracy function. No judge model is involved for the coding agent: the official pipeline
rewrites free text into `<Answer>X<Answer>` with a model call before scoring, and here the task
asks the agent to write that tag itself.

`aggregate()` divides by the 247 instances of the full set, so that missing answers count as
wrong. For a run over a sample, read `accuracy_official_floating_denominator` or average the
per-instance scores. The strongest constant letter scores 35.2% on the full set
(`generator_summary.json`, `null_solver`).

Replayed on the predictions released in the Earth-Agent repository (GPT-5, Auto-Planning), this
evaluator returns 162/247 = 65.59, the value that versions 1 and 2 of the Earth-Agent paper print
(version 3 prints 66.0 in the same cell).

## Network policy

`web_mode` is `corpus_retrieval`: the files travel with the task, the coding agent reaches its
model endpoint and nothing else, and its web search tool is off.

## Resources a run needs

- Disk: 16.6 GB for the downloaded files, and the same again for the emitted tasks, because each
  task carries a real copy of its question's files.
- The task image installs `numpy`, `scipy`, `pandas`, `tifffile`, `imagecodecs`, `pyproj`,
  `scikit-image`, `opencv-python-headless`, `statsmodels`, `matplotlib`, `Pillow` and the system
  package `libexpat1` (`environment_pip` and `environment_apt` in `generator_summary.json`).
  Rasters are read with `tifffile`.
- No index, database or GPU for the coding agent. The SOTA agent works through 104 domain tools
  served by local tool servers; see its recipe.

## SOTA agent

Earth-Agent, https://github.com/opendatalab/Earth-Agent, commit `ca1dfaef7506`. The recipe is in
`sota_agents/earth_agent/`. The question text given to the coding agent is Earth-Agent's own
Auto-Planning prompt with the data path rewritten to the task's data folder.

## Run

    python -m compare.harness.materialize earthbench --n 3
    python -m compare emit earthbench
    python -m compare run --tasks $COMPARE_WORK/tasks/earthbench --agent codex --model $BACKBONE_MODEL

## Files

| file | content |
|---|---|
| `dataset_adapter.py` | downloads and caches the keys and the files of a question, loads one instance |
| `generator.py` | `generate_instance(index, benchmark_root)`: writes the prompt variables, links the question's files, writes the gold record |
| `evaluator.py` | `evaluate()` for one answer, `aggregate()` for the benchmark score |
| `_official_end_to_end.py` | the upstream scorer of `opendatalab/Earth-Agent`, with an origin header |
| `run_policy.json` | network mode, attempts, instance counts, the paired SOTA agent |
| `benchmark_spec.json` | identity and public resources of the benchmark |
| `generator_summary.json` | build facts, packages of the task image, the no-work floor |
