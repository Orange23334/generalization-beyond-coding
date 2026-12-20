"""Locations used by the comparison system.

Everything that is generated (dataset caches, materialized instances, emitted tasks, jobs, clones
of SOTA agents, their runs, service data) lives under one work root, ``COMPARE_WORK`` (default
``./work``). Everything that is part of the repository is found relative to this file.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BENCHMARKS = REPO / "benchmarks"
SOTA_AGENTS = REPO / "sota_agents"
RESULTS = REPO / "results"

WORK = Path(os.environ.get("COMPARE_WORK", "work")).expanduser().resolve()
DATASETS = WORK / "datasets"
INSTANCES = WORK / "instances"
TASKS = WORK / "tasks"
JOBS = WORK / "jobs"
AGENTS = Path(os.environ.get("COMPARE_AGENTS_DIR", str(WORK / "agents"))).expanduser().resolve()
RUNS = WORK / "runs"
SERVICES = WORK / "services"

BACKBONE_MODEL = os.environ.get("BACKBONE_MODEL", "gpt-5.6-sol")
SMALL_MODEL = os.environ.get("SMALL_MODEL", "gpt-5.6-luna")
DOCKER_BRIDGE_IP = os.environ.get("DOCKER_BRIDGE_IP", "172.17.0.1")


def benchmark_dir(slug: str) -> Path:
    """Folder of one benchmark definition (spec, adapter, generator, evaluator, run policy)."""
    return BENCHMARKS / slug


def agent_recipe_dir(agent_id: str) -> Path:
    """Folder of one SOTA agent recipe."""
    return SOTA_AGENTS / agent_id


def ensure(path: Path) -> Path:
    """Create a work folder on first use and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path
