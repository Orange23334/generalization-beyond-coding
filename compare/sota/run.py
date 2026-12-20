"""Run a purpose-built (SOTA) agent on a benchmark, as its recipe declares.

    python -m compare sota run <agent> <benchmark> --ids <ids.json> [--name <run name>] [--dry-run]

One run is three steps:

  1. prepare    the recipe's host-side step (``entry.prepare``), outside every sandbox;
  2. run        ``compare/metering/probe.sh`` starts the usage meter and the egress proxy of the run
                and executes ``run.sh`` behind them: as a host process (``sandbox: host``), inside
                the egress-control sidecar (``sandbox: sidecar`` entered by the runner), or on the
                host side with the meter and the proxy also listening on the Docker bridge, for a
                run.sh that enters the sidecar itself or builds a jail of its own;
  3. after_run  the recipe's host-side actions after the run, whatever its exit status.

The run folder is ``$COMPARE_WORK/runs/<benchmark>/<run name>/``; it is also probe.sh's folder, so
the agent's records, ``usage.jsonl`` and ``egress.jsonl`` end up side by side. A recipe with
``instance_selection: one_per_sandbox`` gets one such folder per instance id,
``<run name>.<id>``, and the folder ``<run name>/`` holds a link to each.

``--dry-run`` prints every command and every environment variable the runner sets, with
credentials shown as names only, and starts nothing.

Exit status: the exit status of run.sh (through probe.sh), or 2 usage or a recipe that does not
conform | 3 a refusal before anything was started (clone not set up, variable missing, run folder
not usable) | the status of prepare.sh when it fails.
"""
from __future__ import annotations

import argparse
import datetime
import ipaddress
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from compare import paths
from compare.sota import recipe as recipe_mod
from compare.sota import setup as setup_mod

USAGE, REFUSED = 2, 3
# Credential variables of the comparison system. A run receives only those its recipe lists under
# `secrets` (or the caller adds with --secret): a credential a run cannot use is one it should not hold.
CREDENTIAL_VARS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TAVILY_API_KEY", "SERPER_API_KEY",
                   "JINA_API_KEY", "HF_TOKEN")
_CREDENTIAL_POOL = re.compile(r"^(TAVILY|SERPER|JINA)_API_KEY_[0-9]+$")
_SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.I)
_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
# What probe.sh exports to the command (compare/metering/README.md has the table).
PROBE_EXPORTS = ("METER", "OPENAI_BASE_URL (the usage meter)", "OPENAI_BASE_PATH", "HTTPS_PROXY", "HTTP_PROXY",
                 "NO_PROXY", "PROBE_DIR", "SEARCH_ALLOWED_DOMAINS", "HARBOR_FORWARD_SEARCH_CREDS",
                 "TAVILY_KEY_INDEX", "TAVILY_KEY_COUNT")
# The usage meter's request-rewriting switch (compare/metering/usage_meter.py). A recipe run never
# inherits it from the caller: the runner clears it unless the recipe declares `meter_strip_keys`,
# so the endpoint receives every request exactly as the agent sent it.
METER_STRIP = "METER_STRIP_KEYS"
SIDECAR_FORWARDED = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "METER",
                     "SANDBOX_METER_URL", "PROXY_SANDBOX_BIND", "HARBOR_SANDBOX", "PROBE_DIR", "HOME")


class RunError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(message)


# ------------------------------------------------------------------------------------- ids file
def read_ids(path: Path, slug: str) -> list[int]:
    """Instance ids of an ids file, in file order.

    The file is a JSON list of integers, or a JSON object with the list under ``ids``. Ids are the
    0-based instance indices of the benchmark. A sample file whose ``ids`` are in another id space
    says so and carries the indices under ``instance_index``; that list is then used.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RunError(USAGE, f"cannot read the ids file {path}: {exc}") from exc
    if isinstance(data, dict):
        named = data.get("benchmark")
        if isinstance(named, str) and named != slug:
            raise RunError(USAGE, f"the ids file {path} is for the benchmark {named}, not {slug}")
        if "instance_index" in data:
            ids = data["instance_index"]
        elif "ids" in data:
            ids = data["ids"]
            order = data.get("draw_order")
            if isinstance(order, list) and order != ids:
                raise RunError(USAGE, f"the ids file {path} has both `ids` and a different `draw_order`; "
                                      "keep the list that is meant under `ids`")
        elif "draw_order" in data:
            ids = data["draw_order"]
        else:
            raise RunError(USAGE, f"the ids file {path} is an object without `ids`")
    else:
        ids = data
    if not isinstance(ids, list) or not ids:
        raise RunError(USAGE, f"the ids file {path} names no ids")
    out = []
    for item in ids:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise RunError(USAGE, f"the ids file {path} holds {item!r}; ids are non-negative integers "
                                  "(0-based instance indices of the benchmark)")
        out.append(item)
    if len(set(out)) != len(out):
        raise RunError(USAGE, f"the ids file {path} repeats an id")
    return out


# ---------------------------------------------------------------------------------- environment
def is_credential(name: str) -> bool:
    return name in CREDENTIAL_VARS or bool(_CREDENTIAL_POOL.match(name))


def shown(name: str, value: str | None) -> str:
    """A variable as --dry-run and the run record print it: credentials as names only."""
    if value is None:
        return "(not set)"
    if is_credential(name) or (_SECRET_NAME.search(name) and name != METER_STRIP):
        return "(set, value not shown)"
    return re.sub(r"://[^/@\s]+@", "://", value)       # a URL never shows its userinfo


def run_policy(slug: str) -> dict:
    path = paths.benchmark_dir(slug) / "run_policy.json"
    if not path.is_file():
        raise RunError(USAGE, f"benchmarks/{slug}/run_policy.json does not exist")
    return json.loads(path.read_text(encoding="utf-8"))


def bridge_cidr(bridge_ip: str) -> str:
    """The /16 network of the Docker bridge address (172.17.0.1 -> 172.17.0.0/16)."""
    parts = bridge_ip.split(".")
    if len(parts) != 4 or not all(p.isdigit() for p in parts):
        raise RunError(USAGE, f"DOCKER_BRIDGE_IP={bridge_ip} is not an IPv4 address; set PROXY_SANDBOX_CIDR")
    return f"{parts[0]}.{parts[1]}.0.0/16"


class Plan:
    """Everything one run will do, computed without starting anything."""

    def __init__(self, rec, slug: str, ids: list[int], name: str, environ: dict,
                 extra_env: dict | None = None, extra_secrets: list[str] | None = None,
                 agent_dir: Path | None = None):
        rec.require_benchmark(slug)
        if not _RUN_NAME.match(name) or name.endswith(".host"):
            raise RunError(USAGE, f"run name {name!r}: letters, digits, '_', '.', '-' only, starting with a letter "
                                  "or digit, and not ending in .host (probe.sh names containers after it)")
        self.rec, self.slug, self.ids, self.name = rec, slug, list(ids), name
        self.environ = dict(environ)
        self.extra_env = dict(extra_env or {})
        self.policy = run_policy(slug)
        self.mode = rec.setting("sandbox", slug)
        self.entered_by = rec.setting("sandbox_entry", slug) if self.mode == "sidecar" else None
        self.selection = rec.setting("instance_selection", slug) or "any"
        self.extra_allow, self.deny = rec.network(slug)
        self.clone = setup_mod.agent_dir(rec, agent_dir, slug)
        value = self.environ.get("AGENT_VENV")
        self.venv = Path(value).expanduser().absolute() if value else self.clone / ".venv"
        self.secrets = list(dict.fromkeys(rec.secrets + list(extra_secrets or [])))
        self.runs_root = paths.RUNS / slug
        self.probe = paths.REPO / "compare" / "metering" / "probe.sh"
        self.limited = False        # set when --limit cut the ids file
        self.notes: list[str] = []  # things worth saying that do not stop a run
        if self.selection == "one_per_sandbox" and rec.order_dependent:
            raise RunError(USAGE, f"{rec.id}: one sandbox per instance and order_dependent exclude each other")
        self.strip_keys = rec.meter_strip_keys(slug) or None
        self.check_selection()
        self.check_bridge()

    # ---- what the recipe accepts ------------------------------------------------------------
    def whole_set(self) -> list[int] | None:
        """The instance indices of the whole benchmark: 0 .. emit_n-1 of its run policy, else the
        ids of its paper_sample.json; None when neither says."""
        n = self.policy.get("emit_n")
        if isinstance(n, int) and not isinstance(n, bool) and n > 0:
            return list(range(n))
        sample = paths.benchmark_dir(self.slug) / "paper_sample.json"
        if sample.is_file():
            try:
                return sorted(read_ids(sample, self.slug))
            except RunError:
                return None
        return None

    def check_selection(self) -> None:
        """Refuse an id list that the recipe's instance_selection excludes (sota_agents/README.md section 6)."""
        if self.selection == "prefix" and self.ids != list(range(len(self.ids))):
            raise RunError(USAGE, f"{self.rec.id} on {self.slug} takes the first k instances only "
                                  f"(instance_selection: prefix): the ids must be 0, 1, ..., k-1 in this order; "
                                  f"the list starts {self.ids[:5]}")
        if self.selection == "all":
            whole = self.whole_set()
            if whole is None:
                raise RunError(USAGE, f"{self.rec.id} runs the whole instance set of {self.slug} only "
                                      "(instance_selection: all), and the benchmark's run policy does not say its size")
            if sorted(self.ids) != whole:
                raise RunError(USAGE, f"{self.rec.id} runs the whole instance set only (instance_selection: all): "
                                      f"the ids must be 0..{len(whole) - 1} of {self.slug}, the list names "
                                      f"{len(self.ids)} id(s); NOTES.md of the recipe names its own smoke-test switch")

    def enters_itself(self) -> bool:
        """run.sh starts on the host side and enters a sandbox itself (sandbox_entry run_sh, or own)."""
        return self.mode == "own" or (self.mode == "sidecar" and self.entered_by == "run_sh")

    def bridge(self) -> dict | None:
        """For a run.sh that enters a sandbox itself: the address the meter and the proxy also listen
        on (PROXY_SANDBOX_BIND), the network allowed to use them (PROXY_SANDBOX_CIDR) and the bridge
        address run.sh rewrites loopback to (DOCKER_BRIDGE_IP)."""
        if not self.enters_itself():
            return None
        bridge_ip = paths.DOCKER_BRIDGE_IP
        bind = self.environ.get("PROXY_SANDBOX_BIND") or bridge_ip
        return {"bind": bind, "cidr": self.environ.get("PROXY_SANDBOX_CIDR") or bridge_cidr(bind),
                "bridge": bridge_ip}

    def check_bridge(self) -> None:
        """A run.sh that enters a sandbox itself sends the sandbox to $DOCKER_BRIDGE_IP, while probe.sh
        binds the meter and the proxy to $PROXY_SANDBOX_BIND: the two must be one address."""
        b = self.bridge()
        if b is None:
            return
        if b["bind"] != b["bridge"]:
            raise RunError(USAGE, f"PROXY_SANDBOX_BIND={b['bind']} but DOCKER_BRIDGE_IP={b['bridge']}: run.sh of "
                                  f"{self.rec.id} reaches the meter and the proxy at DOCKER_BRIDGE_IP, probe.sh binds "
                                  "them to PROXY_SANDBOX_BIND; set both to the same address (or leave "
                                  "PROXY_SANDBOX_BIND unset)")
        try:
            inside = ipaddress.ip_address(b["bridge"]) in ipaddress.ip_network(b["cidr"], strict=False)
        except ValueError as exc:
            raise RunError(USAGE, f"PROXY_SANDBOX_CIDR={b['cidr']}: {exc}") from exc
        if not inside:
            raise RunError(USAGE, f"PROXY_SANDBOX_CIDR={b['cidr']} does not contain DOCKER_BRIDGE_IP={b['bridge']}: "
                                  "the sandbox's containers could not use the meter and the proxy")

    # ---- folders ---------------------------------------------------------------------------
    @property
    def runs(self) -> list[tuple[str, Path, list[int]]]:
        """(run name, run folder, ids) of every sandbox this plan starts."""
        if self.selection == "one_per_sandbox":
            return [(f"{self.name}.{i}", self.runs_root / f"{self.name}.{i}", [i]) for i in self.ids]
        return [(self.name, self.runs_root / self.name, self.ids)]

    @property
    def index_dir(self) -> Path | None:
        """For one sandbox per instance: the folder that links to the per-instance run folders."""
        return self.runs_root / self.name if self.selection == "one_per_sandbox" else None

    @staticmethod
    def ids_file(out: Path) -> Path:
        return out / "sota_ids.json"

    # ---- environment -----------------------------------------------------------------------
    def withheld(self) -> list[str]:
        """Credential variables of the caller's environment that this run does not receive."""
        return sorted(k for k in self.environ if is_credential(k) and k not in self.secrets
                      and not (_CREDENTIAL_POOL.match(k) and k.rsplit("_", 1)[0] in self.secrets))

    def child_environ(self, extra: dict) -> dict:
        env = {k: v for k, v in self.environ.items() if k not in self.withheld()}
        for key in ("HARBOR_SANDBOX", "HARBOR_MOUNTS", METER_STRIP):
            env.pop(key, None)
        env.update(extra)
        return env

    def settings(self) -> dict:
        """The non-secret settings every script of the recipe gets (see sota_agents/README.md)."""
        out = {
            "COMPARE_REPO": str(paths.REPO),
            "COMPARE_WORK": str(paths.WORK),
            "COMPARE_AGENTS_DIR": str(paths.AGENTS),
            "BACKBONE_MODEL": paths.BACKBONE_MODEL,
            "SMALL_MODEL": paths.SMALL_MODEL,
            "DOCKER_BRIDGE_IP": paths.DOCKER_BRIDGE_IP,
            "AGENT_DIR": str(self.clone),
            "AGENT_VENV": str(self.venv),
        }
        judge = self.environ.get("JUDGE_MODEL") or self.policy.get("judge_model")
        if judge:
            out["JUDGE_MODEL"] = str(judge)
        out.update(self.extra_env)
        return out

    def sandbox_env(self, mounts: list[str] | None) -> dict:
        """The variables that select probe.sh's mode for this recipe."""
        out: dict[str, str] = {}
        deny = [h for h in self.deny if h]
        inherited = [h for h in self.environ.get("PROBE_EXTRA_DENY", "").split(",") if h]
        if deny or inherited:
            out["PROBE_EXTRA_DENY"] = ",".join(dict.fromkeys(inherited + deny))
        if self.strip_keys:
            out[METER_STRIP] = self.strip_keys
        if self.mode == "host":
            return out
        bind = self.environ.get("PROXY_SANDBOX_BIND") or paths.DOCKER_BRIDGE_IP
        out["PROXY_SANDBOX_BIND"] = bind
        out["PROXY_SANDBOX_CIDR"] = self.environ.get("PROXY_SANDBOX_CIDR") or bridge_cidr(bind)
        if self.mode == "sidecar" and self.entered_by == "runner":
            out["HARBOR_SANDBOX"] = "1"
            out["HARBOR_MOUNTS"] = " ".join(mounts) if mounts is not None else \
                "<the entries of the mount list, known after the prepare step>"
            image = self.environ.get("RUN_IMAGE") or self.rec.setting("run_image", self.slug)
            if image:
                out["RUN_IMAGE"] = image
        return out

    # ---- steps -----------------------------------------------------------------------------
    def command_string(self, out: Path) -> str:
        """The command probe.sh executes: the settings as assignments, then run.sh with the contract's arguments.

        The settings are written into the string because the sidecar forwards only the endpoint,
        the proxy and the search key into its container; no credential is ever part of it.
        """
        words = [f"{k}={shlex.quote(v)}" for k, v in self.settings().items() if k != "COMPARE_REPO"]
        words += ["bash", shlex.quote(str(self.rec.script("run"))), "--benchmark", self.slug,
                  "--ids", shlex.quote(str(self.ids_file(out))), "--out", shlex.quote(str(out))]
        return " ".join(words)

    def steps(self, run_name: str, out: Path, mounts: list[str] | None = None) -> list[dict]:
        steps = []
        prepare = self.rec.script("prepare")
        args = ["--benchmark", self.slug, "--ids", str(self.ids_file(out)), "--out", str(out)]
        if prepare is not None:
            steps.append({"step": "prepare", "where": "host, before the metered environment starts",
                          "argv": ["bash", str(prepare), *args], "env": self.settings()})
        if self.mode == "host":
            where = "host process behind the usage meter and the egress proxy"
        elif self.mode == "sidecar" and self.entered_by == "runner":
            where = "inside the egress-control sidecar, started by probe.sh (HARBOR_SANDBOX=1)"
        elif self.mode == "sidecar":
            where = "host side of the metered environment; run.sh enters the sidecar itself (harbor_sandbox.sh)"
        else:
            where = "host side of the metered environment; run.sh builds its own jail per question"
        allow = "ALL" if self.extra_allow == ["ALL"] else ",".join(self.extra_allow)
        steps.append({"step": "run", "where": where,
                      "argv": ["bash", str(self.probe), self.slug, run_name, allow, self.command_string(out)],
                      "env": {**self.settings(), **self.sandbox_env(mounts)}})
        for action in self.rec.after_run:
            if action == "prepare_stop" and prepare is not None:
                steps.append({"step": "after_run: prepare_stop", "where": "host, after run.sh has ended",
                              "argv": ["bash", str(prepare), "--stop", "--out", str(out)], "env": self.settings()})
            elif action == "remove_host_dir":
                steps.append({"step": "after_run: remove_host_dir", "where": "host, after run.sh has ended",
                              "remove": f"{out}.host", "env": {}})
        return steps

    # ---- mounts ----------------------------------------------------------------------------
    def read_mounts(self, out: Path) -> list[str]:
        """The mount entries of a runner-entered sidecar: the static ones, then the file prepare wrote."""
        decl = self.rec.mounts()
        entries: list[str] = []
        table = {"$AGENT_DIR": str(self.clone), "$AGENT_VENV": str(self.venv), "$OUT": str(out),
                 "$RECIPE_DIR": str(self.rec.dir), "$COMPARE_REPO": str(paths.REPO)}
        for raw in decl.get("static", []):
            for var, value in table.items():
                raw = raw.replace(var, value)
            entries.append(raw)
        if "file" in decl:
            path = out / decl["file"]
            if not path.is_file():
                raise RunError(REFUSED, f"{self.rec.id}: the prepare step did not write the mount list {path}")
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    entries.append(line)
        script, ids = str(self.rec.script("run")), str(self.ids_file(out))
        visible = {script: False, ids: False}
        for entry in entries:
            parts = entry.split(":")
            if any(c.isspace() for c in entry) or len(parts) not in (2, 3) or \
                    (len(parts) == 3 and parts[2] not in ("ro", "rw")) or not all(p.startswith("/") for p in parts[:2]):
                raise RunError(REFUSED, f"{self.rec.id}: mount entry {entry!r} is not SRC:DST[:ro] with absolute "
                                        "paths and no white space")
            if not os.path.lexists(parts[0]):
                raise RunError(REFUSED, f"{self.rec.id}: mount source {parts[0]} does not exist (Docker would "
                                        "create it as an empty folder owned by root)")
            for target in visible:
                if target == parts[1] or target.startswith(parts[1].rstrip("/") + "/"):
                    visible[target] = True
        for target, ok in visible.items():
            if not ok:
                raise RunError(REFUSED, f"{self.rec.id}: no mount makes {target} visible inside the sandbox")
        return entries

    # ---- preconditions of a real run -------------------------------------------------------
    def refusals(self, skip_clone_check: bool = False) -> list[str]:
        """Reasons a real run cannot start. --dry-run prints them and goes on."""
        out = []
        if not self.environ.get("OPENAI_BASE_URL"):
            out.append("OPENAI_BASE_URL is not set (the model endpoint; probe.sh puts the usage meter in front of it)")
        if not self.environ.get("OPENAI_API_KEY"):
            out.append("OPENAI_API_KEY is not set")
        if self.mode == "sidecar" and not self.environ.get("SIDECAR_IMAGE"):
            out.append("SIDECAR_IMAGE is not set (the egress-control sidecar image, see compare/metering/README.md)")
        if not self.probe.is_file():
            out.append(f"{self.probe} is missing")
        if not skip_clone_check:
            out += self.clone_refusals()
        if self.rec.order_dependent:
            for _, folder, _ in self.runs:
                if folder.exists() and any(folder.iterdir()):
                    out.append(f"{folder} is not empty; an order-dependent run is never resumed (use a new --name)")
        return out

    def clone_refusals(self) -> list[str]:
        commit = self.rec.upstream.get("commit", "")
        if not self.clone.exists():
            return [f"no clone at {self.clone}; run `python -m compare sota setup {self.rec.id}`"]
        try:
            patches = setup_mod.resolve_patches(self.rec, slug=self.slug)
            state = setup_mod.clone_state(self.clone, commit, patches)
        except setup_mod.SetupError as exc:
            return [f"the clone cannot be verified: {exc} (--skip-clone-check runs without the verification)"]
        if state["state"] == "patched" or (state["state"] == "clean" and not patches):
            return []
        if state["state"] == "dirty" and state.get("reconstructed"):
            # The files the series touches are exactly commit + series; other tracked files were
            # changed (data preparation that overwrites a tracked file does this). Said, not refused.
            self.notes.append(f"tracked files of {self.clone} that the patch series does not touch are modified: "
                              + ", ".join(state.get("outside") or []))
            return []
        detail = {"not_git": "is not a git clone, so it cannot be verified (--skip-clone-check runs without the verification)",
                  "wrong_commit": f"is at {state.get('head')}, not at the pinned commit {commit}",
                  "clean": "is the pinned commit without the patch series",
                  "dirty": "differs from the pinned commit plus the patch series in "
                           + ", ".join((state.get("differing") or []) + (state.get("outside") or []))}
        return [f"the clone {self.clone} {detail.get(state['state'], state['state'])}; "
                f"run `python -m compare sota setup {self.rec.id}`"]


# ------------------------------------------------------------------------------------- printing
def describe(plan: Plan, source: str) -> list[str]:
    rec = plan.rec
    web = plan.policy.get("web_mode")
    hosts = plan.policy.get("tool_hosts") or []
    mode = plan.mode if plan.mode != "sidecar" else f"sidecar, entered by {'the runner' if plan.entered_by == 'runner' else 'run.sh'}"
    allow = "every host (ALL), logged" if plan.extra_allow == ["ALL"] else \
        f"the model endpoint (meter only), {len(hosts)} tool host(s) of the benchmark" + \
        (", and " + ", ".join(plan.extra_allow) if plan.extra_allow else "")
    # probe.sh refuses the recipe's deny list, the caller's PROBE_EXTRA_DENY and, with PROBE_DENY_HUGGINGFACE=1,
    # the two Hugging Face hosts.
    refused = list(dict.fromkeys([h for h in plan.environ.get("PROBE_EXTRA_DENY", "").split(",") if h]
                                 + [h for h in plan.deny if h]
                                 + (["huggingface.co", "hf.co"] if plan.environ.get("PROBE_DENY_HUGGINGFACE") == "1"
                                    else [])))
    series = rec.patches_for(plan.slug)
    lines = [
        f"agent       {rec.id} ({rec.name}), upstream {rec.upstream.get('url')} at {str(rec.upstream.get('commit'))[:12]}"
        + (f" + {len(series)} patch(es) of this benchmark" if rec.patches_per_benchmark else ""),
        f"benchmark   {plan.slug} (web_mode {web})",
        f"instances   {len(plan.ids)} id(s) from {source}; selection {plan.selection}"
        + ("; order-dependent" if rec.order_dependent else ""),
        f"sandbox     {mode}",
        f"network     allowed: {allow}; refused: {', '.join(refused) if refused else 'nothing'}",
        f"clone       {plan.clone}",
        f"environment {plan.venv}",
        f"meter       {METER_STRIP}=" + (f"{plan.strip_keys} (declared by the recipe: the meter removes these request "
                                         "keys before forwarding and logs them as stripped_keys)" if plan.strip_keys else
                                         "(cleared: the meter forwards every request unchanged)"),
    ]
    b = plan.bridge()
    if b is not None:
        lines.append(f"bridge      run.sh sends its sandbox to DOCKER_BRIDGE_IP={b['bridge']}; probe.sh binds the meter "
                     f"and the proxy to PROXY_SANDBOX_BIND={b['bind']} for the network PROXY_SANDBOX_CIDR={b['cidr']}")
    if plan.index_dir is not None:
        lines.append(f"run folders one per instance: {plan.runs_root}/{plan.name}.<id>, linked from {plan.index_dir}")
    else:
        lines.append(f"run folder  {plan.runs[0][1]}")
    return lines


def describe_steps(plan: Plan, run_name: str, out: Path, steps: list[dict]) -> list[str]:
    lines = []
    for n, step in enumerate(steps, 1):
        lines.append(f"step {n}/{len(steps)}  {step['step']}  [{step['where']}]")
        if "remove" in step:
            lines.append(f"  remove the folder {step['remove']} (key files written by the prepare step)")
            continue
        lines.append("  $ " + " ".join(shlex.quote(a) for a in step["argv"]))
        lines.append("  set by the runner:")
        for key, value in step["env"].items():
            lines.append(f"    {key}={shown(key, value)}")
        lines.append("  read from the caller's environment:")
        names = ["OPENAI_BASE_URL"] + plan.secrets + (["SIDECAR_IMAGE"] if plan.mode != "host" else [])
        for key in dict.fromkeys(names):
            lines.append(f"    {key}={shown(key, plan.environ.get(key))}")
        if plan.withheld():
            lines.append("  credential variables withheld (not in the recipe's secrets): " + ", ".join(plan.withheld()))
        lines.append(f"  removed from the environment: HARBOR_SANDBOX, HARBOR_MOUNTS, {METER_STRIP} (set by the runner "
                     "where the recipe needs them)")
        if step["step"] == "run":
            lines.append("  added by probe.sh for the command: " + ", ".join(PROBE_EXPORTS)
                         + (", SANDBOX_PROXY_URL, SANDBOX_METER_URL" if plan.mode != "host" else ""))
            if plan.mode == "sidecar" and plan.entered_by == "runner":
                lines.append("  inside the sidecar container only these variables exist: " + ", ".join(SIDECAR_FORWARDED)
                             + ", the search keys when the benchmark's policy opens the web, and the assignments "
                               "written in the command")
    return lines


# ------------------------------------------------------------------------------------ execution
def _record(out: Path, entry: dict) -> None:
    path = out / "sota_run.json"
    history = []
    if path.is_file():
        try:
            history = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            history = []
    history.append(entry)
    path.write_text(json.dumps(history, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def execute_one(plan: Plan, run_name: str, out: Path, ids: list[int]) -> int:
    """Prepare, run and tidy up one sandbox. Returns the exit status of the run."""
    out.mkdir(parents=True, exist_ok=True)
    plan.ids_file(out).write_text(json.dumps({"benchmark": plan.slug, "ids": ids}) + "\n", encoding="utf-8")
    entry = {"agent": plan.rec.id, "benchmark": plan.slug, "run_name": run_name, "ids": len(ids),
             "upstream_commit": plan.rec.upstream.get("commit"), "sandbox": plan.mode,
             "sandbox_entry": plan.entered_by, "started": _now(), "steps": []}
    status = 0
    prepared = False
    try:
        mounts = None
        for step in plan.steps(run_name, out):
            if not step["step"] == "prepare":
                continue
            print(f"[sota] {run_name}: prepare", flush=True)
            rc = subprocess.run(step["argv"], env=plan.child_environ(step["env"]), check=False).returncode
            entry["steps"].append({"step": "prepare", "argv": step["argv"], "exit": rc})
            prepared = True
            if rc != 0:
                print(f"[sota] {run_name}: the prepare step exited {rc}; nothing was run", file=sys.stderr)
                return rc
        if plan.mode == "sidecar" and plan.entered_by == "runner":
            mounts = plan.read_mounts(out)
        run_step = [s for s in plan.steps(run_name, out, mounts) if s["step"] == "run"][0]
        print(f"[sota] {run_name}: run ({run_step['where']})", flush=True)
        status = subprocess.run(run_step["argv"], env=plan.child_environ(run_step["env"]), check=False).returncode
        entry["steps"].append({"step": "run", "argv": run_step["argv"], "exit": status,
                               "env": {k: shown(k, v) for k, v in run_step["env"].items()}})
        return status
    finally:
        for step in plan.steps(run_name, out):
            if not step["step"].startswith("after_run") or not prepared:
                continue
            if "remove" in step:
                shutil.rmtree(step["remove"], ignore_errors=True)
                entry["steps"].append({"step": step["step"], "removed": step["remove"]})
            else:
                rc = subprocess.run(step["argv"], env=plan.child_environ(step["env"]), check=False).returncode
                entry["steps"].append({"step": step["step"], "argv": step["argv"], "exit": rc})
        entry["ended"], entry["exit"] = _now(), status
        _record(out, entry)


def execute(plan: Plan, keep_going: bool = False) -> int:
    index = plan.index_dir
    if index is not None:
        index.mkdir(parents=True, exist_ok=True)
        plan.ids_file(index).write_text(json.dumps({"benchmark": plan.slug, "ids": plan.ids}) + "\n", encoding="utf-8")
    first_failure = 0
    for run_name, out, ids in plan.runs:
        if index is not None:
            link = index / str(ids[0])
            if not link.is_symlink() and not link.exists():
                os.symlink(os.path.join("..", run_name), link)
        rc = execute_one(plan, run_name, out, ids)
        print(f"[sota] {run_name}: exit {rc}; folder {out}", flush=True)
        if rc != 0 and not first_failure:
            first_failure = rc
            if not keep_going and len(plan.runs) > 1:
                print("[sota] stopping at the first failed instance (--keep-going runs the rest)", file=sys.stderr)
                break
    return first_failure


# ------------------------------------------------------------------------------------------ CLI
def build_parser(prog: str = "python -m compare sota run", probe: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=prog, description=(
        "Run a SOTA agent on the first instance(s) of an ids file, to measure the cost of one instance."
        if probe else "Run a SOTA agent on a benchmark as its recipe declares."))
    ap.add_argument("agent", help="recipe id (a folder under sota_agents/)")
    ap.add_argument("benchmark", help="benchmark slug (a folder under benchmarks/)")
    ap.add_argument("--ids", type=Path, default=None,
                    help="ids file: a JSON list of instance indices, or an object with `ids` "
                         "(default: benchmarks/<benchmark>/paper_sample.json)")
    ap.add_argument("--limit", type=int, default=1 if probe else None,
                    help="run only the first N ids of the file" + (" (default 1)" if probe else ""))
    ap.add_argument("--name", default=None, help="run name; the run folder is $COMPARE_WORK/runs/<benchmark>/<name>")
    ap.add_argument("--env", action="append", default=[], metavar="NAME=VALUE",
                    help="a recipe-specific setting for prepare.sh and run.sh (repeatable); not for credentials")
    ap.add_argument("--secret", action="append", default=[], metavar="NAME",
                    help="forward this credential variable although the recipe does not list it (repeatable)")
    ap.add_argument("--agent-dir", type=Path, default=None, help="the clone (default: $AGENT_DIR, else $COMPARE_AGENTS_DIR/<agent>)")
    ap.add_argument("--skip-clone-check", action="store_true",
                    help="do not verify that the clone is the pinned commit plus the patch series")
    ap.add_argument("--keep-going", action="store_true", help="one sandbox per instance: continue after a failed instance")
    ap.add_argument("--dry-run", action="store_true", help="print every command and variable; start nothing")
    ap.add_argument("--json", action="store_true", help="with --dry-run: print the plan as JSON")
    ap.add_argument("--recipes-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None, probe: bool = False) -> int:
    args = build_parser(probe=probe, prog="python -m compare sota probe" if probe else "python -m compare sota run").parse_args(argv)
    try:
        try:
            rec = recipe_mod.load(args.agent, args.recipes_dir, strict=True)
        except recipe_mod.RecipeError as exc:
            print(f"error: recipe {exc.agent_id} does not conform to the contract (sota_agents/README.md):", file=sys.stderr)
            for problem in exc.problems:
                print(f"  {problem}", file=sys.stderr)
            return USAGE
        extra_env = {}
        for item in args.env:
            key, sep, value = item.partition("=")
            if not sep or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
                raise RunError(USAGE, f"--env {item!r}: write NAME=VALUE")
            if key == METER_STRIP:
                raise RunError(USAGE, f"--env {key}: what the usage meter removes from a request is part of the "
                                      "recipe (meter_strip_keys in recipe.yaml), not a run setting")
            if is_credential(key) or _SECRET_NAME.search(key):
                raise RunError(USAGE, f"--env {key}: credentials are not passed on the command line; export the "
                                      "variable and list it in the recipe's secrets, or use --secret")
            extra_env[key] = value
        source = args.ids or paths.benchmark_dir(args.benchmark) / "paper_sample.json"
        rec.require_benchmark(args.benchmark)
        ids = read_ids(source, args.benchmark)
        limited = args.limit is not None and args.limit < len(ids)
        if args.limit is not None:
            if args.limit < 1:
                raise RunError(USAGE, "--limit must be at least 1")
            ids = ids[:args.limit]
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        name = args.name or f"{'probe_' if probe else ''}{rec.id}_{stamp}"
        plan = Plan(rec, args.benchmark, ids, name, dict(os.environ), extra_env, args.secret, args.agent_dir)
        plan.limited = limited
        if probe and rec.order_dependent:
            raise RunError(REFUSED, f"{rec.id} is order-dependent: the cost of one instance cannot be measured on a "
                                    "prefix; NOTES.md of the recipe names its own smoke-test switch")
        refusals = plan.refusals(args.skip_clone_check)
        if args.dry_run:
            if args.json:
                print(json.dumps({
                    "agent": rec.id, "benchmark": plan.slug, "sandbox": plan.mode, "sandbox_entry": plan.entered_by,
                    "ids": plan.ids, "withheld": plan.withheld(), "would_refuse": refusals,
                    "clone": str(plan.clone), "patches": rec.patches_for(plan.slug),
                    "meter_strip_keys": plan.strip_keys, "bridge": plan.bridge(),
                    "runs": [{"name": n, "folder": str(o), "ids": i,
                              "steps": [{**s, "env": {k: shown(k, v) for k, v in s["env"].items()}}
                                        for s in plan.steps(n, o)]} for n, o, i in plan.runs]}, indent=1))
                return 0
            print("\n".join(describe(plan, str(source))))
            shown_runs = plan.runs[:1]
            for run_name, out, _ in shown_runs:
                print("\n".join(describe_steps(plan, run_name, out, plan.steps(run_name, out))))
            if len(plan.runs) > 1:
                print(f"... and the same three steps for each of the other {len(plan.runs) - 1} instance(s): "
                      + ", ".join(n for n, _, _ in plan.runs[1:6]) + (" ..." if len(plan.runs) > 6 else ""))
            for note in plan.notes:
                print(f"note: {note}")
            if refusals:
                print("a real run would refuse now:")
                for reason in refusals:
                    print(f"  {reason}")
            print("dry run: nothing was started")
            return 0
        if refusals:
            raise RunError(REFUSED, "; ".join(refusals))
        for note in plan.notes:
            print(f"[sota] note: {note}", file=sys.stderr)
        missing = [s for s in plan.secrets if not os.environ.get(s)]
        if missing:
            print(f"[sota] note: not set in this environment: {', '.join(missing)} "
                  "(run.sh refuses where it needs one of them)", file=sys.stderr)
        status = execute(plan, args.keep_going)
        folder = plan.index_dir or plan.runs[0][1]
        print(f"[sota] next: python -m compare sota score {rec.id} {plan.slug} --run {folder}")
        if probe:
            print(f"[sota] cost of the full set from this probe: python3 compare/metering/cost_gate.py "
                  f"--logs {plan.runs[0][1]} --instances {len(ids)} --full-set <N> --model {paths.BACKBONE_MODEL} "
                  f"--benchmark {plan.slug} --system {rec.id}")
        return status
    except RunError as exc:
        print(f"{'refusing' if exc.status == REFUSED else 'error'}: {exc}", file=sys.stderr)
        return exc.status
    except recipe_mod.RecipeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return USAGE
    except KeyboardInterrupt:
        print("[sota] interrupted; the after_run actions of the recipe have run", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
