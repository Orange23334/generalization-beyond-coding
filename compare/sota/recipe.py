"""Load and validate the recipe of a purpose-built (SOTA) agent.

A recipe is the folder ``sota_agents/<id>/``; its machine-readable part is ``recipe.yaml``. The
contract is written down in ``sota_agents/README.md`` and, for the shape of ``recipe.yaml``, in
``schema/recipe.schema.json`` beside this file. This module

  * reads ``recipe.yaml`` (duplicate keys are an error, not a silent overwrite);
  * validates it against the schema with a small validator for the subset of JSON Schema the schema
    uses (the standard library has none; PyYAML is the only dependency);
  * adds the rules a schema cannot express (``semantic_problems``);
  * resolves the keys that may be written per benchmark (``Recipe.setting``, ``Recipe.network``).

Nothing here starts a process or touches the network.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from compare import paths

SCHEMA_PATH = Path(__file__).resolve().parent / "schema" / "recipe.schema.json"

# Keys whose value may be one value for all benchmarks of the recipe, or a mapping benchmark -> value.
PER_BENCHMARK_KEYS = ("sandbox", "sandbox_entry", "run_image", "instance_selection", "patches", "meter_strip_keys")
PER_BENCHMARK_NETWORK_KEYS = ("extra_allow", "deny")
PER_BENCHMARK_BACKBONE_KEYS = ("reasoning_effort",)
# The variables a `backbone.env` value may name (the model endpoint, its key and the model names).
SYSTEM_VARIABLES = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "BACKBONE_MODEL", "SMALL_MODEL", "JUDGE_MODEL")
DEFAULTS = {"instance_selection": "any", "run_image": None, "sandbox_entry": None, "patches": [],
            "meter_strip_keys": None}


def split_host(spec: str) -> tuple[str, int | None]:
    """(host, port) of a network entry: `host:port` pins the entry to one port, a bare `host` has None.

    The same split as `_entry` of compare/metering/egress_proxy.py, which enforces the entries.
    """
    host, _, port = str(spec).rpartition(":")
    if host and port.isdigit():
        return host, int(port)
    return str(spec), None


class RecipeError(Exception):
    """A recipe that cannot be loaded or does not conform; ``problems`` lists every finding."""

    def __init__(self, agent_id: str, problems: list[str]):
        self.agent_id = agent_id
        self.problems = list(problems)
        super().__init__(f"recipe {agent_id}: " + "; ".join(self.problems))


# --------------------------------------------------------------------------------------- YAML
class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that refuses a mapping with a repeated key."""


def _construct_mapping(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark)
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def read_yaml(path: Path):
    with open(path, encoding="utf-8") as fh:
        return yaml.load(fh, Loader=_UniqueKeyLoader)


# --------------------------------------------------------------------------- schema validation
_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "null": lambda v: v is None,
}
_SUPPORTED = {
    "$schema", "$defs", "$ref", "title", "description", "type", "enum", "const", "pattern",
    "minLength", "minItems", "uniqueItems", "items", "required", "properties",
    "additionalProperties", "propertyNames", "minProperties", "oneOf", "anyOf",
}


def _type_name(value) -> str:
    for name, test in _TYPES.items():
        if test(value):
            return name
    return type(value).__name__


def _resolve(schema: dict, root: dict) -> dict:
    while "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/"):
            raise ValueError(f"only local references are supported, not {ref!r}")
        node = root
        for part in ref[2:].split("/"):
            node = node[part]
        rest = {k: v for k, v in schema.items() if k != "$ref"}
        schema = {**node, **rest}
    return schema


def _show(value) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= 70 else text[:67] + "..."


def validate_schema(value, schema: dict, root: dict | None = None, where: str = "") -> list[str]:
    """Problems of ``value`` against ``schema``; an empty list means it conforms.

    Supports the keywords listed in ``_SUPPORTED``; any other keyword in the schema raises, so the
    schema cannot grow a rule that this validator would silently ignore.
    """
    root = schema if root is None else root
    schema = _resolve(schema, root)
    unknown = set(schema) - _SUPPORTED
    if unknown:
        raise ValueError(f"schema keyword(s) not supported by this validator: {sorted(unknown)}")
    at = where or "(recipe)"
    out: list[str] = []

    if "type" in schema:
        allowed = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_TYPES[t](value) for t in allowed):
            return [f"{at}: must be {' or '.join(allowed)}, is {_type_name(value)} {_show(value)}"]
    if "const" in schema and value != schema["const"]:
        out.append(f"{at}: must be {_show(schema['const'])}, is {_show(value)}")
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{at}: must be one of {', '.join(map(str, schema['enum']))}; is {_show(value)}")
    if isinstance(value, str):
        if "pattern" in schema and not re.search(schema["pattern"], value):
            out.append(f"{at}: {_show(value)} does not match {schema['pattern']}")
        if len(value) < schema.get("minLength", 0):
            out.append(f"{at}: must not be empty")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            out.append(f"{at}: needs at least {schema['minItems']} item(s)")
        if schema.get("uniqueItems"):
            seen = []
            for item in value:
                if item in seen:
                    out.append(f"{at}: {_show(item)} is listed twice")
                seen.append(item)
        if "items" in schema:
            for i, item in enumerate(value):
                out += validate_schema(item, schema["items"], root, f"{where}[{i}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                out.append(f"{(where + '.' if where else '') + key}: required key is missing")
        if len(value) < schema.get("minProperties", 0):
            out.append(f"{at}: needs at least {schema['minProperties']} key(s)")
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            here = f"{where}.{key}" if where else str(key)
            if not isinstance(key, str):
                out.append(f"{here}: a key must be a string, is {_type_name(key)}")
                continue
            if "propertyNames" in schema:
                out += validate_schema(key, schema["propertyNames"], root, f"{here} (key)")
            if key in props:
                out += validate_schema(item, props[key], root, here)
            elif extra is False:
                out.append(f"{here}: unknown key")
            elif isinstance(extra, dict):
                out += validate_schema(item, extra, root, here)
    for word in ("oneOf", "anyOf"):
        if word not in schema:
            continue
        results = [validate_schema(value, alt, root, where) for alt in schema[word]]
        passed = sum(1 for r in results if not r)
        if passed == 0:
            # Report the alternative that fits best: one of the value's own type, then fewest problems.
            def rank(pair):
                alt, found = pair
                kinds = _resolve(alt, root).get("type", [])
                kinds = kinds if isinstance(kinds, list) else [kinds]
                return (not any(_TYPES[k](value) for k in kinds), len(found))
            out += min(zip(schema[word], results), key=rank)[1]
        elif word == "oneOf" and passed > 1:
            out.append(f"{at}: fits more than one allowed form")
    return out


def load_schema() -> dict:
    with open(SCHEMA_PATH, encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------------------------ semantic rules
def _per_benchmark(value, benchmarks: list[str]) -> dict:
    """Expand a scalar-or-mapping value to a mapping benchmark -> value (no validation)."""
    if isinstance(value, dict):
        return {b: value.get(b) for b in benchmarks}
    return {b: value for b in benchmarks}


def semantic_problems(data: dict, folder_name: str | None = None) -> list[str]:
    """Rules of the contract that the schema cannot express. Assumes nothing about validity."""
    out: list[str] = []
    if not isinstance(data, dict):
        return out
    benchmarks = data.get("benchmarks") if isinstance(data.get("benchmarks"), list) else []
    benchmarks = [b for b in benchmarks if isinstance(b, str)]
    if folder_name is not None and data.get("id") != folder_name:
        out.append(f"id: is {data.get('id')!r}, the folder is {folder_name!r}")

    def check_mapping(where: str, value):
        if isinstance(value, dict) and set(value) != set(benchmarks):
            out.append(f"{where}: a per-benchmark mapping must have exactly the keys {sorted(benchmarks)}, "
                       f"has {sorted(map(str, value))}")

    for key in PER_BENCHMARK_KEYS:
        check_mapping(key, data.get(key))
    network = data.get("network") if isinstance(data.get("network"), dict) else {}
    for key in PER_BENCHMARK_NETWORK_KEYS:
        check_mapping(f"network.{key}", network.get(key))
    backbone = data.get("backbone") if isinstance(data.get("backbone"), dict) else {}
    for key in PER_BENCHMARK_BACKBONE_KEYS:
        check_mapping(f"backbone.{key}", backbone.get(key))
    for b, hosts in _per_benchmark(network.get("extra_allow"), benchmarks).items():
        if isinstance(hosts, list) and "ALL" in hosts and len(hosts) > 1:
            out.append(f"network.extra_allow ({b}): ALL stands alone; it cannot be combined with host names")
        for spec in hosts if isinstance(hosts, list) else []:
            port = split_host(spec)[1] if isinstance(spec, str) else None
            if port is not None and not 1 <= port <= 65535:
                out.append(f"network.extra_allow ({b}): {spec}: a port is 1 to 65535")
    for b, hosts in _per_benchmark(network.get("deny"), benchmarks).items():
        if isinstance(hosts, list) and "ALL" in hosts:
            out.append(f"network.deny ({b}): ALL is not a host; a closed network is an empty extra_allow")

    entry = data.get("entry") if isinstance(data.get("entry"), dict) else {}
    mounts = data.get("mounts") if isinstance(data.get("mounts"), dict) else None
    sandbox = _per_benchmark(data.get("sandbox"), benchmarks)
    entered = _per_benchmark(data.get("sandbox_entry"), benchmarks)
    selection = _per_benchmark(data.get("instance_selection", "any"), benchmarks)
    image = _per_benchmark(data.get("run_image"), benchmarks)
    any_runner = False
    for b in benchmarks:
        if sandbox[b] == "sidecar":
            if entered[b] is None:
                out.append(f"sandbox_entry: required, because sandbox is sidecar on {b} "
                           "(runner: the runner starts run.sh inside the sidecar; run_sh: run.sh enters it itself)")
            elif entered[b] == "runner":
                any_runner = True
        if image[b] is not None and not (sandbox[b] == "sidecar" and entered[b] == "runner") \
                and isinstance(data.get("run_image"), dict):
            out.append(f"run_image ({b}): only a runner-entered sidecar takes its image from the recipe")
    if "sandbox_entry" in data and "sidecar" not in sandbox.values():
        out.append("sandbox_entry: has no meaning without a sidecar sandbox; remove it")
    if any_runner:
        if mounts is None:
            out.append("mounts: required with sandbox_entry runner (file: the list entry.prepare writes; "
                       "static: entries known without a host-side step)")
        elif "file" in mounts and "prepare" not in entry:
            out.append("mounts.file: needs entry.prepare, the host-side step that writes the file")
    else:
        if mounts is not None:
            out.append("mounts: only a runner-entered sidecar takes its mounts from the recipe; remove it")
        if "run_image" in data and not isinstance(data.get("run_image"), dict):
            out.append("run_image: only a runner-entered sidecar takes its image from the recipe; remove it")
    after = data.get("after_run") if isinstance(data.get("after_run"), list) else []
    if after and "prepare" not in entry:
        out.append("after_run: needs entry.prepare (prepare_stop calls it; remove_host_dir removes what it wrote)")
    if data.get("order_dependent") is True:
        for b in benchmarks:
            if selection[b] in ("any", "one_per_sandbox"):
                out.append(f"instance_selection ({b}): is {selection[b]!r} although order_dependent is true; "
                           "an order-dependent run takes the whole set (all) or its first k instances (prefix)")
    secrets = data.get("secrets") if isinstance(data.get("secrets"), list) else []
    if "OPENAI_API_KEY" not in secrets:
        out.append("secrets: OPENAI_API_KEY is missing (every agent calls the backbone endpoint)")
    env = (data.get("backbone") or {}).get("env") if isinstance(data.get("backbone"), dict) else None
    if isinstance(env, dict):
        values = set(v for v in env.values() if isinstance(v, str))
        for need in ("OPENAI_BASE_URL", "OPENAI_API_KEY"):
            if need not in values:
                out.append(f"backbone.env: no entry is set from {need}")
    return out


def problems(data, folder_name: str | None = None) -> list[str]:
    """Every way ``data`` (a parsed recipe.yaml) departs from the contract."""
    return validate_schema(data, load_schema()) + semantic_problems(data, folder_name)


# ---------------------------------------------------------------------------------- the recipe
class Recipe:
    """A loaded recipe. ``problems`` is empty for a conforming one."""

    def __init__(self, folder: Path, data: dict, found: list[str]):
        self.dir = Path(folder)
        self.data = data if isinstance(data, dict) else {}
        self.problems = found

    # plain accessors -------------------------------------------------------------------------
    @property
    def id(self) -> str:
        return str(self.data.get("id") or self.dir.name)

    @property
    def name(self) -> str:
        return str(self.data.get("name") or self.id)

    @property
    def benchmarks(self) -> list[str]:
        value = self.data.get("benchmarks")
        return [b for b in value if isinstance(b, str)] if isinstance(value, list) else []

    @property
    def upstream(self) -> dict:
        value = self.data.get("upstream")
        return value if isinstance(value, dict) else {}

    @property
    def patches(self) -> list[str]:
        """Every patch file the recipe names, in series order (over all benchmarks when given per benchmark)."""
        value = self.data.get("patches")
        lists = list(value.values()) if isinstance(value, dict) else [value]
        out: list[str] = []
        for names in lists:
            for name in names if isinstance(names, list) else []:
                if isinstance(name, str) and name not in out:
                    out.append(name)
        return out

    @property
    def patches_per_benchmark(self) -> bool:
        """True when the series depends on the benchmark: each benchmark then has its own clone."""
        return isinstance(self.data.get("patches"), dict)

    def patches_for(self, slug: str | None) -> list[str]:
        """The series of one benchmark, in the order it is applied (``patches`` when it is one list)."""
        if slug is None or not self.patches_per_benchmark:
            return self.patches
        value = self.data["patches"].get(slug)
        return [p for p in value if isinstance(p, str)] if isinstance(value, list) else []

    def reasoning_effort(self, slug: str):
        """backbone.reasoning_effort of one benchmark."""
        backbone = self.data.get("backbone") if isinstance(self.data.get("backbone"), dict) else {}
        value = backbone.get("reasoning_effort")
        return value.get(slug) if isinstance(value, dict) else value

    def meter_strip_keys(self, slug: str) -> str | None:
        """The METER_STRIP_KEYS value the recipe declares for a benchmark (comma list), or None."""
        value = self.setting("meter_strip_keys", slug)
        if isinstance(value, list):
            return ",".join(str(k) for k in value)
        return None

    @property
    def patches_included(self) -> bool:
        return self.data.get("patches_included") is True

    @property
    def patches_dir(self) -> Path:
        return self.dir / "patches"

    @property
    def secrets(self) -> list[str]:
        value = self.data.get("secrets")
        return [s for s in value if isinstance(s, str)] if isinstance(value, list) else []

    @property
    def after_run(self) -> list[str]:
        value = self.data.get("after_run")
        return list(value) if isinstance(value, list) else []

    @property
    def order_dependent(self) -> bool:
        return self.data.get("order_dependent") is True

    def script(self, role: str) -> Path | None:
        """Path of entry.prepare, entry.run or entry.score; None when the recipe has none."""
        entry = self.data.get("entry")
        name = entry.get(role) if isinstance(entry, dict) else None
        return self.dir / name if isinstance(name, str) else None

    def lock_file(self) -> Path | None:
        name = self.data.get("lock")
        return self.dir / name if isinstance(name, str) else None

    # per-benchmark settings ------------------------------------------------------------------
    def require_benchmark(self, slug: str) -> None:
        if slug not in self.benchmarks:
            raise RecipeError(self.id, [f"runs {', '.join(self.benchmarks)}; not {slug}"])

    def setting(self, key: str, slug: str):
        """Value of a per-benchmark key (sandbox, sandbox_entry, run_image, instance_selection, patches,
        meter_strip_keys)."""
        if key not in PER_BENCHMARK_KEYS:
            raise KeyError(key)
        value = self.data.get(key, DEFAULTS.get(key))
        if isinstance(value, dict):
            value = value.get(slug, DEFAULTS.get(key))
        return value

    def network(self, slug: str) -> tuple[list[str], list[str]]:
        """(extra_allow, deny) of one benchmark, each a list of host names; extra_allow may be ['ALL']."""
        net = self.data.get("network") if isinstance(self.data.get("network"), dict) else {}
        out = []
        for key in PER_BENCHMARK_NETWORK_KEYS:
            value = net.get(key, [])
            if isinstance(value, dict):
                value = value.get(slug, [])
            out.append([str(h) for h in value] if isinstance(value, list) else [])
        return out[0], out[1]

    def mounts(self) -> dict:
        value = self.data.get("mounts")
        return value if isinstance(value, dict) else {}

    def summary(self) -> dict:
        """The row of this recipe in the table of sota_agents/README.md."""
        modes = []
        for b in self.benchmarks:
            mode = self.setting("sandbox", b)
            if mode == "sidecar":
                mode = f"sidecar ({self.setting('sandbox_entry', b) or 'entry not declared'})"
            modes.append(str(mode))
        services = self.data.get("services") if isinstance(self.data.get("services"), list) else []
        kinds = []
        for s in services:
            kind = s.get("kind") if isinstance(s, dict) else None
            if isinstance(kind, str) and kind not in kinds:
                kinds.append(kind)
        return {
            "id": self.id, "name": self.name, "benchmarks": self.benchmarks,
            "upstream": self.upstream.get("url"), "commit": self.upstream.get("commit"),
            "license": self.upstream.get("license"),
            "sandbox": modes[0] if len(set(modes)) == 1 else dict(zip(self.benchmarks, modes)),
            "services": kinds, "patches": len(self.patches), "patches_included": self.patches_included,
        }


def agents_dir(root: Path | None = None) -> Path:
    return Path(root) if root is not None else paths.SOTA_AGENTS


def list_ids(root: Path | None = None) -> list[str]:
    """Ids of all recipes: the folders under sota_agents/ that hold a recipe.yaml."""
    base = agents_dir(root)
    return sorted(p.parent.name for p in base.glob("*/recipe.yaml"))


def load(agent_id: str, root: Path | None = None, strict: bool = True) -> Recipe:
    """Load ``sota_agents/<agent_id>/recipe.yaml``.

    With ``strict`` a recipe that does not conform raises ``RecipeError``; without it the recipe is
    returned with its ``problems`` (for `check`, `list` and `show`, which report them).
    """
    folder = agents_dir(root) / agent_id
    path = folder / "recipe.yaml"
    if not path.is_file():
        raise RecipeError(agent_id, [f"no recipe.yaml in {folder}"])
    try:
        data = read_yaml(path)
    except yaml.YAMLError as exc:
        raise RecipeError(agent_id, [f"recipe.yaml is not valid YAML: {' '.join(str(exc).split())}"]) from exc
    found = problems(data, folder.name)
    if strict and found:
        raise RecipeError(agent_id, found)
    return Recipe(folder, data, found)
