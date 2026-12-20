"""Offline tests of the generic runner for SOTA agent recipes (compare/sota).

    python3 -m unittest discover -s tests/sota -p "test_*.py" -v      (from the repository root)

No network, no model call, no Docker. The patch-series tests build a tiny git repository in a
temporary folder; they are skipped when git is not installed.

Set SOTA_NONCONFORMING_OUT to a file path to have the list of recipes that do not conform to the
contract written there as Markdown.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.dont_write_bytecode = True

from compare.sota import check as check_mod  # noqa: E402
from compare.sota import recipe as recipe_mod  # noqa: E402
from compare.sota import score as score_mod  # noqa: E402
from compare.sota import setup as setup_mod  # noqa: E402

# A reference validator, when the jsonschema package is installed. The schema uses only keywords that
# Draft 7 and Draft 2020-12 define alike, so an older package that stops at Draft 7 is a valid reference.
try:
    import jsonschema
    REFERENCE = getattr(jsonschema, "Draft202012Validator", None) or getattr(jsonschema, "Draft7Validator", None)
except ImportError:
    REFERENCE = None
HAS_REFERENCE = REFERENCE is not None

GIT = shutil.which("git")
AGENT_IDS = ["agentspex", "ark", "astra", "cacherag", "crit", "datastorm", "earth_agent", "ensi_rag",
             "frontieragent", "gsem", "moca_agent", "rarg", "reloop", "remem", "s1_nexusagent", "searchos",
             "tabfact_dspy"]


def conforming(**changes) -> dict:
    """A minimal recipe that conforms; keyword arguments replace top-level keys (None removes one)."""
    data = {
        "id": "toy", "name": "Toy", "benchmarks": ["scitab"],
        "upstream": {"url": "https://example.org/toy", "commit": "0" * 40, "license": "MIT"},
        "python": "3.12", "lock": "requirements.lock", "patches": [], "patches_included": True,
        "entry": {"run": "run.sh", "score": "score.py"},
        "backbone": {"api": "chat", "env": {"OPENAI_BASE_URL": "OPENAI_BASE_URL", "OPENAI_API_KEY": "OPENAI_API_KEY",
                                            "TOY_MODEL": "BACKBONE_MODEL", "TOY_EFFORT": "=medium"},
                     "reasoning_effort": "medium", "small_model_roles": []},
        "services": [], "secrets": ["OPENAI_API_KEY"], "network": {"extra_allow": [], "deny": []},
        "sandbox": "host", "order_dependent": False, "operating_point": ["the published setting"], "deviations": [],
    }
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    return data


SIDECAR = dict(sandbox="sidecar", sandbox_entry="runner", mounts={"file": "mounts.txt"},
               entry={"prepare": "prepare.sh", "run": "run.sh", "score": "score.py"})


class SchemaTest(unittest.TestCase):
    def test_minimal_recipes_conform(self):
        for data in (conforming(), conforming(**SIDECAR), conforming(sandbox="sidecar", sandbox_entry="run_sh"),
                     conforming(sandbox="own"),
                     conforming(benchmarks=["multihiertt", "financemath"],
                                sandbox={"multihiertt": "sidecar", "financemath": "host"}, sandbox_entry="run_sh",
                                instance_selection={"multihiertt": "any", "financemath": "prefix"},
                                network={"extra_allow": {"multihiertt": [], "financemath": ["ALL"]}, "deny": ["hf.co"]})):
            self.assertEqual(recipe_mod.problems(data, "toy"), [])

    def test_rules_the_schema_cannot_express(self):
        cases = {
            "sandbox_entry: required": conforming(sandbox="sidecar"),
            "mounts: required": conforming(sandbox="sidecar", sandbox_entry="runner"),
            "mounts.file: needs entry.prepare": conforming(sandbox="sidecar", sandbox_entry="runner", mounts={"file": "m.txt"}),
            "sandbox_entry: has no meaning": conforming(sandbox_entry="runner"),
            "per-benchmark mapping": conforming(sandbox={"other": "host"}),
            "ALL stands alone": conforming(network={"extra_allow": ["ALL", "example.org"], "deny": []}),
            "order_dependent is true": conforming(order_dependent=True),
            "one_per_sandbox": conforming(order_dependent=True, instance_selection="one_per_sandbox"),
            "after_run: needs entry.prepare": conforming(after_run=["prepare_stop"]),
            "OPENAI_API_KEY is missing": conforming(secrets=[]),
            "the folder is": conforming(id="other"),
        }
        for needle, data in cases.items():
            found = recipe_mod.problems(data, "toy")
            self.assertTrue(any(needle in p for p in found), f"{needle!r} not reported in {found}")
        self.assertEqual(recipe_mod.problems(conforming(order_dependent=True, instance_selection="all"), "toy"), [])

    def test_per_benchmark_series_effort_strip_keys_and_ports(self):
        two = dict(benchmarks=["multihiertt", "financemath"],
                   patches={"multihiertt": ["0001-a.patch", "0002-b.patch"], "financemath": ["0001-a.patch"]},
                   backbone={"api": "chat", "env": {"U": "OPENAI_BASE_URL", "K": "OPENAI_API_KEY"},
                             "reasoning_effort": {"multihiertt": "medium", "financemath": "endpoint_default"},
                             "small_model_roles": []},
                   meter_strip_keys={"multihiertt": [], "financemath": ["parallel_tool_calls"]},
                   network={"extra_allow": ["127.0.0.2:18900", "example.org"], "deny": []})
        data = conforming(**two)
        self.assertEqual(recipe_mod.problems(data, "toy"), [])
        rec = recipe_mod.Recipe(Path("toy"), data, [])
        self.assertTrue(rec.patches_per_benchmark)
        self.assertEqual(rec.patches, ["0001-a.patch", "0002-b.patch"])
        self.assertEqual(rec.patches_for("financemath"), ["0001-a.patch"])
        self.assertEqual(rec.reasoning_effort("financemath"), "endpoint_default")
        self.assertEqual(rec.meter_strip_keys("financemath"), "parallel_tool_calls")
        self.assertFalse(rec.meter_strip_keys("multihiertt"))
        self.assertEqual(recipe_mod.split_host("127.0.0.2:18900"), ("127.0.0.2", 18900))
        self.assertEqual(recipe_mod.split_host("example.org"), ("example.org", None))
        bad = {
            "per-benchmark mapping": conforming(**{**two, "patches": {"multihiertt": []}}),
            "a port is 1 to 65535": conforming(network={"extra_allow": ["127.0.0.2:0"], "deny": []}),
            "backbone.reasoning_effort": conforming(**{**two, "backbone": {**two["backbone"], "reasoning_effort": {"x": "medium"}}}),
        }
        for needle, item in bad.items():
            found = recipe_mod.problems(item, "toy")
            self.assertTrue(any(needle in p for p in found), f"{needle!r} not reported in {found}")
        self.assertTrue(recipe_mod.validate_schema(conforming(network={"extra_allow": ["a:b"], "deny": []}),
                                                   recipe_mod.load_schema()))
        self.assertTrue(recipe_mod.validate_schema(conforming(meter_strip_keys=["has space"]), recipe_mod.load_schema()))

    def test_schema_violations_are_reported(self):
        cases = {
            "unknown key": conforming(colour="blue"),
            "required key is missing": conforming(deviations=None),
            "does not match": conforming(upstream={"url": "https://example.org/x", "commit": "abc", "license": "MIT"}),
            "must be one of": conforming(sandbox="vm"),
            "backbone.env.TOY": conforming(backbone={"api": "chat", "env": {"OPENAI_BASE_URL": "OPENAI_BASE_URL",
                                           "OPENAI_API_KEY": "OPENAI_API_KEY", "TOY": "medium (fixed by run.sh)"},
                                           "reasoning_effort": "medium", "small_model_roles": []}),
            "listed twice": conforming(secrets=["OPENAI_API_KEY", "OPENAI_API_KEY"]),
        }
        for needle, data in cases.items():
            found = recipe_mod.validate_schema(data, recipe_mod.load_schema())
            self.assertTrue(any(needle in p for p in found), f"{needle!r} not reported in {found}")

    def test_duplicate_yaml_key_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "toy"
            folder.mkdir()
            (folder / "recipe.yaml").write_text("id: toy\nid: toy\n", encoding="utf-8")
            with self.assertRaises(recipe_mod.RecipeError) as caught:
                recipe_mod.load("toy", Path(tmp))
            self.assertIn("duplicate key", str(caught.exception))

    @unittest.skipUnless(HAS_REFERENCE, "jsonschema is not installed")
    def test_validator_agrees_with_the_reference_implementation(self):
        schema = recipe_mod.load_schema()
        reference = REFERENCE(schema)
        samples = [conforming(), conforming(**SIDECAR), conforming(colour="blue"), conforming(sandbox="vm"),
                   conforming(deviations=None), conforming(secrets=["lower"]), conforming(patches=["x.patch"]),
                   conforming(network={"extra_allow": {"scitab": ["ALL"]}, "deny": []}),
                   conforming(operating_point={"regime": "x"}), conforming(operating_point=[]),
                   conforming(network={"extra_allow": ["127.0.0.2:18900"], "deny": []}),
                   conforming(meter_strip_keys=["temperature"]), conforming(patches={"scitab": ["0001-a.patch"]})]
        for agent in AGENT_IDS:
            samples.append(recipe_mod.read_yaml(REPO / "sota_agents" / agent / "recipe.yaml"))
        for data in samples:
            self.assertEqual(not recipe_mod.validate_schema(data, schema), reference.is_valid(data),
                             f"the two validators disagree on {data.get('id')}: {recipe_mod.validate_schema(data, schema)}")


class AllRecipesTest(unittest.TestCase):
    """The 17 recipes of the paper against the contract."""

    def test_the_seventeen_recipes_are_present_and_readable(self):
        self.assertEqual(recipe_mod.list_ids(), AGENT_IDS)
        slugs = set()
        for agent in AGENT_IDS:
            rec = recipe_mod.load(agent, strict=False)
            self.assertEqual(rec.id, agent)
            slugs.update(rec.benchmarks)
        self.assertEqual(len(slugs), 20, "the 17 recipes cover the 20 benchmarks of the paper")

    def test_list_what_does_not_conform(self):
        """Print the findings of the static check for every recipe (and write them to
        SOTA_NONCONFORMING_OUT); fail on shell, Python, benchmark, patch and argument errors."""
        report = {}
        for agent in AGENT_IDS:
            result = check_mod.check_recipe(agent)
            if result["errors"]:
                report[agent] = result["errors"]
        lines = ["# Recipes that do not conform to the contract (generated by tests/sota/test_sota.py)", ""]
        for agent in AGENT_IDS:
            lines.append(f"## {agent}: " + ("conforms" if agent not in report else f"{len(report[agent])} finding(s)"))
            lines += [f"- {item}" for item in report.get(agent, [])] + [""]
        text = "\n".join(lines)
        print("\n" + text)
        target = os.environ.get("SOTA_NONCONFORMING_OUT")
        if target:
            Path(target).write_text(text, encoding="utf-8")
        # What must already hold for every recipe, conforming or not:
        for agent in AGENT_IDS:
            result = check_mod.check_recipe(agent)
            for item in result["errors"]:
                self.assertFalse(item.startswith(("shell:", "python:", "benchmarks:", "patches:", "arguments:")),
                                 f"{agent}: {item}")

    def test_parts_setup_reads_conform_everywhere(self):
        for agent in AGENT_IDS:
            rec = setup_mod.load_for_setup(agent)
            self.assertRegex(rec.upstream["commit"], r"^[0-9a-f]{40}$")
            if rec.patches_included:
                self.assertEqual(len(setup_mod.resolve_patches(rec)), len(rec.patches))


def _git(cwd, *args):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test",
           "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test"}
    return subprocess.run([GIT, *args], cwd=cwd, env=env, capture_output=True, text=True, check=True).stdout.strip()


PATCH_1 = """A prose preamble, as the patch files of the recipes have one.

diff --git a/agent.py b/agent.py
--- a/agent.py
+++ b/agent.py
@@ -1,3 +1,3 @@
 def model():
-    return "old-model"
+    return "new-model"
 # end
"""
PATCH_2 = """--- a/agent.py
+++ b/agent.py
@@ -1,3 +1,4 @@
 def model():
     return "new-model"
+EFFORT = "medium"
 # end
diff --git a/extra.py b/extra.py
new file mode 100644
--- /dev/null
+++ b/extra.py
@@ -0,0 +1 @@
+VALUE = 1
"""


@unittest.skipUnless(GIT, "git is not installed")
class PatchSeriesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sota_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.clone = self.tmp / "agents" / "toy"
        self.clone.mkdir(parents=True)
        (self.clone / "agent.py").write_text('def model():\n    return "old-model"\n# end\n', encoding="utf-8")
        (self.clone / "other.py").write_text("X = 1\n", encoding="utf-8")
        _git(self.clone, "init", "-q")
        _git(self.clone, "add", "agent.py", "other.py")
        _git(self.clone, "commit", "-q", "-m", "upstream")
        self.commit = _git(self.clone, "rev-parse", "HEAD")
        self.recipes = self.tmp / "recipes"
        folder = self.recipes / "toy"
        (folder / "patches").mkdir(parents=True)
        (folder / "patches" / "0001-model.patch").write_text(PATCH_1, encoding="utf-8")
        (folder / "patches" / "0002-effort-and-new-file.patch").write_text(PATCH_2, encoding="utf-8")
        data = conforming(patches=["0001-model.patch", "0002-effort-and-new-file.patch"],
                          upstream={"url": "https://example.org/toy", "commit": self.commit, "license": "MIT"})
        (folder / "recipe.yaml").write_text(json.dumps(data), encoding="utf-8")     # JSON is YAML
        (folder / "requirements.lock").write_text("", encoding="utf-8")
        self.rec = recipe_mod.load("toy", self.recipes)
        self.patches = setup_mod.resolve_patches(self.rec)

    def test_series_paths(self):
        touched, created = setup_mod.series_paths(self.patches)
        self.assertEqual(touched, ["agent.py", "extra.py"])
        self.assertEqual(created, {"extra.py"})

    def test_check_only_changes_nothing_and_deletes_its_export(self):
        scratch = self.tmp / "scratch"
        scratch.mkdir()
        result = setup_mod.check_only(self.rec, self.patches, self.clone, scratch)
        self.assertTrue(result["ok"], result)
        self.assertEqual((result["applied"], result["files_touched"], result["files_created"]), (2, 2, 1))
        self.assertEqual(list(scratch.iterdir()), [], "the temporary export is deleted")
        self.assertEqual(setup_mod.clone_state(self.clone, self.commit, self.patches)["state"], "clean")
        self.assertFalse((self.clone / "extra.py").exists())

    def test_check_only_on_an_exported_tree(self):
        export = self.tmp / "export"
        export.mkdir()
        shutil.copy(self.clone / "agent.py", export / "agent.py")
        result = setup_mod.check_only(self.rec, self.patches, export)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["source"], "exported tree")
        self.assertIn("old-model", (export / "agent.py").read_text(encoding="utf-8"), "the source is not changed")

    def test_a_patch_that_does_not_apply_is_named(self):
        (self.rec.patches_dir / "0002-effort-and-new-file.patch").write_text(
            PATCH_2.replace('    return "new-model"', '    return "another-model"'), encoding="utf-8")
        result = setup_mod.check_only(self.rec, self.patches, self.clone)
        self.assertFalse(result["ok"])
        self.assertEqual(result["applied"], 1)
        self.assertIn("0002-effort-and-new-file.patch", result["message"])

    def test_setup_applies_verifies_and_is_idempotent(self):
        self.assertEqual(setup_mod.setup(self.rec, self.clone, self.patches), 0)
        self.assertIn('EFFORT = "medium"', (self.clone / "agent.py").read_text(encoding="utf-8"))
        self.assertTrue((self.clone / "extra.py").is_file())
        self.assertEqual(setup_mod.clone_state(self.clone, self.commit, self.patches)["state"], "patched")
        self.assertEqual(setup_mod.setup(self.rec, self.clone, self.patches), 0, "a second call finds it set up")
        self.assertFalse((self.clone / ".venv").exists(), "the environment is printed, not created")

    def test_reconstruction_catches_an_edit_of_a_patched_file(self):
        setup_mod.setup(self.rec, self.clone, self.patches)
        with open(self.clone / "agent.py", "a", encoding="utf-8") as fh:
            fh.write("# edited after the series\n")
        state = setup_mod.clone_state(self.clone, self.commit, self.patches)
        self.assertEqual((state["state"], state["differing"]), ("dirty", ["agent.py"]))
        with self.assertRaises(setup_mod.SetupError) as caught:
            setup_mod.setup(self.rec, self.clone, self.patches)
        self.assertEqual(caught.exception.status, setup_mod.REFUSED)

    def test_dirty_clone_is_refused_and_left_alone(self):
        (self.clone / "other.py").write_text("X = 2\n", encoding="utf-8")
        state = setup_mod.clone_state(self.clone, self.commit, self.patches)
        self.assertEqual((state["state"], state["outside"]), ("dirty", ["other.py"]))
        with self.assertRaises(setup_mod.SetupError) as caught:
            setup_mod.setup(self.rec, self.clone, self.patches)
        self.assertEqual(caught.exception.status, setup_mod.REFUSED)
        self.assertIn("old-model", (self.clone / "agent.py").read_text(encoding="utf-8"), "nothing was applied")

    def test_wrong_commit_is_refused(self):
        (self.clone / "other.py").write_text("X = 3\n", encoding="utf-8")
        _git(self.clone, "commit", "-q", "-am", "moved on")
        self.assertEqual(setup_mod.clone_state(self.clone, self.commit, self.patches)["state"], "wrong_commit")
        with self.assertRaises(setup_mod.SetupError) as caught:
            setup_mod.setup(self.rec, self.clone, self.patches)
        self.assertEqual(caught.exception.status, setup_mod.REFUSED)
        self.assertTrue(setup_mod.check_only(self.rec, self.patches, self.clone)["ok"],
                        "check-only still works: the clone contains the pinned commit")

    def test_untracked_files_do_not_make_a_clone_dirty(self):
        (self.clone / "data").mkdir()
        (self.clone / "data" / "big.bin").write_bytes(b"\0" * 10)
        self.assertEqual(setup_mod.clone_state(self.clone, self.commit, self.patches)["state"], "clean")

    def test_missing_patch_files(self):
        (self.rec.patches_dir / "0001-model.patch").unlink()
        with self.assertRaises(setup_mod.SetupError) as caught:
            setup_mod.resolve_patches(self.rec)
        self.assertEqual(caught.exception.status, setup_mod.NO_PATCH)
        self.rec.data["patches_included"] = False
        with self.assertRaises(setup_mod.SetupError) as caught:
            setup_mod.resolve_patches(self.rec)
        self.assertIn("not distributed", str(caught.exception))

    def test_one_clone_per_benchmark_when_the_series_depends_on_it(self):
        folder = self.recipes / "toy"
        data = conforming(benchmarks=["multihiertt", "financemath"],
                          patches={"multihiertt": ["0001-model.patch", "0002-effort-and-new-file.patch"],
                                   "financemath": ["0001-model.patch"]},
                          upstream={"url": "https://example.org/toy", "commit": self.commit, "license": "MIT"})
        (folder / "recipe.yaml").write_text(json.dumps(data), encoding="utf-8")
        rec = recipe_mod.load("toy", self.recipes)
        self.assertEqual([p.name for p in setup_mod.resolve_patches(rec, slug="financemath")], ["0001-model.patch"])
        self.assertEqual(len(setup_mod.resolve_patches(rec)), 2, "without a benchmark: every file the recipe names")
        env = {k: v for k, v in os.environ.items() if k != "AGENT_DIR"}
        old = dict(os.environ)
        try:
            os.environ.clear()
            os.environ.update(env)
            self.assertTrue(str(setup_mod.agent_dir(rec, None, "financemath")).endswith("/toy.financemath"))
            self.assertTrue(str(setup_mod.agent_dir(self.rec, None, "scitab")).endswith("/toy"),
                            "one series: one clone, whatever the benchmark")
        finally:
            os.environ.clear()
            os.environ.update(old)
        for slug, n in (("multihiertt", 2), ("financemath", 1)):
            result = setup_mod.check_only(rec, setup_mod.resolve_patches(rec, slug=slug), self.clone)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["patches"], n)
        clone = self.tmp / "agents" / "toy.financemath"
        shutil.copytree(self.clone, clone)
        series = setup_mod.resolve_patches(rec, slug="financemath")
        self.assertEqual(setup_mod.setup(rec, clone, series), 0)
        self.assertEqual(setup_mod.clone_state(clone, self.commit, series)["state"], "patched")
        self.assertEqual(setup_mod.clone_state(clone, self.commit, setup_mod.resolve_patches(rec, slug="multihiertt"))["state"],
                         "dirty", "the financemath clone is not the multihiertt series")
        self.assertFalse((clone / "extra.py").exists())

    def test_content_filters_of_a_clone_never_run(self):
        """A clone with a content filter configured (Git LFS is one) must be read without running it.

        A filter can download objects and write into the clone's .git folder. The filter here would
        leave a marker file; exporting, checking and classifying the clone must not create it.
        """
        marker = self.tmp / "filter_ran"
        script = self.tmp / "filter.sh"
        script.write_text(f"#!/bin/sh\ntouch {marker}\ncat\n", encoding="utf-8")
        script.chmod(0o755)
        (self.clone / ".gitattributes").write_text("agent.py filter=lfs\n", encoding="utf-8")
        _git(self.clone, "config", "filter.lfs.smudge", str(script))
        _git(self.clone, "config", "filter.lfs.process", str(script))
        _git(self.clone, "config", "filter.lfs.required", "true")
        config_before = (self.clone / ".git" / "config").read_bytes()
        marker.unlink(missing_ok=True)       # `git config` itself runs no filter; start from a clean slate
        self.assertTrue(setup_mod.check_only(self.rec, self.patches, self.clone)["ok"])
        self.assertEqual(setup_mod.clone_state(self.clone, self.commit, self.patches)["state"], "clean")
        setup_mod.reconstruct(self.clone, self.commit, self.patches)
        self.assertFalse(marker.exists(), "a content filter of the clone was run")
        self.assertEqual((self.clone / ".git" / "config").read_bytes(), config_before)


class RunnerDryRunTest(unittest.TestCase):
    """`run --dry-run` on synthetic recipes of every sandbox mode. Nothing is started."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sota_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.recipes = self.tmp / "recipes"
        self.fake_key = "sk-" + "x" * 24
        self.ids = self.tmp / "ids.json"
        self.ids.write_text(json.dumps({"ids": [3, 1, 2]}), encoding="utf-8")

    def recipe(self, **changes):
        folder = self.recipes / "toy"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "recipe.yaml").write_text(json.dumps(conforming(**changes)), encoding="utf-8")
        for name in ("run.sh", "prepare.sh"):
            (folder / name).write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

    def cli(self, *argv, extra_env=None):
        env = {k: v for k, v in os.environ.items()
               if not k.endswith(("_API_KEY", "_TOKEN")) and k not in ("AGENT_DIR", "AGENT_VENV", "RUN_IMAGE", "JUDGE_MODEL")}
        env.update({"COMPARE_WORK": str(self.tmp / "work"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(REPO),
                    "OPENAI_BASE_URL": "http://user:" + self.fake_key + "@127.0.0.1:9/v1", "OPENAI_API_KEY": self.fake_key,
                    "TAVILY_API_KEY": self.fake_key, "SIDECAR_IMAGE": "sidecar:test"})
        env.update(extra_env or {})
        return subprocess.run([sys.executable, "-m", "compare.sota", *argv, "--recipes-dir", str(self.recipes)],
                              cwd=REPO, env=env, capture_output=True, text=True, check=False)

    def plan(self, *argv, **kw):
        done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run", "--json", "--name", "t1", *argv, **kw)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn(self.fake_key, done.stdout + done.stderr, "a credential was printed")
        return json.loads(done.stdout)

    def step(self, plan, name, run=0):
        return [s for s in plan["runs"][run]["steps"] if s["step"] == name][0]

    def test_host_mode(self):
        self.recipe()
        plan = self.plan()
        self.assertEqual([s["step"] for s in plan["runs"][0]["steps"]], ["run"])
        run = self.step(plan, "run")
        self.assertEqual(run["argv"][1:5], [str(REPO / "compare/metering/probe.sh"), "scitab", "t1", ""])
        command = run["argv"][5]
        self.assertIn("--benchmark scitab --ids", command)
        self.assertIn(f"--out {self.tmp}/work/runs/scitab/t1", command)
        self.assertIn("AGENT_DIR=", command)
        self.assertIn("BACKBONE_MODEL=", command)
        for name in ("HARBOR_SANDBOX", "HARBOR_MOUNTS", "PROXY_SANDBOX_BIND"):
            self.assertNotIn(name, run["env"])
        self.assertEqual(plan["withheld"], ["TAVILY_API_KEY"], "a credential the recipe does not list is withheld")
        self.assertEqual(plan["ids"], [3, 1, 2], "ids keep the order of the file")
        self.assertFalse((self.tmp / "work").exists(), "a dry run writes nothing")

    def test_sidecar_entered_by_the_runner(self):
        self.recipe(**SIDECAR, run_image="toy-image:1", after_run=["prepare_stop", "remove_host_dir"],
                    network={"extra_allow": ["127.0.0.2"], "deny": ["huggingface.co"]})
        plan = self.plan()
        self.assertEqual([s["step"] for s in plan["runs"][0]["steps"]],
                         ["prepare", "run", "after_run: prepare_stop", "after_run: remove_host_dir"])
        prepare, run = self.step(plan, "prepare"), self.step(plan, "run")
        self.assertEqual(prepare["argv"][2:4], ["--benchmark", "scitab"])
        self.assertEqual(run["env"]["HARBOR_SANDBOX"], "1")
        self.assertEqual(run["env"]["RUN_IMAGE"], "toy-image:1")
        self.assertEqual(run["env"]["PROXY_SANDBOX_CIDR"], "172.17.0.0/16")
        self.assertEqual(run["env"]["PROBE_EXTRA_DENY"], "huggingface.co")
        self.assertEqual(run["argv"][4], "127.0.0.2")
        self.assertEqual(self.step(plan, "after_run: prepare_stop")["argv"][2:], ["--stop", "--out", f"{self.tmp}/work/runs/scitab/t1"])
        self.assertTrue(self.step(plan, "after_run: remove_host_dir")["remove"].endswith("/t1.host"))

    def test_run_sh_enters_the_sidecar_and_own_jail(self):
        for changes in (dict(sandbox="sidecar", sandbox_entry="run_sh"), dict(sandbox="own")):
            self.recipe(**changes)
            run = self.step(self.plan(), "run")
            self.assertNotIn("HARBOR_SANDBOX", run["env"])
            self.assertEqual(run["env"]["PROXY_SANDBOX_BIND"], "172.17.0.1")

    def test_one_sandbox_per_instance(self):
        self.recipe(**SIDECAR, instance_selection="one_per_sandbox")
        plan = self.plan()
        self.assertEqual([r["name"] for r in plan["runs"]], ["t1.3", "t1.1", "t1.2"])
        self.assertEqual([r["ids"] for r in plan["runs"]], [[3], [1], [2]])
        self.assertIn("/runs/scitab/t1.1/sota_ids.json", self.step(plan, "run", 1)["argv"][5])

    def test_open_network_and_settings(self):
        self.recipe(network={"extra_allow": ["ALL"], "deny": []}, secrets=["OPENAI_API_KEY", "TAVILY_API_KEY"])
        plan = self.plan("--env", "TOY_RESUME=1")
        run = self.step(plan, "run")
        self.assertEqual(run["argv"][4], "ALL")
        self.assertIn("TOY_RESUME=1", run["argv"][5])
        self.assertEqual(plan["withheld"], [])

    def test_text_output_shows_names_not_values(self):
        self.recipe(**SIDECAR)
        done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run", "--name", "t1")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn(self.fake_key, done.stdout + done.stderr)
        self.assertIn("OPENAI_API_KEY=(set, value not shown)", done.stdout)
        self.assertIn("OPENAI_BASE_URL=http://127.0.0.1:9/v1", done.stdout, "a URL is shown without its userinfo")
        self.assertIn("dry run: nothing was started", done.stdout)
        self.assertIn("a real run would refuse now", done.stdout, "there is no clone in this test")

    def test_refusals(self):
        self.recipe()
        done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--name", "t1")
        self.assertEqual(done.returncode, 3, done.stderr)
        self.assertIn("no clone at", done.stderr)
        done = self.cli("run", "toy", "stark", "--ids", str(self.ids), "--dry-run")
        self.assertEqual(done.returncode, 2)
        done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run", "--env", "MY_API_KEY=abc")
        self.assertEqual(done.returncode, 2)
        self.assertIn("credentials are not passed on the command line", done.stderr)
        done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run", "--name", "a/b")
        self.assertEqual(done.returncode, 2)
        self.recipe(sandbox="sidecar")
        done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run")
        self.assertEqual(done.returncode, 2)
        self.assertIn("does not conform", done.stderr)

    def test_meter_strip_keys_are_cleared_unless_declared(self):
        self.recipe()
        plan = self.plan(extra_env={"METER_STRIP_KEYS": "reasoning_effort"})
        self.assertIsNone(plan["meter_strip_keys"])
        for step in plan["runs"][0]["steps"]:
            self.assertNotIn("METER_STRIP_KEYS", step["env"])
        done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run", "--name", "t1",
                        extra_env={"METER_STRIP_KEYS": "reasoning_effort"})
        self.assertIn("METER_STRIP_KEYS=(cleared", done.stdout)
        self.recipe(meter_strip_keys=["parallel_tool_calls", "temperature"])
        plan = self.plan(extra_env={"METER_STRIP_KEYS": "reasoning_effort"})
        self.assertEqual(plan["meter_strip_keys"], "parallel_tool_calls,temperature")
        self.assertEqual(self.step(plan, "run")["env"]["METER_STRIP_KEYS"], "parallel_tool_calls,temperature")
        done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run", "--env", "METER_STRIP_KEYS=x")
        self.assertEqual(done.returncode, 2)
        self.assertIn("meter_strip_keys", done.stderr)

    def test_allow_entry_with_a_port(self):
        self.recipe(network={"extra_allow": ["127.0.0.2:18900", "example.org"], "deny": []})
        self.assertEqual(self.step(self.plan(), "run")["argv"][4], "127.0.0.2:18900,example.org")

    def test_instance_selection_is_enforced_in_the_dry_run(self):
        self.recipe(instance_selection="prefix")
        done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run")
        self.assertEqual(done.returncode, 2)
        self.assertIn("instance_selection: prefix", done.stderr)
        self.ids.write_text("[0, 1]", encoding="utf-8")
        self.assertEqual(self.plan()["ids"], [0, 1])
        self.ids.write_text("[1, 0]", encoding="utf-8")
        self.assertEqual(self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run").returncode, 2)
        self.recipe(instance_selection="all")
        done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run")
        self.assertEqual(done.returncode, 2)
        self.assertIn("whole instance set", done.stderr)
        n = json.loads((REPO / "benchmarks" / "scitab" / "run_policy.json").read_text())["emit_n"]
        self.ids.write_text(json.dumps(list(range(n))[::-1]), encoding="utf-8")
        self.assertEqual(len(self.plan()["ids"]), n)
        self.assertEqual(self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run", "--limit", "3").returncode, 2)

    def test_bind_and_bridge_of_a_run_sh_that_enters_the_sandbox(self):
        for changes in (dict(sandbox="sidecar", sandbox_entry="run_sh"), dict(sandbox="own")):
            self.recipe(**changes)
            plan = self.plan()
            self.assertEqual(plan["bridge"], {"bind": "172.17.0.1", "cidr": "172.17.0.0/16", "bridge": "172.17.0.1"})
            done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run", "--name", "t1")
            self.assertIn("PROXY_SANDBOX_BIND=172.17.0.1", done.stdout)
            self.assertIn("DOCKER_BRIDGE_IP=172.17.0.1", done.stdout)
            for env in ({"PROXY_SANDBOX_BIND": "10.9.0.1"}, {"DOCKER_BRIDGE_IP": "10.9.0.1", "PROXY_SANDBOX_BIND": "172.17.0.1"},
                        {"PROXY_SANDBOX_CIDR": "10.9.0.0/16"}):
                done = self.cli("run", "toy", "scitab", "--ids", str(self.ids), "--dry-run", extra_env=env)
                self.assertEqual(done.returncode, 2, (env, done.stdout))
            self.assertEqual(self.plan(extra_env={"PROXY_SANDBOX_BIND": "10.9.0.1",
                                                  "DOCKER_BRIDGE_IP": "10.9.0.1"})["bridge"]["cidr"], "10.9.0.0/16")
        self.recipe(**SIDECAR)
        self.assertIsNone(self.plan()["bridge"], "a runner-entered sidecar has no such pair")

    def test_ids_file_forms(self):
        from compare.sota import run as run_mod
        forms = {"[5, 6]": [5, 6], '{"ids": [5, 6], "benchmark": "scitab"}': [5, 6],
                 '{"ids": [50, 60], "instance_index": [5, 6]}': [5, 6]}
        for text, want in forms.items():
            self.ids.write_text(text, encoding="utf-8")
            self.assertEqual(run_mod.read_ids(self.ids, "scitab"), want)
        for text in ("[]", "[1, 1]", '["a"]', "[-1]", '{"n": 3}', '{"ids": [1], "benchmark": "stark"}',
                     '{"ids": [1, 2], "draw_order": [2, 1]}'):
            self.ids.write_text(text, encoding="utf-8")
            with self.assertRaises(run_mod.RunError):
                run_mod.read_ids(self.ids, "scitab")

    def test_every_paper_sample_is_a_valid_ids_file(self):
        from compare.sota import run as run_mod
        for agent in AGENT_IDS:
            for slug in recipe_mod.load(agent, strict=False).benchmarks:
                ids = run_mod.read_ids(REPO / "benchmarks" / slug / "paper_sample.json", slug)
                self.assertTrue(ids)


class RunnerExecutionTest(unittest.TestCase):
    """The parts of a real run that need no model, no Docker and no network beyond loopback."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sota_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.recipes = self.tmp / "recipes"
        self.folder = self.recipes / "toy"
        self.folder.mkdir(parents=True)
        (self.folder / "run.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

    def plan(self, **changes):
        from compare.sota import run as run_mod
        (self.folder / "recipe.yaml").write_text(json.dumps(conforming(**changes)), encoding="utf-8")
        rec = recipe_mod.load("toy", self.recipes)
        return run_mod, run_mod.Plan(rec, "scitab", [4, 2], "t1", {"AGENT_VENV": str(self.tmp / "venv")},
                                     agent_dir=self.tmp / "clone")

    def test_mount_list_is_validated(self):
        run_mod, plan = self.plan(**SIDECAR)
        out = self.tmp / "out"
        out.mkdir()
        good = [f"{self.folder}:{self.folder}:ro", f"{out}:{out}"]
        (out / "mounts.txt").write_text("# a comment\n\n" + "\n".join(good) + "\n", encoding="utf-8")
        self.assertEqual(plan.read_mounts(out), good)
        cases = {
            "does not exist": good + [f"{self.tmp}/missing:/x:ro"],
            "is not SRC:DST": good + [f"{out}:relative/path"],
            "white space": [f"{self.folder}:{self.folder}:ro {out}:{out}"],
            "visible inside the sandbox": [f"{self.folder}:{self.folder}:ro"],       # the ids file is not mounted
        }
        for needle, entries in cases.items():
            (out / "mounts.txt").write_text("\n".join(entries) + "\n", encoding="utf-8")
            with self.assertRaises(run_mod.RunError) as caught:
                plan.read_mounts(out)
            self.assertIn(needle.split()[0], str(caught.exception), needle)
        (out / "mounts.txt").unlink()
        with self.assertRaises(run_mod.RunError):
            plan.read_mounts(out)

    def test_static_mounts_are_expanded(self):
        _, plan = self.plan(sandbox="sidecar", sandbox_entry="runner",
                            mounts={"static": ["$RECIPE_DIR:$RECIPE_DIR:ro", "$OUT:$OUT"]})
        out = self.tmp / "out"
        out.mkdir()
        self.assertEqual(plan.read_mounts(out), [f"{self.folder}:{self.folder}:ro", f"{out}:{out}"])

    @unittest.skipUnless(shutil.which("bash") and shutil.which("ss"), "bash and ss are needed by probe.sh")
    def test_host_run_end_to_end_without_a_model(self):
        """prepare, run through probe.sh, after_run and the run record, with a run.sh that calls nothing."""
        (self.folder / "recipe.yaml").write_text(json.dumps(conforming(
            entry={"prepare": "prepare.sh", "run": "run.sh", "score": "score.py"},
            after_run=["prepare_stop", "remove_host_dir"])), encoding="utf-8")
        (self.folder / "prepare.sh").write_text(
            '#!/usr/bin/env bash\nOUT=""; STOP=0\n'
            'while [ $# -gt 0 ]; do case "$1" in --out) OUT=$2; shift 2;; --stop) STOP=1; shift;; *) shift;; esac; done\n'
            'if [ "$STOP" = 1 ]; then echo stopped > "$OUT/stopped"; exit 0; fi\n'
            'mkdir -p "$OUT.host" && echo prepared > "$OUT/prepared" && echo "${TAVILY_API_KEY:-withheld}" > "$OUT/saw_key"\n',
            encoding="utf-8")
        (self.folder / "run.sh").write_text(
            '#!/usr/bin/env bash\nwhile [ $# -gt 0 ]; do case "$1" in --ids) IDS=$2; shift 2;; --out) OUT=$2; shift 2;; *) shift;; esac; done\n'
            'cp "$IDS" "$OUT/ids_seen.json"\n'
            'printf "%s\\n%s\\n%s\\n%s\\n" "$AGENT_DIR" "$OPENAI_BASE_URL" "$PROBE_DIR" "${METER_STRIP_KEYS-cleared}" > "$OUT/env_seen"\nexit 7\n',
            encoding="utf-8")
        ids = self.tmp / "ids.json"
        ids.write_text("[4, 2]", encoding="utf-8")
        fake = "sk-" + "y" * 24
        env = {k: v for k, v in os.environ.items() if not k.endswith(("_API_KEY", "_TOKEN"))}
        env.update({"COMPARE_WORK": str(self.tmp / "work"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(REPO),
                    "OPENAI_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_API_KEY": fake, "TAVILY_API_KEY": fake,
                    "METER_STRIP_KEYS": "reasoning_effort"})
        done = subprocess.run([sys.executable, "-m", "compare.sota", "run", "toy", "scitab", "--ids", str(ids),
                               "--name", "e2e", "--skip-clone-check", "--recipes-dir", str(self.recipes)],
                              cwd=REPO, env=env, capture_output=True, text=True, check=False)
        out = self.tmp / "work" / "runs" / "scitab" / "e2e"
        self.assertEqual(done.returncode, 7, done.stdout + done.stderr)      # the exit status of run.sh
        self.assertNotIn(fake, done.stdout + done.stderr)
        self.assertEqual(json.loads((out / "ids_seen.json").read_text())["ids"], [4, 2])
        seen = (out / "env_seen").read_text().splitlines()
        self.assertTrue(seen[0].endswith("/agents/toy"))
        self.assertRegex(seen[1], r"^http://127\.0\.0\.1:[0-9]+/v1$")          # the usage meter, not the endpoint
        self.assertEqual(seen[2], str(out))
        self.assertEqual(seen[3], "cleared", "the caller's METER_STRIP_KEYS reached probe.sh and the meter")
        self.assertEqual((out / "saw_key").read_text().strip(), "withheld", "an undeclared credential reached prepare.sh")
        self.assertTrue((out / "stopped").is_file(), "after_run ran although run.sh failed")
        self.assertFalse(Path(str(out) + ".host").exists(), "the host-only folder is removed after the run")
        record = json.loads((out / "sota_run.json").read_text())
        self.assertEqual(record[0]["exit"], 7)
        self.assertEqual([s["step"] for s in record[0]["steps"]],
                         ["prepare", "run", "after_run: prepare_stop", "after_run: remove_host_dir"])
        self.assertNotIn(fake, (out / "sota_run.json").read_text())
        self.assertTrue((out / "probe.out").is_file() and (out / "egress.policy.jsonl").is_file())


class ScoreAndCommandsTest(unittest.TestCase):
    def test_scores_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.jsonl"
            path.write_text('{"id": 1, "score": 1.0, "correct": true, "answer": "a"}\n'
                            '{"id": 2, "score": null, "correct": null, "answer": null}\n', encoding="utf-8")
            self.assertEqual(score_mod.scores_problems(path), (2, []))
            path.write_text('{"id": "x", "score": "1", "correct": 1}\n{"id": 2, "score": 0, "correct": false, "answer": ""}\n'
                            '{"id": 2, "score": 0, "correct": false, "answer": ""}\n', encoding="utf-8")
            lines, found = score_mod.scores_problems(path)
            self.assertEqual(lines, 3)
            self.assertEqual(len(found), 5)
            self.assertEqual(score_mod.find_aggregate(path), (None, False))
            (Path(tmp) / "aggregate.json").write_text("{}", encoding="utf-8")
            self.assertEqual(score_mod.find_aggregate(path), (Path(tmp) / "aggregate.json", False))
            (Path(tmp) / "scores.aggregate.json").write_text("{}", encoding="utf-8")
            self.assertEqual(score_mod.find_aggregate(path), (Path(tmp) / "scores.aggregate.json", True))

    def test_commands(self):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(REPO)}

        def cli(*argv):
            return subprocess.run([sys.executable, "-m", "compare.sota", *argv], cwd=REPO, env=env,
                                  capture_output=True, text=True, check=False)
        listed = json.loads(cli("list", "--json").stdout)
        self.assertEqual([row["id"] for row in listed], AGENT_IDS)
        shown = json.loads(cli("show", "s1_nexusagent", "--json").stdout)
        self.assertEqual(shown["per_benchmark"]["chembench"]["extra_allow"], ["ALL"])
        self.assertEqual(shown["per_benchmark"]["matscibench"]["extra_allow"], ["ALL"])
        self.assertEqual(shown["per_benchmark"]["matscibench"]["deny"], [])
        self.assertEqual(cli("nonsense").returncode, 2)
        self.assertEqual(cli("--help").returncode, 0)
        dry = cli("score", "reloop", "industryor", "--run", "some_run", "--dry-run", "--", "--subset", "all")
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("sota_agents/reloop/score.py --benchmark industryor --run", dry.stdout)
        self.assertIn("scores.jsonl --subset all", dry.stdout, "arguments after -- reach the recipe's scorer")
        self.assertEqual(cli("score", "reloop", "industryor", "--dry-run").returncode, 2, "--run is required")
        from compare.sota.__main__ import main
        self.assertTrue(callable(main))


if __name__ == "__main__":
    unittest.main()
