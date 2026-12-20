"""Offline test of compare/sota/check_alignment.py on a synthetic agent recipe.

    python3 -m unittest discover -s tests/metering -p "test_*.py" -v      (from the repository root)
"""
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "compare" / "sota"))
import check_alignment as ca  # noqa: E402

try:
    import jsonschema
    HAS_VALIDATOR = hasattr(jsonschema, "Draft202012Validator")
except ImportError:
    HAS_VALIDATOR = False

SPEC = {
    "id": "toy", "benchmark": "toybench", "paper": "https://example.org/paper",
    "repo": "https://example.org/repo", "commit": "0" * 40,
    "integration_class": "A", "protocol_class": "P1",
    "backbone": {"published": "model-a", "swappable": True, "evidence": "the paper varies it", "used_here": "model-b"},
    "requires": {"pip": []},
    "published": {"score": 50.0, "metric": "accuracy", "eval_set": "test, 100 instances"},
    "learns": {"kind": "nothing", "evidence": "hand-written prompts"},
    "contamination": {"kind": "none", "evidence": "inference only"},
}
SAME = {"status": "identical", "detail": "the same on both sides"}
ALIGN = {
    "comparator_id": "toy", "benchmark": "toybench", "reference_arm": "codex@model-b,effort=medium",
    "variables": {name: dict(SAME) for name in ca.REQUIRED_VARIABLES},
}


class CheckAlignment(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="alignment_test_"))
        self.here, ca.HERE = ca.HERE, self.root
        self.schema_problems = ca.schema_problems
        if not HAS_VALIDATOR:
            # without a validator the script reports "NOT VALIDATED" (or fails on an old jsonschema);
            # the logic below is tested without the schema step
            ca.schema_problems = lambda doc, which: iter(())

    def tearDown(self):
        ca.HERE, ca.schema_problems = self.here, self.schema_problems
        shutil.rmtree(self.root, ignore_errors=True)

    def write(self, spec, align, cid="toy"):
        d = self.root / cid
        d.mkdir(exist_ok=True)
        (d / "comparator_spec.json").write_text(json.dumps(spec), encoding="utf-8")
        (d / "alignment.json").write_text(json.dumps(align), encoding="utf-8")

    def test_aligned_document_is_clean(self):
        self.write(SPEC, ALIGN)
        a = ca.audit("toy")
        self.assertEqual((a["debts"], a["undeclared"], a["problems"]), ([], [], []))

    def test_missing_variable_is_undeclared(self):
        align = copy.deepcopy(ALIGN)
        del align["variables"]["network_policy"]
        self.write(SPEC, align)
        self.assertEqual(ca.audit("toy")["undeclared"], ["network_policy"])

    def test_differs_is_a_debt_unless_it_is_the_method(self):
        align = copy.deepcopy(ALIGN)
        align["variables"]["tool_surface"] = {"status": "differs", "detail": "x", "reason": "not aligned"}
        align["variables"]["sampling"] = {"status": "differs", "detail": "y", "reason": "its own retriever",
                                          "is_method_boundary": True}
        self.write(SPEC, align)
        a = ca.audit("toy")
        self.assertEqual([n for n, _ in a["debts"]], ["tool_surface"])
        self.assertEqual([n for n, _ in a["boundaries"]], ["sampling"])

    def test_backbone_changed_but_not_swappable(self):
        spec = copy.deepcopy(SPEC)
        spec["backbone"]["swappable"] = False
        self.write(spec, ALIGN)
        self.assertTrue(any("swappable=false" in p for p in ca.audit("toy")["problems"]))

    @unittest.skipUnless(HAS_VALIDATOR, "needs jsonschema with Draft202012Validator (4.0 or later)")
    def test_schema_rejects_a_missing_required_field(self):
        spec = copy.deepcopy(SPEC)
        del spec["learns"]
        self.write(spec, ALIGN)
        self.assertTrue(any("schema" in p and "learns" in p for p in ca.audit("toy")["problems"]))


if __name__ == "__main__":
    unittest.main()
