#!/usr/bin/env python3
"""Every digest that pins a scorer file of a benchmark folder still matches the file. Offline.

    PYTHONPATH=<repository> python3 -m unittest tests.benchmarks.test_scorer_digests      (or pytest)

A benchmark folder pins its vendored scorer files in three places, and each is recomputed here:

1. constants in the folder's Python files whose name ends in `SHA256` and that the code pairs with
   a `.py` file name (`{"_official_x.py": SCORER_SHA256}` or `("_official_x.py", GRADER_SHA256)`):
   the sha256 of that file as it is in the folder;
2. digest fields of `generator_summary.json` whose key is the name of a `.py` file of the folder
   (the file as it is), or that name followed by "without its origin header" (the upstream file:
   the file with the leading header lines removed);
3. the sha256 that the origin header of a vendored file states for the upstream file: the file
   with that header removed (when the header line names a sibling file, that file).

Digests of dataset files are not checked: the data is not part of the repository, and the adapters
check those when they download. A scorer file that the repository does not include (the folder's
README names such files) is skipped until it is placed in the folder; then it is checked too.
"""
import ast
import hashlib
import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from compare import paths  # noqa: E402

HEX64 = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
WITHOUT_HEADER = "without its origin header"
OTHER_FILE = re.compile(r"(?<![\w/.])(_\w+\.py)\b")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    with open(path, "rb") as fh:
        return sha256_bytes(fh.read())


def benchmark_folders(root=None):
    root = str(root or paths.BENCHMARKS)
    return [os.path.join(root, d) for d in sorted(os.listdir(root))
            if os.path.isdir(os.path.join(root, d))]


def header_lines(path):
    """How many leading lines of a file are comment lines (the origin header is among them)."""
    n = 0
    with open(path, "rb") as fh:
        for line in fh:
            if not line.startswith(b"#"):
                break
            n += 1
    return n


def digests_below_header(path):
    """sha256 of the file with its first k lines removed, for every k up to the leading comment block.

    An upstream file may itself start with comment lines, so the end of the origin header is not
    known from the text; the pinned digest has to be among these.
    """
    with open(path, "rb") as fh:
        lines = fh.read().splitlines(keepends=True)
    return {sha256_bytes(b"".join(lines[k:])) for k in range(1, header_lines(path) + 1)}


def pinned_constants(py_path):
    """[(constant name, file name, digest)] for the SHA256 constants a module pairs with a .py file,
    and the names of the SHA256 constants it pairs with nothing."""
    with open(py_path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    consts = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id.endswith("SHA256")
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
                and HEX64.fullmatch(node.value.value)):
            consts[node.targets[0].id] = node.value.value
    pairs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            cand = zip(node.keys, node.values)
        elif isinstance(node, ast.Tuple) and len(node.elts) == 2:
            cand = [tuple(node.elts)]
        else:
            continue
        for key, value in cand:
            if (isinstance(key, ast.Constant) and isinstance(key.value, str)
                    and key.value.endswith(".py")
                    and isinstance(value, ast.Name) and value.id in consts):
                pairs.append((value.id, key.value, consts[value.id]))
    paired = {name for name, _, _ in pairs}
    return sorted(set(pairs)), sorted(set(consts) - paired)


def summary_pins(folder):
    """[(key, file name, 'as shipped' | 'upstream', digest)] from generator_summary.json."""
    path = os.path.join(folder, "generator_summary.json")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        blob = json.load(fh)
    out = []

    def walk(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if isinstance(value, str) and HEX64.fullmatch(value):
                    name = key.split(" ", 1)[0]
                    if name.endswith(".py") and "/" not in name:
                        if key == name:
                            out.append((key, name, "as shipped", value))
                        elif WITHOUT_HEADER in key:
                            out.append((key, name, "upstream", value))
                else:
                    walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    walk(blob)
    return out


def check_folder(folder):
    """(problems, checked, skipped) for one benchmark folder."""
    problems, checked, skipped = [], [], []
    slug = os.path.basename(folder)

    def verify(where, name, kind, want):
        target = os.path.join(folder, name)
        if not os.path.isfile(target):
            skipped.append(f"{slug}: {where} pins {name}, which is not in the folder")
            return
        if kind == "as shipped":
            ok = sha256_file(target) == want
        else:
            ok = want in digests_below_header(target)
        (checked if ok else problems).append(
            f"{slug}: {where} pins {name} ({kind}) at {want[:12]}..."
            + ("" if ok else f"; the file has {sha256_file(target)[:12]}... as shipped and no "
                             f"header split gives the pinned digest" if kind == "upstream"
               else f"; the file has {sha256_file(target)}"))

    for fname in sorted(os.listdir(folder)):
        fpath = os.path.join(folder, fname)
        if not (fname.endswith(".py") and os.path.isfile(fpath)):
            continue
        pairs, _unpaired = pinned_constants(fpath)
        for const, name, want in pairs:
            verify(f"{fname}:{const}", name, "as shipped", want)
        # the digest an origin header states for the upstream file
        if fname.startswith("_") and header_lines(fpath):
            with open(fpath, encoding="utf-8", errors="replace") as fh:
                head = [next(fh, "") for _ in range(header_lines(fpath))]
            for line in head:
                # A header line may give the digest of a sibling file that it names.
                named = OTHER_FILE.findall(line)
                target = named[-1] if named else fname
                for want in HEX64.findall(line):
                    verify(f"the header of {fname}", target, "upstream", want)
    for key, name, kind, want in summary_pins(folder):
        verify(f"generator_summary.json[{key!r}]", name, kind, want)
    return problems, checked, skipped


class ScorerDigests(unittest.TestCase):

    def test_every_pinned_scorer_digest_matches_its_file(self):
        problems, checked = [], []
        for folder in benchmark_folders():
            p, c, _ = check_folder(folder)
            problems += p
            checked += c
        self.assertFalse(problems, "pinned digests that do not match:\n  " + "\n  ".join(problems))
        # The staged folders pin scorer files; finding none means the discovery above broke.
        self.assertTrue(checked, "no pinned scorer digest was found in any benchmark folder")

    def test_header_removal_is_what_the_upstream_digest_means(self):
        """digests_below_header() on a made-up file: the digest of the body is found, another is not."""
        import tempfile
        body = b"#!/usr/bin/env python3\nimport os\nprint(os.name)\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "_official_demo.py")
            with open(path, "wb") as fh:
                fh.write(b"# Origin: a made-up project.\n# Not modified.\n" + body)
            self.assertIn(sha256_bytes(body), digests_below_header(path))
            self.assertNotIn(sha256_bytes(body + b"x = 1\n"), digests_below_header(path))


if __name__ == "__main__":
    for _folder in benchmark_folders():
        _p, _c, _s = check_folder(_folder)
        for _line in _c:
            print("ok      ", _line)
        for _line in _s:
            print("skipped ", _line)
        for _line in _p:
            print("MISMATCH", _line)
    unittest.main()
