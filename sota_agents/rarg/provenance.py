#!/usr/bin/env python3
"""Write the host-side provenance record of one domain's run.

    provenance.py <out.json> <clone> <wrapper script> <run image> <domain> <local ids> <instance ids>

rarg_run.sh makes three checks with git. Inside the sandbox <clone>/.git is masked, because it holds
the tracked queries files (the answer key), so the checks are made here and the record carries the
sha256 of the two patched files and of the wrapper. rarg_run.sh re-checks those against the files as
mounted and refuses to run without the record.
"""
import hashlib, json, subprocess, sys
out, rarg, wrapper, image, domain, ids, harbor_ids = sys.argv[1:8]
def sh(*a): return subprocess.run(a, capture_output=True, text=True).stdout.strip()
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
PATCHED = ["activate.sh", "scripts/ts_mirror_agent/llm_client.py"]
files = sh("git", "-C", rarg, "diff", "--name-only").split()
assert sorted(files) == PATCHED, "tracked changes are not exactly the two patched files: %r" % files
json.dump({
    "why": "the checks rarg_run.sh makes with git, made here instead: .git holds the tracked "
           "queries files and is masked inside the sandbox because they are the answer key",
    "read_by": "rarg_run.sh under HARBOR_SANDBOX=1, at $RARG_PROVENANCE",
    "clone_head": sh("git", "-C", rarg, "rev-parse", "HEAD"),
    "clone_diff_sha256": hashlib.sha256(
        subprocess.run(["git", "-C", rarg, "diff"], capture_output=True).stdout).hexdigest(),
    "clone_diff_files": files,
    "patched_file_sha256": {f: sha("%s/%s" % (rarg, f)) for f in PATCHED},
    "wrapper": wrapper,
    "wrapper_sha256": sha(wrapper),
    "run_image": image, "domain": domain, "query_ids": ids.split(","),
    # the same queries as benchmark instance ids (0-422 across the four domains), so a record joins
    # to a coding-agent trial by id without a mapping table
    "harbor_query_ids": [h for h in harbor_ids.split(",") if h],
}, open(out, "w"), indent=1)
print("  [provenance] %s" % out)
