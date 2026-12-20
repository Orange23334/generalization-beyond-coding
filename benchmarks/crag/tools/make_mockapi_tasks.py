#!/usr/bin/env python3
"""Build the CRAG mock-API task set from the emitted CRAG tasks: the same prompt plus one resource change.

    python benchmarks/crag/tools/make_mockapi_tasks.py --pycragapi PATH
                                    [--src DIR] [--dst DIR] [--relay-port 52820] [--keep-kg-file]

Default src  $COMPARE_WORK/tasks/crag           (the 578 staged-file tasks that `emit_tasks.py crag` writes)
Default dst  $COMPARE_WORK/tasks/crag_mockapi   (refused if it exists; src is never edited)

--pycragapi is the benchmark's own Python client of the mock API, `apiwrapper/pycragapi.py` of the
KDD Cup 2024 CRAG mock-API image (README.md of this benchmark says where it comes from). It is not
part of this repository; the file is checked against the SHA-256 below and copied into every task.

WHAT CHANGES, PER TASK (everything else is copied byte for byte):
  instruction.md  two anchored edits, each anchor asserted to occur exactly once:
                  (1) the "staged file / no network" passage -> the mock-API passage (MOCKAPI_TEXT).
                      The passage is recognised in the two forms an emitted task can have: as the
                      generator writes it (prompt form v1), and as the default prompt form leaves
                      it (the hand-written network sentence stripped, a generated staging and
                      network paragraph added after the instructions; that paragraph is removed,
                      because it says that everything is staged and nothing can be reached). Both
                      forms give the same result.
                  (2) the "## Kg Context File" section is removed (default; --keep-kg-file keeps file
                      and section and only adds the API)
  environment/    Dockerfile gains the client (pycragapi.py) and `requests` (its only third-party
                  import), plus CRAG_SERVER = http://<Docker bridge address>:<relay-port>/i/<task-id>;
                  the relay (crag_api_relay.py) strips /i/<task-id>/ and logs it, so every API call is
                  attributed to its trial without modifying the official client.
                  Default: environment/data/ and `COPY data /workspace/data` are dropped. The staged
                  kg_context.txt is CacheRAG's own precomputed retrieval, which is part of that
                  method and not something the benchmark gives to entrants.
  task.toml, tests/, solution/  unchanged (tests/ never enter the agent's container).
A manifest (mockapi_manifest.json in dst) records per task the sha256 of the old and new instruction
and Dockerfile.

The mock-API passage does not name the challenge the API comes from: naming it could recall the
challenge's "invalid question" convention on the false-premise questions for reasons unrelated to
the API.
"""
import argparse, hashlib, json, os, shutil, sys

try:
    from compare import paths
except ImportError:      # run as a script: put the repository root on the import path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))))
    from compare import paths
from compare.harness import emit_tasks

PYCRAGAPI_SHA256 = "479e66e9af3b04ab01ec9abfddb676d05c0e34c01d5e3c4160fe51325648fe37"
REQUESTS_PIN = "requests==2.32.3"

OLD_PASSAGE = (
    "based on your own knowledge and on the CONTENT extracted from a knowledge base that is staged in this "
    "container.\n\n"
    "The knowledge-base content for this question is the file /workspace/data/kg_context.txt. It can be large (up to "
    "about half a megabyte) and it can be empty; read it with shell tools or python rather than assuming its shape. "
    "There is no network access, so that file and your own knowledge are the only sources available."
)
# The same passage in the default prompt form: strip_handwritten_network() removes the last sentence
# together with the blank line that followed it, and the emitter appends EMITTED_PARAGRAPH after the
# instructions.
OLD_PASSAGE_EMITTED, _stripped = emit_tasks.strip_handwritten_network(OLD_PASSAGE)
assert _stripped == 1 and OLD_PASSAGE.startswith(OLD_PASSAGE_EMITTED)
OLD_PASSAGE_EMITTED += " "
EMITTED_PARAGRAPH = (emit_tasks.staging_sentence(True) + " "
                     + emit_tasks.NETWORK_SENTENCE["corpus_retrieval"] + "\n\n")
MOCKAPI_TEXT = (
    "based on your own knowledge and on CONTENT extracted from the benchmark's knowledge base, described below.\n\n"
    "The knowledge base is a mock knowledge-graph API (finance, sports, music, movie and open-domain knowledge "
    "graphs), served over HTTP to this container. Its official Python client is "
    "installed: `from pycragapi import CRAG; api = CRAG()` connects to it (the address is in the CRAG_SERVER "
    "environment variable), and `python3 -c \"import pycragapi; help(pycragapi.CRAG)\"` lists its methods and their "
    "parameters; each returns a JSON object. Responses can be large; read them with python rather than assuming their "
    "shape. Apart from that API there is no network access, so the API and your own knowledge are the only sources "
    "available."
)
MOCKAPI_TEXT_KEEP = (  # --keep-kg-file: API added, staged file kept
    "based on your own knowledge and on CONTENT extracted from a knowledge base.\n\n"
    "The knowledge base is a mock knowledge-graph API (finance, sports, music, movie and open-domain knowledge "
    "graphs), served over HTTP to this container. Its official Python client is "
    "installed: `from pycragapi import CRAG; api = CRAG()` connects to it (the address is in the CRAG_SERVER "
    "environment variable), and `python3 -c \"import pycragapi; help(pycragapi.CRAG)\"` lists its methods and their "
    "parameters; each returns a JSON object. Content already extracted from it for this question is staged in the file "
    "/workspace/data/kg_context.txt. It can be large (up to about half a megabyte) and it can be empty; read it and the "
    "API's responses with shell tools or python rather than assuming their shape. Apart from that API there is no "
    "network access, so the API, that file and your own knowledge are the only sources available."
)
KG_SECTION = "## Kg Context File\n\ndata/kg_context.txt\n\n"
COPY_DATA = "COPY data /workspace/data\n"
DOCKER_BASE = ("FROM python@sha256:7a8b475003c4fe15a2cd4e55e5cfc2f3560bdc9333d624f24cdd6d4340fd7a17\n"
               "WORKDIR /workspace\n"
               "RUN pip install --no-cache-dir --quiet openai tokenizers\n")


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(paths.TASKS / "crag"))
    ap.add_argument("--dst", default=str(paths.TASKS / "crag_mockapi"))
    ap.add_argument("--pycragapi", required=True, metavar="PATH",
                    help="apiwrapper/pycragapi.py of the CRAG mock-API image (checked against a sha256)")
    ap.add_argument("--relay-port", type=int, default=52820)
    ap.add_argument("--keep-kg-file", action="store_true", help="keep the staged file, add the API")
    a = ap.parse_args()

    if sha(open(a.pycragapi, "rb").read()) != PYCRAGAPI_SHA256:
        sys.exit(f"refusing: {a.pycragapi} is not the recorded official client")
    if os.path.exists(a.dst):
        sys.exit(f"refusing: {a.dst} exists")
    tasks = sorted(t for t in os.listdir(a.src) if t.startswith("crag-0"))
    if len(tasks) != 578:
        sys.exit(f"refusing: {len(tasks)} tasks in {a.src}, expected 578")

    # Check every task first; write nothing unless all 578 pass.
    plan, bad = {}, []
    for t in tasks:
        s = os.path.join(a.src, t)
        ins = open(f"{s}/instruction.md").read()
        df = open(f"{s}/environment/Dockerfile").read()
        new_passage = MOCKAPI_TEXT_KEEP if a.keep_kg_file else MOCKAPI_TEXT
        if ins.count(OLD_PASSAGE) == 1:
            new_ins = ins.replace(OLD_PASSAGE, new_passage)
        elif ins.count(OLD_PASSAGE_EMITTED) == 1 and ins.count(EMITTED_PARAGRAPH) == 1:
            new_ins = (ins.replace(OLD_PASSAGE_EMITTED, new_passage + "\n\n")
                       .replace(EMITTED_PARAGRAPH, ""))
        else:
            bad.append((t, f"passage anchor x{ins.count(OLD_PASSAGE)}, emitted form "
                           f"x{ins.count(OLD_PASSAGE_EMITTED)} with its paragraph "
                           f"x{ins.count(EMITTED_PARAGRAPH)}")); continue
        if ins.count(KG_SECTION) != 1:
            bad.append((t, f"kg section anchor x{ins.count(KG_SECTION)}")); continue
        if df != DOCKER_BASE + COPY_DATA:
            bad.append((t, "Dockerfile is not the expected 4-line staged-file Dockerfile")); continue
        if not a.keep_kg_file:
            new_ins = new_ins.replace(KG_SECTION, "")
        env = (f"ENV PYTHONPATH=/opt/crag "
               f"CRAG_SERVER=http://{paths.DOCKER_BRIDGE_IP}:{a.relay_port}/i/{t}\n")
        new_df = (DOCKER_BASE + f"RUN pip install --no-cache-dir --quiet {REQUESTS_PIN}\n"
                  "COPY pycragapi.py /opt/crag/pycragapi.py\n" + env
                  + (COPY_DATA if a.keep_kg_file else ""))
        plan[t] = (ins, new_ins, df, new_df)
    if bad:
        for b in bad[:20]:
            print("  REFUSED", b)
        sys.exit(f"refusing: {len(bad)} task(s) failed the anchor checks; nothing written")

    os.makedirs(a.dst)
    man = {}
    for t, (ins, new_ins, df, new_df) in plan.items():
        d = os.path.join(a.dst, t)
        shutil.copytree(os.path.join(a.src, t), d, symlinks=True)
        open(f"{d}/instruction.md", "w").write(new_ins)
        open(f"{d}/environment/Dockerfile", "w").write(new_df)
        shutil.copy2(a.pycragapi, f"{d}/environment/pycragapi.py")
        if not a.keep_kg_file:
            shutil.rmtree(f"{d}/environment/data")
        man[t] = {"instruction_sha256_old": sha(ins), "instruction_sha256_new": sha(new_ins),
                  "dockerfile_sha256_old": sha(df), "dockerfile_sha256_new": sha(new_df)}
    # An environment_record.json in src describes the staged-file image (no requests, no client) and is not copied.
    json.dump({"src": a.src, "option": "B (api + staged file)" if a.keep_kg_file else "A (api only)",
               "relay_port": a.relay_port, "pycragapi_sha256": PYCRAGAPI_SHA256, "requests": REQUESTS_PIN,
               "passage_old": OLD_PASSAGE, "passage_new": MOCKAPI_TEXT_KEEP if a.keep_kg_file else MOCKAPI_TEXT,
               "kg_section_removed": not a.keep_kg_file, "tasks": man},
              open(os.path.join(a.dst, "mockapi_manifest.json"), "w"), indent=1)
    print(f"{a.dst}: {len(man)} tasks (option {'B' if a.keep_kg_file else 'A'}, relay port {a.relay_port})")


if __name__ == "__main__":
    main()
