#!/usr/bin/env bash
# Build S1-NexusAgent's tool layer for its sandbox WITHOUT building a docker image. The agent's executor writes
# `from workflow.tools.<module> import ...` in the code it sends to the sandbox, so the sandbox needs the agent's
# workflow/ package and its dependencies. pip --target runs inside a throwaway container of the sandbox image
# itself, so the wheels match the kernel's interpreter (/usr/bin/python3.10) and ABI. Output: $SITE/{boot,py310};
# run.sh mounts it read-only at /opt/s1-site together with $S1/workflow at /opt/s1/workflow.
#   bash build_sandbox_site.sh            # refuses if $SITE exists
# Needs the network (PyPI) and the sandbox image; it is a setup step, not part of a metered run.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../../../compare/env.sh
. "$HERE/../../../compare/env.sh"
IMAGE=${IMAGE:-ghcr.io/agent-infra/sandbox:latest}          # the paper's setting: image version 1.11.0
S1=${S1:-${AGENT_DIR:-$COMPARE_AGENTS_DIR/s1_nexusagent}}
SITE=${SITE:-${S1_SANDBOX_SITE:-$COMPARE_WORK/services/s1_nexusagent/sandbox-site}}
BUILD=${BUILD:-$COMPARE_WORK/services/s1_nexusagent/sandbox-build}
test ! -e "$SITE" || { echo "refusing: $SITE exists"; exit 3; }
umask 022
mkdir -p "$SITE/py310" "$SITE/boot" "$BUILD"/{home,pipcache,tmp,logs,piptool}
cp "$HERE/requirements-sandbox.txt" "$HERE/kernel_closure.py" "$BUILD/"
cp "$HERE/sitecustomize.py" "$SITE/boot/sitecustomize.py"
CID=$(docker run -d --entrypoint sleep -u "$(id -u):$(id -g)" -v "$SITE:/site" -v "$BUILD:/build" \
      -e HOME=/build/home -e PIP_CACHE_DIR=/build/pipcache -e TMPDIR=/build/tmp -e PIP_DISABLE_PIP_VERSION_CHECK=1 -e PYTHONNOUSERSITE=1 \
      "$IMAGE" infinity)
trap 'docker rm -f "$CID" >/dev/null' EXIT
docker exec "$CID" sh -c 'umask 022; cd /build
  python3.10 kernel_closure.py > constraints-kernel.txt           # ipykernel stack pinned to the image versions
  python3.10 -m pip install --target /build/piptool "pip==25.2" > logs/piptool.log 2>&1
  PYTHONPATH=/build/piptool python3.10 -m pip install --ignore-installed --no-warn-script-location \
     --target /site/py310 -c constraints-kernel.txt -r requirements-sandbox.txt > logs/install.log 2>&1
  PYTHONPATH=/build/piptool python3.10 -m pip list --path /site/py310 --format=freeze > logs/py310-freeze.txt'
diff <(sort "$HERE/constraints-kernel.txt") <(sort "$BUILD/constraints-kernel.txt") || echo "NOTE: the image's kernel stack differs from the reference build (constraints-kernel.txt)"
diff <(sort "$HERE/py310-freeze.txt") <(sort "$BUILD/logs/py310-freeze.txt") || echo "NOTE: the resolved set differs from the reference build (py310-freeze.txt)"
# The sandbox user (gem, uid 1000) reads the read-only mounts through the 'other' bits; parents may stay 700 on the host.
chmod -R o+rX "$S1/workflow" "$SITE"
echo "check that the layer imports in the sandbox (NOTES.md, 'Services and data to prepare') before writing $SITE/py310/.complete"
