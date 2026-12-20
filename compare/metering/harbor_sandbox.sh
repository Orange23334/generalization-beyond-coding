#!/usr/bin/env bash
# Run a command of a purpose-built agent inside Harbor's egress-control sidecar: the same network
# boundary the coding agent gets.
#
#     harbor_sandbox.sh --allow <hosts> [--mount SRC:DST[:ro]]... [--workdir DIR]
#                       [--image IMG] [--name TAG] -- <command...>
#
# Why this exists. An agent that runs as a host process is policed only by usage_meter.py and
# egress_proxy.py, which bind code that honours proxy environment variables and nothing else: a raw
# socket from model-written code leaves unseen. Harbor solves this for the coding agent with a
# sidecar that OWNS the network namespace: nftables redirects every outbound TCP connection to gost
# and rejects non-TCP, so the boundary sits below the process. This script gives a purpose-built
# agent the same treatment:
#
#   sidecar (Harbor's egress-control image, NET_ADMIN/NET_RAW, allowlist mode)
#      +-- agent container, network_mode: container:<sidecar>, the caller's uid, scoped mounts
#
# From inside, an allowlisted host answers; a non-allowlisted host connects to gost and receives
# ZERO bytes; UDP is refused outright. An agent's virtual environment mounted from the host imports
# and runs with no image build.
#
# Two rules this encodes:
#   * --allow should normally contain ONLY the host-side meter and egress proxy, written as
#     `IP:PORT`, never the bare bridge IP. nftables redirects EVERY outbound TCP connection to
#     gost, and gost's bypass matches the target, so a bare IP admits every port the host binds on
#     0.0.0.0, not just the two that are wanted. The usage text of the sidecar's `network-policy`
#     advertises only domain/IP/CIDR/range, but the entries go straight into gost's bypass file and
#     `IP:PORT` is honoured. Every permitted connection is then still logged, because the only thing
#     reachable is the logging proxy and the meter; the sidecar enforces but records nothing.
#   * mounts are explicit. Nothing is mounted unless named, so the benchmark's gold files stay
#     outside the container unless a run deliberately needs them.
#
# Images are never pulled (--pull=never): SIDECAR_IMAGE and the run image must be present locally.
# SIDECAR_IMAGE is the image Harbor builds from its `harbor-docker-egress-control-sidecar` build
# context (README.md says how to obtain it). Containers are removed by recorded ID on exit, never by
# name pattern.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/../env.sh"
SIDECAR_IMAGE=${SIDECAR_IMAGE:?set SIDECAR_IMAGE to the egress-control sidecar image built by Harbor (see compare/metering/README.md)}
RUN_IMAGE=${RUN_IMAGE:-python:3.12-slim}
BRIDGE_IP=${BRIDGE_IP:-$DOCKER_BRIDGE_IP}   # where the host-side meter/proxy must listen
ALLOW=""; WORKDIR=""; NAME="harbor_sandbox"; MOUNTS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --allow)   ALLOW=$2; shift 2;;
    --mount)   MOUNTS+=("$2"); shift 2;;
    --workdir) WORKDIR=$2; shift 2;;
    --image)   RUN_IMAGE=$2; shift 2;;
    --name)    NAME=$2; shift 2;;
    --) shift; break;;
    *) echo "harbor_sandbox: unknown argument $1" >&2; exit 2;;
  esac
done
[ $# -gt 0 ] || { echo "harbor_sandbox: no command given (use -- <command...>)" >&2; exit 2; }
[ -n "$ALLOW" ] || { echo "harbor_sandbox: --allow is required; pass at least the meter/proxy IP ($BRIDGE_IP)" >&2; exit 2; }

command -v docker >/dev/null || { echo "harbor_sandbox: docker not available" >&2; exit 2; }
docker image inspect "$SIDECAR_IMAGE" >/dev/null 2>&1 || {
  echo "harbor_sandbox: sidecar image $SIDECAR_IMAGE is not present locally; refusing to pull" >&2; exit 2; }
docker image inspect "$RUN_IMAGE" >/dev/null 2>&1 || {
  echo "harbor_sandbox: run image $RUN_IMAGE is not present locally; refusing to pull" >&2; exit 2; }

SC=""; RUNC=""
cleanup() {
  [ -n "$RUNC" ] && docker rm -f "$RUNC" >/dev/null 2>&1
  [ -n "$SC" ] && docker rm -f "$SC" >/dev/null 2>&1
  return 0
}
# A TERM MUST ACTUALLY END THIS SCRIPT, AND BASH DEFERS TRAPS UNTIL THE FOREGROUND COMMAND RETURNS.
# With a blocking `docker run` in the foreground, a watchdog that TERMs the process group only queues
# this handler, and nothing runs until the container finishes on its own. Handling TERM explicitly
# and running the container in the background under `wait` (below) makes the handler fire at once;
# `exit` makes it final.
on_signal() { cleanup; exit 143; }
trap on_signal INT TERM
trap cleanup EXIT

# 1. the sidecar owns the network namespace; allowlist holds only what the caller named
# The gost config with protocol sniffing off (harbor_gost_nosniff.yaml says why: plain-HTTP responses slower than 15 s
# are cut otherwise). HARBOR_GOST_CONFIG=stock keeps the image's own. Allowlist entries must be IP:PORT either way.
GOST_CONFIG=${HARBOR_GOST_CONFIG:-$HERE/harbor_gost_nosniff.yaml}
gost_mount=()
[ "$GOST_CONFIG" != stock ] && gost_mount=(-v "$GOST_CONFIG:/opt/egress-sidecar/gost.yaml:ro")
SC=$(docker run -d --pull=never --init \
      ${gost_mount[@]+"${gost_mount[@]}"} \
      --entrypoint /opt/egress-sidecar/entrypoint.sh \
      --cap-add NET_ADMIN --cap-add NET_RAW \
      -e EGRESS_CONTROL_INITIAL_NETWORK_MODE=allowlist \
      -e EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS="${ALLOW//,/ }" \
      "$SIDECAR_IMAGE") || { echo "harbor_sandbox: could not start the sidecar" >&2; exit 3; }
echo "$SC" > "${SANDBOX_ID_DIR:-/tmp}/${NAME}.sidecar.id" 2>/dev/null || true

ready=no
for _ in $(seq 1 30); do
  docker exec "$SC" test -f /tmp/harbor-docker-egress-control-sidecar.ready 2>/dev/null && { ready=yes; break; }
  sleep 1
done
[ "$ready" = yes ] || { echo "harbor_sandbox: sidecar did not become ready" >&2; docker logs "$SC" 2>&1 | tail -5 >&2; exit 3; }
echo "[harbor_sandbox] sidecar ${SC:0:12}  allow=$ALLOW  $(docker exec "$SC" network-policy show 2>/dev/null | head -1)"

# 2. the agent joins that namespace. Explicit mounts only; the caller's uid so files stay the caller's.
args=(--rm --pull=never --network "container:$SC" --user "$(id -u):$(id -g)")
for m in ${MOUNTS+"${MOUNTS[@]}"}; do args+=(-v "$m"); done
[ -n "$WORKDIR" ] && args+=(-w "$WORKDIR")
# PROXY_SANDBOX_BIND travels with the rest so an agent inside the jail can still verify that the
# endpoint it was handed is the meter: from in here the meter is on the bridge, not on 127.0.0.1, and
# a runner that hard-codes loopback would refuse its own run.
# OPENAI_API_KEY travels, and handing the endpoint key to a jailed container is safe in a way it
# would not be on the host: the allowlist admits only the meter and the proxy, so the key has
# nowhere else to go. A recipe whose agent reads the key under another name assigns that name from
# OPENAI_API_KEY inside its command.
# METER_STRIP_KEYS is deliberately NOT forwarded: a run that unsets it on the host must not have
# an inherited copy reappear inside, or the meter could drop reasoning_effort while the log still
# claims medium.
#
# SEARCH CREDENTIALS ARE FORWARDED, AND THAT IS NOT A WIDENING OF THE BOUNDARY. A run whose policy
# opens the web reaches its search provider through the sidecar's allowlist or not at all; the key
# only decides whether the request is ACCEPTED at the far end. Without forwarding, an open_web run
# either refuses to start or, far worse, runs to completion with the search silently dead and the
# error string flowing into the prompt as evidence.
#
# DDGS_PROXY is here for a specific reason: the `ddgs` package goes through `primp`, which reads only
# its own proxy= argument or $DDGS_PROXY and IGNORES HTTPS_PROXY. Inside the sidecar that means zero
# bytes from gost, swallowed by the caller's except clause. Forwarding it is what makes a proxied
# search actually reach the proxy.
#
# TAVILY_API_KEY is forwarded as the SELECTED key: run_env.sh resolves TAVILY_KEY_INDEX against
# TAVILY_API_KEY_1..N and exports the winner under this name, so the container never sees the other
# keys and the run log records which index was used.
for v in OPENAI_BASE_URL OPENAI_API_KEY HTTPS_PROXY HTTP_PROXY NO_PROXY METER \
         SANDBOX_METER_URL PROXY_SANDBOX_BIND HARBOR_SANDBOX PROBE_DIR; do
  [ -n "${!v:-}" ] && args+=(-e "$v=${!v}")
done

# The search credentials go in ONLY for a run whose policy opens the web. Forwarding them
# unconditionally would put third-party credentials inside the jail of a `web_mode: none` run whose
# agent has no search backend at all and which runs model-written code. That is not a network
# widening (the allowlist is still only the meter and proxy ports), but a credential a run cannot
# use is a credential a run should not hold. probe.sh sets the flag from the benchmark's own policy,
# so the rule comes from the same field as the allowlist and the prompt's network sentence.
if [ "${HARBOR_FORWARD_SEARCH_CREDS:-0}" = "1" ]; then
  for v in SERPER_API_KEY TAVILY_API_KEY TAVILY_KEY_INDEX DDGS_PROXY SEARCH_ALLOWED_DOMAINS; do
    [ -n "${!v:-}" ] && args+=(-e "$v=${!v}")
  done
fi

# HOME, when the caller gave a run directory. Without it HOME is empty inside the container and
# anything that keeps state under it silently degrades instead of failing (DSPy, for one, falls back
# to a memory-only cache when it cannot create its cache directory). Pointing it at the run directory
# also means everything a run writes for itself lands where the run's other artefacts are.
[ -n "${PROBE_DIR:-}" ] && args+=(-e "HOME=$PROBE_DIR")

RUNC="${NAME}_$$"
args+=(--name "$RUNC")
echo "$RUNC" > "${SANDBOX_ID_DIR:-/tmp}/${NAME}.run.name" 2>/dev/null || true

# A REAPER, BECAUSE THE JAIL OUTLIVES THE PROCESS GROUP AND A SPEND CAP IS A GROUP KILL.
# A watchdog's `kill -TERM -- "-$PG"` ends probe.sh, the meter and the proxy, but the agent runs
# under dockerd, in no process group of the caller: the run and its sidecar stay up and the agent
# keeps writing records. The trap above cannot help: it dies with the group before it fires. A
# watchdog would then believe it had stopped a run it had only stopped watching, and a cost cap
# would be advisory.
#
# The reaper runs in its OWN session (setsid), so the group kill does not reach it. It waits for this
# shell to go away and then removes both containers by RECORDED NAME, never by pattern.
# It also exits on its own if the containers are already gone, so a normal run leaves nothing behind.
setsid sh -c '
  while kill -0 '"$$"' 2>/dev/null; do sleep 3; done
  sleep 2
  docker rm -f '"$RUNC"' >/dev/null 2>&1
  docker rm -f '"$SC"' >/dev/null 2>&1
' </dev/null >/dev/null 2>&1 &
REAPER=$!

# Backgrounded and waited, not foregrounded: `wait` is interruptible, so the TERM handler above runs
# the moment the signal arrives instead of after the agent finishes.
docker run "${args[@]}" "$RUN_IMAGE" "$@" &
DRUN=$!
wait "$DRUN"; rc=$?
RUNC=""   # --rm already removed it
kill "$REAPER" 2>/dev/null || true
echo "[harbor_sandbox] command exit $rc"
exit $rc
