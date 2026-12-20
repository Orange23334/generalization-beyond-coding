#!/usr/bin/env bash
# Run one command of a purpose-built agent behind the egress proxy AND the usage meter.
#
#     probe.sh <slug> <run-name> "<extra allowed hosts, comma-separated | ALL | ''>" '<command>'
#
# An extra host is `host` (every port) or `host:port` (that port only); each entry is handed to
# egress_proxy.py as one --allow.
#
# Sources compare/env.sh (locations) and run_env.sh <slug> (the benchmark's network policy), starts
# egress_proxy.py (the model endpoint + the policy's tool_hosts + the extra hosts) and usage_meter.py
# behind it, then runs <command> with OPENAI_BASE_URL pointing at the meter. Writes
#   $COMPARE_WORK/runs/<slug>/<run-name>/{usage.jsonl,bodies.jsonl,egress.jsonl,egress.policy.jsonl,probe.out,proxy.out,meter.out}
# and prints the meter summary and egress-by-host at the end. Ports are picked from the free range.
#
# Read from the environment, never from a file: OPENAI_BASE_URL (the upstream model endpoint; the
# meter forwards to its scheme and host) and the credentials the command needs (OPENAI_API_KEY, and
# the search keys of an agent that searches). Exported to <command>: METER, OPENAI_BASE_URL,
# OPENAI_BASE_PATH, HTTPS_PROXY, HTTP_PROXY, NO_PROXY, PROBE_DIR, HARBOR_FORWARD_SEARCH_CREDS, and
# with PROXY_SANDBOX_BIND also SANDBOX_PROXY_URL and SANDBOX_METER_URL (README.md has the table).
set -eo pipefail
slug=${1:?slug}; name=${2:?name}; extra=$3; cmd=${4:?command}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/../env.sh"
: "${OPENAI_BASE_URL:?set OPENAI_BASE_URL to the model endpoint (any OpenAI-compatible endpoint)}"
R=$COMPARE_WORK/runs/$slug/$name; mkdir -p "$R"
POLICY=$COMPARE_REPO/benchmarks/$slug/run_policy.json
source "$HERE/run_env.sh" "$slug"
hosts=$(python3 -c "import json,sys;print(' '.join('--allow '+h for h in json.load(open(sys.argv[1])).get('tool_hosts') or []))" "$POLICY")
# extra hosts "ALL": the open mode, everything allowed and logged, nothing refused: the network of the
# coding agent's task on an open_web benchmark. Otherwise a comma list.
if [ "$extra" = "ALL" ]; then hosts="--allow-all"
else for h in $(echo "$extra" | tr ',' ' '); do hosts="$hosts --allow $h"; done; fi
# PROBE_DENY_HUGGINGFACE=1: the proxy also refuses huggingface.co and hf.co, where the benchmarks' own data
# is hosted. Default 0: nothing is refused beyond PROBE_EXTRA_DENY.
case "${PROBE_DENY_HUGGINGFACE:-0}" in
  0) ;;
  1) hosts="$hosts --deny huggingface.co --deny hf.co";;
  *) echo "probe.sh: PROBE_DENY_HUGGINGFACE must be 0 or 1" >&2; exit 2;;
esac
# PROBE_EXTRA_DENY: more hosts the proxy refuses (comma-separated; checked before every allow, --allow-all included),
# for a run with the hosts blocked that reproduce a benchmark's answers. Unset = none.
for h in $(echo "${PROBE_EXTRA_DENY:-}" | tr ',' ' '); do hosts="$hosts --deny $h"; done
# Search credentials reach the container only when this benchmark's own policy opens the web: web_mode
# open_web, or an "ALL" extra-allow, or a tool_hosts list the agent's search is meant to use.
# A closed run gets none, so it cannot hold a credential it has no way to spend (harbor_sandbox.sh).
_web=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('web_mode') or '')" "$POLICY" 2>/dev/null)
if [ "$_web" = "open_web" ] || [ "$extra" = "ALL" ] || [ -n "${SEARCH_ALLOWED_DOMAINS:-}" -a "${SEARCH_ALLOWED_DOMAINS:-}" != "invalid.localdomain" ]; then
  export HARBOR_FORWARD_SEARCH_CREDS=1
  echo "  [$slug] search credentials forwarded into the sandbox (web_mode=$_web)" >&2
else
  export HARBOR_FORWARD_SEARCH_CREDS=0
fi
# PROXY_SANDBOX_BIND / PROXY_SANDBOX_CIDR: also listen where an agent's own sandbox container can
# reach the proxy (the Docker bridge, via host.docker.internal), for that container's network only.
if [ -n "${PROXY_SANDBOX_BIND:-}" ]; then
  hosts="$hosts --bind 127.0.0.1 --bind $PROXY_SANDBOX_BIND --client-cidr ${PROXY_SANDBOX_CIDR:?PROXY_SANDBOX_CIDR required with PROXY_SANDBOX_BIND}"
fi
port() { python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1]);s.close()"; }
PP=$(port); MP=$(port)
python3 "$HERE/egress_proxy.py" --allow-from-env $hosts --port "$PP" --idle-timeout 1800 --log "$R/egress.jsonl" > "$R/proxy.out" 2>&1 &
PPID_=$!
# The meter needs the same treatment as the proxy when the agent runs in a container: listen where
# that container can reach it, restricted to that container's network (usage_meter --bind /
# --client-cidr). Without this a containerised agent cannot be metered at all.
mbind=""
[ -n "${PROXY_SANDBOX_BIND:-}" ] && mbind="--bind 127.0.0.1 --bind $PROXY_SANDBOX_BIND --client-cidr ${PROXY_SANDBOX_CIDR}"
# OPENAI_BASE_PATH: what the command appends to the meter address. The meter forwards the request
# path unchanged to the upstream host, so the default is the path of the upstream OPENAI_BASE_URL
# (empty when it has none, "/v1" for https://host/v1). Set it, also to the empty string, to override.
if [ -z "${OPENAI_BASE_PATH+x}" ]; then
  OPENAI_BASE_PATH=$(python3 -c "import os;u=os.environ['OPENAI_BASE_URL'].split('://',1)[1];p=u.split('/',1)[1].strip('/') if '/' in u else '';print('/'+p if p else '')")
fi
export OPENAI_BASE_PATH
HTTPS_PROXY=http://127.0.0.1:$PP python3 "$HERE/usage_meter.py" --upstream "$(python3 -c "import os;u=os.environ['OPENAI_BASE_URL'];print(u.split('://')[0]+'://'+u.split('://',1)[1].split('/',1)[0])")" --port "$MP" $mbind --log "$R/usage.jsonl" --label "$slug/$name" > "$R/meter.out" 2>&1 &
MPID=$!
trap 'kill $MPID $PPID_ 2>/dev/null || true' EXIT
for _i in $(seq 1 30); do ss -ltn | grep -q ":$PP " && ss -ltn | grep -q ":$MP " && break; sleep 0.5; done
ss -ltn | grep -q ":$PP " && ss -ltn | grep -q ":$MP " || { echo "proxy/meter did not come up in 15 s"; cat "$R/proxy.out" "$R/meter.out"; exit 1; }
export METER="http://127.0.0.1:$MP"
export OPENAI_BASE_URL="$METER$OPENAI_BASE_PATH"
export HTTPS_PROXY="http://127.0.0.1:$PP" HTTP_PROXY="http://127.0.0.1:$PP" NO_PROXY="localhost,127.0.0.1"
export PROBE_DIR="$R"
[ -n "${PROXY_SANDBOX_BIND:-}" ] && export SANDBOX_PROXY_URL="http://host.docker.internal:$PP"
# The meter is bound on the same interface (mbind above), so an agent's own sandbox container can
# reach it at the same host name. A runner that starts its own containers needs this address.
[ -n "${PROXY_SANDBOX_BIND:-}" ] && export SANDBOX_METER_URL="http://host.docker.internal:$MP"
echo "[$(date +%H:%M:%S)] $slug/$name: proxy :$PP meter :$MP -> $R" | tee "$R/probe.out"
t0=$(date +%s); rc=0
if [ "${HARBOR_SANDBOX:-0}" = 1 ]; then
  # HARBOR_SANDBOX=1: run the command inside Harbor's egress-control sidecar, the boundary the coding
  # agent gets. The sidecar owns the network namespace, so a raw socket from model-written code
  # cannot leave; the allowlist holds only this run's meter and proxy PORTS, as `IP:PORT` entries and
  # not the bare bridge IP, because nftables redirects every TCP connection to gost and a bare IP
  # would admit every other service the host binds on 0.0.0.0. Everything permitted is therefore
  # still logged. Mounts are explicit: nothing of the clone or the benchmark data is visible inside
  # unless HARBOR_MOUNTS names it, which is how gold files stay out of reach of an agent that
  # executes model-written code.
  [ -n "${PROXY_SANDBOX_BIND:-}" ] || { echo "HARBOR_SANDBOX=1 needs PROXY_SANDBOX_BIND and PROXY_SANDBOX_CIDR" >&2; exit 2; }
  hmounts=""; for m in ${HARBOR_MOUNTS:-}; do hmounts="$hmounts --mount $m"; done
  # NO_PROXY must name the bridge address. Inside the jail the meter is http://$PROXY_SANDBOX_BIND:$MP, and a client
  # that honours HTTP_PROXY (httpx, requests: nearly every agent) otherwise sends that request to the egress
  # proxy, which does not admit the meter and answers 403, so no call reaches the meter or the model endpoint.
  OPENAI_BASE_URL="http://$PROXY_SANDBOX_BIND:$MP$OPENAI_BASE_PATH" \
  METER="http://$PROXY_SANDBOX_BIND:$MP" \
  HTTPS_PROXY="http://$PROXY_SANDBOX_BIND:$PP" HTTP_PROXY="http://$PROXY_SANDBOX_BIND:$PP" \
  NO_PROXY="localhost,127.0.0.1,$PROXY_SANDBOX_BIND" \
  bash "$HERE/harbor_sandbox.sh" --allow "$PROXY_SANDBOX_BIND:$MP,$PROXY_SANDBOX_BIND:$PP" --name "${slug}_${name}" $hmounts \
       -- bash -c "$cmd" >> "$R/probe.out" 2>&1 || rc=$?
else
  bash -c "$cmd" >> "$R/probe.out" 2>&1 || rc=$?
fi
echo "[$(date +%H:%M:%S)] exit $rc in $(( $(date +%s) - t0 ))s" | tee -a "$R/probe.out"
# 2>/dev/null on the formatter too: a run that made no call has no usage.jsonl, which is the normal
# outcome of a plumbing check, and a traceback would bury the check's own output.
echo "=== usage ==="; python3 "$HERE/usage_meter.py" --summary "$R/usage.jsonl" 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); print({k:d[k] for k in ('calls','errors','input_tokens','output_tokens','model_seconds','cost_usd')}); print('by_model', d['by_model'])" 2>/dev/null || echo "(no usage records)"
echo "=== egress by host ==="; python3 - "$R/egress.jsonl" <<'PY'
import json, sys, collections
c = collections.Counter()
try:
    for l in open(sys.argv[1]):
        try: d = json.loads(l)
        except Exception: continue
        c[(d.get("host"), d.get("allowed"))] += 1
except FileNotFoundError: pass
for k, v in c.most_common(10): print(k, v)
PY
exit $rc
