#!/usr/bin/env bash
# Harbor allowlist preflight: can the agent reach its model endpoint from inside
# the egress-control sidecar's network namespace? Runs in about 10 s and calls no model.
#
# A run against an unreachable endpoint fails ONE TRIAL AT A TIME, after the agent has been
# started and billed. The `oracle` and `nop` stages do not cover it: they run under the same
# allowlist but neither performs a DNS lookup, so both pass on a host where the real run fails.
# The failure is a property of the machine (how Docker was told to resolve names), not of the
# task, so a run that works on one host and fails on another has nothing in the task to explain
# it.
#
# The check reproduces the real condition rather than approximating it: Harbor's own sidecar
# image, the same NET_ADMIN/NET_RAW capabilities, the same allowlist mode, and a resolve-plus-TLS
# attempt from inside that namespace. DNS failure and proxy refusal are reported as different
# verdicts because they have different fixes.
#
#   OPENAI_BASE_URL=https://your-endpoint.example.com/v1 ./preflight_allowlist.sh
#   ./preflight_allowlist.sh your-endpoint.example.com
#
# exit 0 = allowlist tasks will work; exit 1 = they will fail before the model is called;
# exit 2 = the check itself could not run (no host given, no sidecar image).
set -uo pipefail

HOST="${1:-$(python3 -c 'import os,urllib.parse as u; print(u.urlsplit(os.environ["OPENAI_BASE_URL"]).hostname or "")')}"
[ -n "$HOST" ] || { echo "usage: OPENAI_BASE_URL=... $0   (or: $0 <hostname>)"; exit 2; }

NAME=hb-egress-preflight
NET=hb-egress-preflight-net
cleanup() { docker rm -f "$NAME" >/dev/null 2>&1; docker network rm "$NET" >/dev/null 2>&1; }
trap cleanup EXIT

IMG="$(docker images --filter=reference='harbor-prebuilt:harbor-docker-egress-control-sidecar*' \
        --format '{{.Repository}}:{{.Tag}}' | head -1)"
if [ -z "$IMG" ]; then
  SIDECAR_DIR="$(python3 -c 'import harbor,pathlib;print(pathlib.Path(harbor.__file__).parent/"environments/docker/harbor-docker-egress-control-sidecar")' 2>/dev/null)"
  if [ ! -d "${SIDECAR_DIR:-}" ]; then
    echo "cannot locate Harbor's egress sidecar image or its source." >&2
    echo "Is harbor importable by this python3? (python3 -c 'import harbor')" >&2
    exit 2
  fi
  IMG=hb-egress-preflight:local
  docker build -q -t "$IMG" "$SIDECAR_DIR" >/dev/null || { echo "cannot obtain sidecar image"; exit 2; }
fi
echo "sidecar image: $IMG"
echo "endpoint host: $HOST"

cleanup
docker network create "$NET" >/dev/null 2>&1
docker run -d --name "$NAME" --network "$NET" --cap-add NET_ADMIN --cap-add NET_RAW \
  -e EGRESS_CONTROL_INITIAL_NETWORK_MODE=allowlist \
  -e EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS="$HOST" \
  --entrypoint /opt/egress-sidecar/entrypoint.sh "$IMG" >/dev/null || exit 2

for _ in $(seq 40); do
  docker exec "$NAME" test -f /tmp/harbor-docker-egress-control-sidecar.ready >/dev/null 2>&1 && break
  sleep 1
done

echo "--- resolver the agent will see ---"
docker exec "$NAME" cat /etc/resolv.conf 2>/dev/null | grep -iE 'nameserver|ExtServers|Overrides'

echo "--- resolve + TLS from inside the sidecar namespace ---"
docker run --rm -i --network "container:$NAME" python:3.13-slim python - "$HOST" <<'PY'
import socket, ssl, sys
host = sys.argv[1]
try:
    ips = sorted({ai[4][0] for ai in socket.getaddrinfo(host, 443)})
except Exception as e:
    print(f"DNS FAIL   {host}: {type(e).__name__}: {e}")
    print("VERDICT: allowlist tasks will die with 'failed to lookup address information'")
    sys.exit(1)
print(f"DNS OK     {host} -> {', '.join(ips)}")
try:
    with socket.create_connection((host, 443), timeout=8) as s:
        with ssl.create_default_context().wrap_socket(s, server_hostname=host) as t:
            print(f"TLS OK     {t.version()}")
except Exception as e:
    print(f"TLS FAIL   {type(e).__name__}: {e}")
    print("VERDICT: host resolves but the sidecar proxy blocked it")
    sys.exit(1)
print("VERDICT: OK - allowlist tasks can reach this endpoint")
PY
