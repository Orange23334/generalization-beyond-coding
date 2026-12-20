#!/usr/bin/env python3
"""Put the tasks of an open-web re-run behind the deny-list egress proxy.

    python -m compare.harness.tools.route_through_proxy <task-set dir> [--proxy http://$DOCKER_BRIDGE_IP:52815]

WHY. An open-web task runs the agent container with network_mode = "public". When a leak scan finds that
agents reached a copy of the benchmark or an answer site, the affected instances are run again with those
sites blocked. Harbor has no deny-list mode, so the re-run keeps the web open by another road: the agent's
network becomes an allowlist holding only the Docker bridge (run-time
`run_stages.py --extra-allow-host $DOCKER_BRIDGE_IP`, which also carries the usage meter), and the image's
proxy variables send every HTTP(S) request to `compare/metering/egress_proxy.py --allow-all --deny <host> ...`
(the hosts of `deny_hosts.txt`), which refuses the denied hosts and logs every attempt. The meter on the same
bridge address is exempt through NO_PROXY. The prompt is not touched: it still says the network is live,
which it is, minus the denied hosts.

THE SIDECAR MUST NOT SNIFF. Harbor's egress sidecar (gost) sniffs plain-HTTP connections to match DOMAIN
allowlist entries, so a `CONNECT example.com:443` sent to the proxy's allowed IP is matched on example.com
and dropped. The task's own environment/docker-compose.yaml therefore mounts a gost config with sniffing off
(compare/metering/harbor_gost_nosniff.yaml, otherwise identical to the image's) into the sidecar; Harbor
applies task compose files before its sidecar overlay, which mounts nothing there. Enforcement is unchanged:
nftables still sends all TCP to gost, gost admits only the allowlist's IP, non-TCP is rejected.

Each edit asserts its anchor, and a task that already carries the proxy is refused, never patched twice.
"""
import glob, os, shutil, sys

if __package__ in (None, ""):          # run as a script: make the repository importable
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from compare import paths  # noqa: E402

BRIDGE = paths.DOCKER_BRIDGE_IP
PROXY = sys.argv[sys.argv.index("--proxy") + 1] if "--proxy" in sys.argv else f"http://{BRIDGE}:52815"
AGENT_PUBLIC = '[agent]\ntimeout_sec = 900.0\nnetwork_mode = "public"\n'
AGENT_ALLOW = ('[agent]\ntimeout_sec = 900.0\nnetwork_mode = "allowlist"\nallowed_hosts = []\n'
               '# Re-run with sites blocked: the docker bridge (meter + deny-list proxy) is added at run time with\n'
               f'#   run_stages.py --extra-allow-host {BRIDGE}\n')
NOPROXY = f"{BRIDGE},localhost,127.0.0.1"
ENV = (f"ENV HTTPS_PROXY={PROXY} HTTP_PROXY={PROXY} https_proxy={PROXY} http_proxy={PROXY} "
       f"NO_PROXY={NOPROXY} no_proxy={NOPROXY}\n")
NOSNIFF = str(paths.REPO / "compare" / "metering" / "harbor_gost_nosniff.yaml")
COMPOSE = ("services:\n  harbor-docker-egress-control-sidecar:\n    volumes:\n"
           "      - ./harbor_gost_nosniff.yaml:/opt/egress-sidecar/gost.yaml:ro\n")


def main():
    sset = sys.argv[1].rstrip("/")
    ts = sorted(glob.glob(f"{sset}/*-0*"))
    for t in ts:
        toml, df = f"{t}/task.toml", f"{t}/environment/Dockerfile"
        s, d = open(toml).read(), open(df).read()
        assert s.count(AGENT_PUBLIC) == 1, f"{t}: [agent] is not the public block this script expects"
        assert "HTTPS_PROXY" not in d, f"{t}: already routed"
        assert not os.path.exists(f"{t}/environment/docker-compose.yaml"), f"{t}: has its own compose file"
        open(toml, "w").write(s.replace(AGENT_PUBLIC, AGENT_ALLOW))
        open(df, "w").write(d.rstrip("\n") + "\n" + ENV)
        shutil.copy2(NOSNIFF, f"{t}/environment/harbor_gost_nosniff.yaml")
        open(f"{t}/environment/docker-compose.yaml", "w").write(COMPOSE)
    print(f"routed {len(ts)} task(s) in {sset} through {PROXY}")


if __name__ == "__main__":
    main()
