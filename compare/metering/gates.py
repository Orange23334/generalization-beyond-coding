#!/usr/bin/env python3
"""What has to be true before the number of a purpose-built (SOTA) agent may be read.

The benchmark side has named stages, each answering one question and each able to fail. This
file is the same for the SOTA-agent side: the checks a run has to pass, as code.

THE FAILURE THIS EXISTS FOR is not a crash. An agent that crashes is obvious. The expensive
failure is a run that completes, emits a well-formed score, and measured something other
than the system it claims to. An agent whose repair layers return the same objectives as
its plain chain-of-thought baseline on every problem is either "the repair layers ran and
changed nothing" or "the repair layers never ran": opposite conclusions about the paper's
entire contribution, indistinguishable from the score. Only the raw log tells them apart.
`scaffold` is that reading, automated.

Each gate returns (ok, detail) and is meant to be run before a number is reported, not
after it is questioned.

    python gates.py --system <name> --benchmark <slug> --log <trace file or folder> \
        --expect-model <model> --egress-log <run>/egress.jsonl --run-policy <run_policy.json>
    python gates.py --selftest
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path


# --------------------------------------------------------------------------- #
# alignment
# --------------------------------------------------------------------------- #

def alignment(pairs, tol=1e-6):
    """Do our instances and the agent's answer the SAME questions?

    `pairs` is [(our_id, our_gold, their_id, their_gold), ...].

    Matched by GOLD VALUE, never by position. The emitted instances and a released
    dataset each start at their own zero: the benchmark's instance 0, 1, 2 can be the
    agent's id 1, 2, 3. Taking the first three rows of each would compare different
    problems while every count still agreed; the count is exactly what does not
    catch this.
    """
    bad = []
    for ours, our_gold, theirs, their_gold in pairs:
        try:
            same = abs(float(our_gold) - float(their_gold)) <= tol * max(1.0, abs(float(our_gold)))
        except (TypeError, ValueError):
            same = str(our_gold).strip() == str(their_gold).strip()
        if not same:
            bad.append(f"ours[{ours}]={our_gold!r} vs theirs[{theirs}]={their_gold!r}")
    if bad:
        return False, f"{len(bad)} of {len(pairs)} instances do not match: " + "; ".join(bad[:3])
    return True, f"{len(pairs)} instance(s) matched by gold value"


# --------------------------------------------------------------------------- #
# backbone
# --------------------------------------------------------------------------- #

def backbone(log_text, expected):
    """Did the run actually call the model we asked for?

    An agent that silently falls back (an unset env var, a config default, a provider
    that ignores an unknown name) produces a complete, plausible run of the WRONG
    system. Nothing in its output says so. The model name has to be read back out of
    what the run recorded, not trusted from what was passed in.

    Reports every distinct model seen, because a run that used two is not a run under
    one backbone, whatever the headline says.
    """
    # Structured fields only. A bare `model <word>` regex over prose pulls out
    # "derivation", "requires", "should" from any English sentence containing the word
    # "model", and would report a correct run as using the wrong backbone. A model name
    # is recorded as a JSON value or an explicit assignment, never as the next word in
    # a sentence.
    seen = set(re.findall(r'"model(?:_name|_id)?"\s*:\s*"([^"]+)"', log_text))
    seen |= set(re.findall(r'\bmodel\s*=\s*["\']?([A-Za-z0-9][A-Za-z0-9._/-]{3,})', log_text))
    seen |= set(re.findall(r'\bmodel=([A-Za-z0-9][A-Za-z0-9._/-]{3,})', log_text))
    seen = {s for s in seen if not s.lower().startswith(("none", "null", "true", "false"))}
    if not seen:
        return None, "no model name recorded in the log -- cannot verify the backbone"
    wrong = {s for s in seen if expected not in s}
    if expected not in " ".join(seen) and not any(expected in s for s in seen):
        return False, f"expected {expected}, log records {sorted(seen)[:4]}"
    if wrong:
        return False, (f"expected {expected} only, but the log also records "
                       f"{sorted(wrong)[:4]} -- this run mixes backbones")
    return True, f"all recorded calls used {expected}"


# --------------------------------------------------------------------------- #
# scaffold
# --------------------------------------------------------------------------- #

# What each system must be seen doing for its own contribution to have run at all.
# These are the stages the PAPER claims credit for, not incidental plumbing: if an agent's
# number is going to stand for "what the scaffold buys", the scaffold has to have been
# present. A signature has to name something only THIS scaffold emits: words such as
# "tool" or "plan" occur in any English sentence about an agent, and a gate built on them
# passes on prose and cannot refuse anything.
SCAFFOLD_SIGNATURES = {
    "ReLoop": [
        (r"KEY CONSTRAINTS", "L1 constraint extraction"),
        (r"KEY OBJECTIVE FUNCTION TERMS", "L1 objective extraction"),
        (r"code repair expert", "L2 repair"),
    ],
    "AgentSPEX": [(r"workflow|phase", "workflow execution")],
    # The LangGraph node names of the agent's workflow, which appear verbatim in a run's trace.
    "S1-NexusAgent": [
        (r"unknown_intent_detect", "intent detection"),
        (r"unknown_retrieval_tools", "tool retrieval"),
        (r"unknown_planner", "planning"),
        (r"unknown_execute", "execution"),
        (r"unknown_report", "report generation"),
    ],
}


def scaffold(log_text, system):
    """Did the system's OWN contribution run, or did we measure a bare model?

    This is the gate that separates "the repair layers ran and changed nothing" from
    "the repair layers never ran". Both produce identical objectives in the agent's
    report; only the log distinguishes them, and the distinction decides whether a
    null result is a finding or a bug.
    """
    sigs = SCAFFOLD_SIGNATURES.get(system)
    if not sigs:
        return None, f"no scaffold signature recorded for {system} -- add one before trusting its number"
    missing = [label for pat, label in sigs if not re.search(pat, log_text, re.I)]
    if missing:
        return False, (f"{system}'s own stages are absent from the log: {', '.join(missing)}. "
                       f"This run measured something less than {system}.")
    return True, f"{system} ran its own stages ({', '.join(l for _, l in sigs)})"


# --------------------------------------------------------------------------- #
# network
# --------------------------------------------------------------------------- #

POLICY_LOG_NAME = "egress.policy.jsonl"          # what egress_proxy.py writes beside its --log
ANSWER_KEY_HOSTS = ("huggingface.co", "hf.co")    # where the benchmarks' own gold files live
OPEN_MODES = ("open_web",)                         # every other web_mode is a closed row

try:
    # The proxy's own entry parser, so what this gate reads as "host:port" is what the proxy
    # enforced as "host:port". egress_proxy.py sits beside this file; the fallback is a verbatim
    # copy for a gates.py that has been carried elsewhere.
    from egress_proxy import _entry as _proxy_entry
except Exception:  # pragma: no cover
    def _proxy_entry(spec):
        spec = spec.lower().rstrip(".")
        host, _, port = spec.rpartition(":")
        if host and port.isdigit():
            return host, int(port)
        return spec, None


def _same_or_sub(host, suffix):
    """Dot-boundary suffix match, egress_proxy._allowed's rule: `evilhuggingface.co` is not `huggingface.co`."""
    host = (host or "").lower().rstrip(".")
    suffix = (suffix or "").lower().rstrip(".")
    return bool(suffix) and (host == suffix or host.endswith("." + suffix))


def _admitted(host, entries, port=None):
    """Would these policy rows (allow or deny, as the record lists them) match host[:port]?"""
    for e in entries:
        if e.get("port") is not None and port is not None and e["port"] != port:
            continue
        if _same_or_sub(host, e.get("host")):
            return True
    return False


def _is_ip(host):
    try:
        ipaddress.ip_address(str(host))
        return True
    except ValueError:
        return False


def _wild(entry_host):
    return any(c in str(entry_host or "") for c in "*?")


def _sidecar_admits(host, entry_host):
    """Harbor's sidecar rule for ONE allowlist line: the rule the coding agent runs under.

    Harbor writes each allowed agent host into the sidecar's gost bypass file unchanged
    (lowercased, trailing dot stripped, nothing else), and gost classifies a line without
    `*`/`?` as an addr pattern whose matcher looks the host up EXACTLY. Only a `.suffix`
    line reaches subdomains, and Harbor's validator rejects a leading dot, so the one
    subdomain form that survives is `*.suffix`: a glob that matches every subdomain and not
    the apex. egress_proxy's `_allowed` admits subdomains of every bare entry (dot-boundary
    suffix), so on subdomains the two sides disagree; this function is the sidecar's side,
    `_same_or_sub` the proxy's. A port pin is honoured by both.
    """
    host = (host or "").lower().rstrip(".")
    entry = (entry_host or "").lower().rstrip(".")
    if not host or not entry:
        return False
    if entry.startswith("*."):
        return host != entry[2:] and host.endswith(entry[1:])     # glob: any subdomain, not the apex
    if entry.startswith("."):
        return _same_or_sub(host, entry[1:])
    return host == entry


def _deny_covers(e, deny):
    """Would the proxy's deny list neutralise allow entry `e`? egress_proxy.Handler.handle checks
    deny FIRST (`ok = not denied and ...`), suffix-matched; a deny pinned to a port covers only an
    allow entry pinned to that same port."""
    for d in deny:
        if d.get("port") is not None and d["port"] != e.get("port"):
            continue
        if _same_or_sub(e.get("host"), d.get("host")):
            return True
    return False


def _read_policy(policy_log):
    """Every `event: policy` object in the proxy's record, in write order. Missing file -> []."""
    p = Path(policy_log) if policy_log else None
    if not p or not p.is_file():
        return []
    recs = []
    for line in p.read_text(errors="ignore").splitlines():
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if isinstance(rec, dict) and rec.get("event") == "policy":
            recs.append(rec)
    return recs


def _enforced(rec):
    """The slice of a policy record that decides admission -- what a resume must not have changed."""
    return json.dumps({
        "mode": rec.get("mode"),
        "allow": sorted(str(e.get("spec")) for e in rec.get("allow") or []),
        "deny": sorted(str(e.get("spec")) for e in rec.get("deny") or []),
        "loopback_only_hosts": sorted(rec.get("loopback_only_hosts") or []),
        "client_cidrs": sorted(rec.get("client_cidrs") or []),
    }, sort_keys=True)


def _starts(recs):
    """Split the proxy's start records into the ones that BOUND (whose policy the attempts fall
    under) and the ones that died with a bind_error (which served nothing). A resume that finds the
    first proxy still up dies with `Address already in use` and leaves the first one policing; a
    first start that died and a retry that bound leaves the retry policing. The record that counts
    is the last one that bound, never simply the last one written."""
    live = [r for r in recs if not r.get("bind_error")]
    dead = [r for r in recs if r.get("bind_error")]
    return live, dead


def _policy_gate(recs, web_mode, backbone, tool_hosts, egress_log):
    """The deny half: does the RESOLVED policy match what the row's run_policy implies?

    Returns (ok, fails, notes). ok is False on any contradiction, None when the backbone cannot be
    identified (neither --model-host nor a gateway in the record), else True.
    """
    fails, notes = [], []
    live, dead = _starts(recs)
    if not live:
        rec = recs[-1]
        fails.append(f"the proxy never came up: {len(recs)} start(s) and every one died at bind "
                     f"({[(r.get('pid'), r.get('bind_error')) for r in recs]}), so nothing in the "
                     f"attempts log was policed by this policy")
    else:
        rec = live[-1]
        if dead:
            notes.append(f"{len(dead)} start(s) died at bind and served nothing "
                         f"({[(r.get('pid'), r.get('bind_error')) for r in dead]}); the attempts fall "
                         f"under the start(s) that bound: pid(s) {[r.get('pid') for r in live]}")
            if any(_enforced(r) != _enforced(rec) for r in dead):
                notes.append("a start that died at bind carried a different policy than the one that "
                             "served -- nothing ran under it, but read the launcher")
        if len(live) > 1:
            if len({_enforced(r) for r in live}) > 1:
                fails.append(f"{len(live)} proxy starts bound with DIFFERENT enforced policies (pids "
                             f"{[r.get('pid') for r in live]}): this run was not under one rule")
            else:
                notes.append(f"{len(live)} proxy starts bound with an identical policy (a resume)")
    for r in live or recs:
        logged = r.get("log")
        if logged and egress_log and os.path.abspath(logged) != os.path.abspath(egress_log):
            fails.append(f"the policy record (pid {r.get('pid')}) belongs to log {logged}, not to "
                         f"{egress_log}")

    mode = rec.get("mode")
    expected = "allow_all" if web_mode in OPEN_MODES else "allowlist"
    if mode != expected:
        fails.append(f"web_mode={web_mode} implies mode {expected}; the proxy ran {mode}")

    allow = [e for e in rec.get("allow") or [] if isinstance(e, dict)]
    deny = [e for e in rec.get("deny") or [] if isinstance(e, dict)]

    # 1. The answer-key hosts are unreachable on every CLOSED benchmark: not being listed is enough,
    #    and an explicit deny on top is reported, not required. Under allow_all (an open_web row) the
    #    purpose-built agent has the network of the coding agent's public task, which refuses
    #    nothing, so a deny of these hosts is reported, not required: it is the option of a run with
    #    the leaking sites blocked (probe.sh, PROBE_DENY_HUGGINGFACE=1). BOTH DIRECTIONS: an allow entry that is the
    #    key host or above it (`huggingface.co`, `co`) admits it by the proxy's suffix rule, and an
    #    entry UNDER it (`cdn-lfs.huggingface.co`, where the data files ship from;
    #    `datasets-server.huggingface.co`) is a route to the same answer key. A one-direction test
    #    would pass the second kind. Deny wins in the proxy, so an entry a deny row covers is not a
    #    route.
    how = []
    for h in ANSWER_KEY_HOSTS:
        denied = _admitted(h, deny)
        if mode == "allow_all":
            how.append(f"{h} denied" if denied else f"{h} reachable (open web, not denied)")
        else:
            related = [e for e in allow
                       if _same_or_sub(h, e.get("host")) or _same_or_sub(e.get("host"), h)]
            hit = [e.get("spec") for e in related if not _deny_covers(e, deny)]
            if hit:
                fails.append(f"{h} is ADMITTED by the allowlist ({hit}) on a closed row")
            elif denied:
                how.append(f"{h} denied")
            elif related:
                how.append(f"{h} listed ({[e.get('spec') for e in related]}) but each entry is denied")
            else:
                how.append(f"{h} not on the allowlist")
    if how:
        notes.append("answer-key hosts: " + ", ".join(how))

    # 2. An IP-literal allow entry must carry a port pin: a bare loopback or bridge address is
    #    every service the host binds on 0.0.0.0 (another user's database, for one).
    #    A loopback-only entry is exempt: only clients already on this host can use it, and they can
    #    reach this host's ports without the proxy.
    bare = [e.get("spec") for e in allow
            if _is_ip(e.get("host")) and e.get("port") is None and not e.get("loopback_only")]
    if bare:
        fails.append(f"bare IP allow entries admit every port this host binds: {bare} -- pin them "
                     f"as IP:PORT")
    services = [e.get("spec") for e in allow if _is_ip(e.get("host")) and e.get("port") is not None]
    if services:
        notes.append(f"host-side services admitted (IP:PORT): {services}")

    # 3. The backbone is reachable from loopback only, i.e. through the meter and by nothing in the
    #    jail. Otherwise a client inside the sandbox could CONNECT straight to the model endpoint and
    #    make calls no meter counted.
    lo = [str(h).lower() for h in rec.get("loopback_only_hosts") or []]
    bb = (backbone or rec.get("gateway_from_env") or "").lower()
    undecided = False
    if not bb:
        undecided = True
        notes.append("backbone unknown: the proxy ran without --allow-from-env and no --model-host "
                     "was given, so whether the jail could bypass the meter is undecidable")
    else:
        if not any(_same_or_sub(bb, h) for h in lo):
            fails.append(f"the backbone {bb} is not loopback-only (loopback_only_hosts={lo}): any "
                         f"admitted client could call the gateway past the meter")
        if rec.get("loopback_client_exempt") is not True:
            fails.append("loopback_client_exempt is not true: the meter itself could not have "
                         "reached the gateway through this proxy")

    # 4. On a closed benchmark the allowlist IS the policy's grant: tool_hosts plus the backbone,
    #    nothing else. The coding agent gets exactly tool_hosts as its allowed hosts, so a host the
    #    proxy admitted beyond that list is access the other side did not have, and a tool host it
    #    did not admit is a run under a tighter rule than its own policy. Membership is EXACT, as the
    #    sidecar's is (_sidecar_admits); the proxy's suffix rule on each bare entry is the one thing
    #    the record cannot settle and the attempts log can, so it is named, not passed.
    if mode == "allowlist":
        th = [_proxy_entry(str(t))[0] for t in tool_hosts or []]     # host part, as the proxy parses it
        wild = [t for t in th if _wild(t)] + [e.get("spec") for e in allow if _wild(e.get("host"))]
        if wild:
            fails.append(f"wildcard entries {wild}: egress_proxy._allowed has no glob, so the proxy "
                         f"admits nothing for them while Harbor's sidecar admits every subdomain -- the "
                         f"two sides cannot be under one rule; name the exact hosts on both")
        missing = [t for t in th if not _admitted(t, allow)]
        if missing:
            fails.append(f"run_policy grants tool_hosts the proxy did not admit: {missing}")
        beyond = [e for e in allow
                  if not _is_ip(e.get("host")) and str(e.get("host")).lower() not in th]
        if bb:
            extra = [e.get("spec") for e in beyond if str(e.get("host")).lower() != bb]
        elif len(beyond) == 1:
            # No backbone declared and one entry beyond the grant: that is presumably the model
            # endpoint. Not a contradiction, so undecided rather than an accusation.
            extra = []
            notes.append(f"the one allow entry beyond tool_hosts, {beyond[0].get('spec')}, is "
                         f"presumably the backbone; pass --model-host (or start the proxy with "
                         f"--allow-from-env) to decide")
        else:
            extra = [e.get("spec") for e in beyond]     # two or more: at most one is the gateway
        if extra:
            fails.append(f"the allowlist admits hosts the policy does not grant: {extra}"
                         + ("" if bb else " (at most one of them can be the undeclared backbone)"))
        elif th:
            notes.append(f"allowlist = {len(th)} tool_hosts + backbone, exact. NOTE the proxy admits "
                         f"subdomains of each bare entry where the sidecar admits the bare line only "
                         f"(gost addrMatcher); the attempts log says whether that widened this run")

    cidrs = rec.get("client_cidrs") or []
    notes.append(f"clients: loopback{' + ' + ', '.join(cidrs) if cidrs else ' only'}; "
                 f"listen {rec.get('listen')}; pid {rec.get('pid')} started {rec.get('started_utc')}")
    ok = False if fails else (None if undecided else True)
    return ok, fails, notes


def network(egress_log, web_mode, model_host=None, policy_log=None, tool_hosts=None):
    """Was the SOTA agent under the SAME network rule as the coding agent, and can the run show it?

    THE ASYMMETRY THIS EXISTS FOR. The coding agent runs in a container whose egress the Harbor
    sidecar polices from the benchmark's `web_mode`. A purpose-built agent run from its own
    environment on the host has no container and no policy at all, so on a `web_mode: none`
    benchmark the two sides would be under opposite rules: one sealed to the model endpoint, the
    other on the open internet. Whichever way that runs, it is not a difference the benchmark
    measures. Agents with tool libraries reach public databases and their authors' own services,
    and where a benchmark's gold answers are a public dataset file, an open network is a route to
    the answer key rather than to the answer.

    TWO ARTIFACTS, TWO HALVES OF THE RULE. `egress_log` (egress.jsonl) is one object per attempt
    and shows what was REACHED; it cannot show what would have been refused, so on its own it
    proves the allow half only. The proxy also writes `egress.policy.jsonl` beside it: the policy
    as RESOLVED (mode, every allow and deny entry with its port pin, the client CIDRs, which hosts
    are loopback-only), fsynced before the first connection. That is the deny half: what a run
    could not have fetched (on a closed row everything beyond the grant; on an open_web row the
    hosts it was told to deny) becomes a fact of the run instead of a re-reading of its launching
    script. This gate reads both, names both, and holds the record
    against what the benchmark's run_policy implies (see _policy_gate).

    NO LOG IS A FAILURE, not a pass: an unproxied run is one where nothing was watching. NO POLICY
    RECORD IS UNDECIDED, not a pass either: without the record the deny half is a claim about the
    launching script, and the gate says so rather than passing it. On an `open_web` benchmark the
    attempts are reported rather than refused, because there the reaching is allowed and the
    record is the point.

    WHOSE RULE DECIDES "GRANTED". The question on a closed benchmark is whether the coding agent
    could have reached what the SOTA agent reached, so the grant is read with the SIDECAR's
    matcher (_sidecar_admits: a bare tool_host is exact) and not the proxy's (a bare entry admits
    its subdomains). A host that got in only through the proxy's suffix rule is reported as its
    own failure, because that is access one side had and the other did not; when nothing did, the
    gate says so, so the asymmetry between the two matchers is on the record either way.
    """
    if not egress_log or not Path(egress_log).is_file():
        return False, ("no egress log -- the agent ran with nothing watching its network. "
                       "Re-run it behind egress_proxy.py; an unwatched run cannot be compared "
                       "to a container whose egress was policed.")
    policy_log = policy_log or str(Path(egress_log).resolve().parent / POLICY_LOG_NAME)
    recs = _read_policy(policy_log)
    live, _dead = _starts(recs)
    rec = (live or recs)[-1] if recs else {}          # the last start that BOUND is the one that served
    allow_rows = [e for e in rec.get("allow") or [] if isinstance(e, dict)]
    tool_hosts = [_proxy_entry(str(t))[0] for t in tool_hosts or []]   # host part, as the proxy parses it
    backbone = (model_host or rec.get("gateway_from_env") or "").lower()

    # --- the attempts: one object per attempt, with the flags the proxy sets (denied, meter_only,
    #     refused_client, connect_error).
    reached, denied, refused, bypass, bad_clients, unreachable = (Counter() for _ in range(6))
    ports = {}                                        # reached host -> the ports it was reached on
    for line in Path(egress_log).read_text(errors="ignore").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not isinstance(r, dict):
            continue
        if r.get("refused_client"):
            bad_clients[str(r.get("client"))] += 1
            continue
        if r.get("host") is None:
            continue
        host = str(r["host"]).lower()
        if r.get("connect_error"):
            unreachable[host] += 1
        elif r.get("allowed"):
            reached[host] += 1
            ports.setdefault(host, set()).add(r.get("port"))
        elif r.get("denied"):
            denied[host] += 1
        elif r.get("meter_only"):
            bypass[(host, str(r.get("client")))] += 1
        else:
            refused[host] += 1

    ip_services = [e for e in allow_rows if _is_ip(e.get("host")) and e.get("port") is not None]

    def granted(h):
        """Could the coding agent have reached h? Its sidecar gets the model endpoint plus
        tool_hosts and matches a bare line exactly. An IP:PORT service admits that port only on
        the SOTA agent's jail (harbor_sandbox.sh); Harbor's own task config rejects host:port
        grants, so the coding agent never holds one and IP:PORT entries are exempt from this grant
        comparison (reported, not compared)."""
        return ((backbone and h == backbone)
                or any(_sidecar_admits(h, t) for t in tool_hosts)
                or (h in ports and all(_admitted(h, ip_services, p) for p in ports[h])))

    def proxy_widened(h):
        """Reached through egress_proxy's suffix rule on a bare tool_host or backbone entry, which
        the sidecar's exact line refuses: access the SOTA agent had and the coding agent did not."""
        return ((backbone and _same_or_sub(h, backbone) and h != backbone)
                or any(_same_or_sub(h, t) and h != t for t in tool_hosts if not _wild(t)))

    e_fails, e_notes, e_undecided = [], [], False
    if web_mode in OPEN_MODES:
        top = [f"{h} x{n}" for h, n in reached.most_common(6)]
        e_notes.append(f"reached {len(reached)} host(s): {top} (recorded, not restricted)")
        if denied:
            e_notes.append("deny list exercised: " + ", ".join(f"{h} refused x{n}" for h, n in denied.most_common(5)))
    else:
        off = sorted(h for h in reached if not granted(h))
        widened = [h for h in off if proxy_widened(h)]
        rest = [h for h in off if h not in widened]
        if widened:
            e_fails.append(f"the SOTA agent reached {widened[:6]}: subdomain(s) of a granted host that "
                           f"egress_proxy admits by suffix and Harbor's sidecar does not (a bare "
                           f"allowlist line is exact in gost's addrMatcher), so the coding agent could not "
                           f"reach them -- grant the exact host on both sides or on neither")
        if rest and not backbone and len(rest) == 1:
            # The backbone was never declared, and exactly one reached host is unexplained: it is
            # presumably the model endpoint. Undecided, not an accusation.
            e_undecided = True
            e_notes.append(f"reached {sorted(reached)}; {rest[0]} is beyond tool_hosts with the backbone "
                           f"undeclared and may be the gateway -- pass --model-host (or start the proxy "
                           f"with --allow-from-env) to decide")
        elif rest:
            e_fails.append(f"the SOTA agent reached {rest[:6]} beyond its backbone"
                           f"{' and tool_hosts' if tool_hosts else ''}: either the benchmark is not closed "
                           f"and its web_mode is wrong, or this run had access the coding agent did not"
                           + ("" if backbone else " (backbone undeclared: at most one of these can be "
                                                  "the gateway)"))
        if not off:
            e_notes.append(f"reached only {sorted(reached) or 'nothing'} "
                           f"({'exact tool_hosts + backbone, as the sidecar admits them' if tool_hosts else 'the backbone'})")
        if denied or refused:
            what = Counter(); what.update(denied); what.update(refused)
            e_notes.append(f"{sum(what.values())} attempt(s) refused: {sorted(what)[:5]} -- read these; "
                           f"what a system reaches for when closed says what it does when open")
    if bypass:
        e_notes.append(f"{sum(bypass.values())} attempt(s) to reach the backbone PAST the meter were "
                       f"refused ({sorted(set(bypass))[:3]}): those calls were never served, so a jail "
                       f"whose client dialled the gateway directly ran short of its own calls")
    if bad_clients:
        e_notes.append(f"{sum(bad_clients.values())} connection(s) from clients outside the CIDRs "
                       f"refused: {dict(bad_clients)}")
    if unreachable:
        e_notes.append(f"{sum(unreachable.values())} admitted attempt(s) failed to connect upstream: "
                       f"{sorted(unreachable)[:4]}")

    # --- the policy record
    if recs:
        p_ok, p_fails, p_notes = _policy_gate(recs, web_mode, backbone, tool_hosts, egress_log)
        head = f"policy {policy_log} ({len(recs)} record(s))"
    else:
        p_ok, p_fails = None, []
        p_notes = [f"NO POLICY RECORD at {policy_log}: the proxy that ran did not write one "
                   f"(or --policy-log is wrong). What it would have refused is not provable "
                   f"from this run, only from its launching script"]
        head = f"policy {policy_log} (MISSING)"

    ok = False if (e_fails or p_ok is False) else (None if (p_ok is None or e_undecided) else True)
    lines = [f"web_mode={web_mode}; attempts {egress_log}; {head}"]
    lines += ["FAIL " + l for l in e_fails + p_fails]
    lines += p_notes + e_notes
    return ok, "\n                ".join(lines)


# --------------------------------------------------------------------------- #
# metric
# --------------------------------------------------------------------------- #

def metric(raw_values, golds, tol, reported=None):
    """Rescore the agent's RAW outputs with our tolerance.

    Never read an agent's summary line. An agent may print accuracy at tolerances looser
    than the one its own paper states, and the difference is not rounding: a RELATIVE
    eps of 1e-2 passes a 0.03% error, so a plainly wrong optimisation objective is
    marked correct.
    """
    hits = 0
    graded = 0
    for v, g in zip(raw_values, golds):
        try:
            fv, fg = float(v), float(g)
        except (TypeError, ValueError):
            continue
        graded += 1
        if abs(fv - fg) <= tol * max(1.0, abs(fg)):
            hits += 1
    if graded == 0:
        return None, "nothing gradeable in the raw outputs"
    got = hits / graded
    detail = f"{hits}/{graded} = {got:.4f} at tol={tol:g}"
    if reported is not None and abs(got - reported) > 1e-9:
        return True, (detail + f" -- NOTE the agent reported {reported:.4f}; "
                               f"report ours, and say which tolerance each used")
    return True, detail


# --------------------------------------------------------------------------- #

def _load(p):
    t = Path(p)
    return t.read_text(errors="ignore") if t.is_file() else "".join(
        f.read_text(errors="ignore") for f in t.rglob("*") if f.is_file())


def _selftest():
    """Synthetic runs the network gate must judge correctly: `gates.py --selftest`, exit 0 on all
    pass. The cases cover the defects this gate is easy to get wrong (the direction of the
    answer-key test, a bind_error across proxy starts, the sidecar's exact match), and are kept so
    the next change to the gate is held against them. Each case is one (policy record(s), attempts
    log) pair written to a temp dir and removed afterwards. No network, no proxy, no model call."""
    import shutil
    import tempfile
    GW = "model-endpoint.example.com"
    root = tempfile.mkdtemp(prefix="gates_selftest_")

    def rec(mode="allowlist", allow=(), deny=(), gw=GW, pid=1, bind_error=None, exempt=True,
            cidrs=("172.17.0.0/16",)):
        def rows(specs):
            out = []
            for s in specs:
                h, p = _proxy_entry(s)
                out.append({"spec": s, "host": h, "port": p, "matches_subdomains": True,
                            "loopback_only": bool(gw) and h == gw})
            return out
        return {"event": "policy", "mode": mode, "allow": rows(list(allow) + ([gw] if gw else [])),
                "deny": rows(deny), "gateway_from_env": gw, "loopback_only_hosts": [gw] if gw else [],
                "client_cidrs": list(cidrs), "bind_error": bind_error, "pid": pid,
                "started_utc": "2000-01-01T00:00:00Z", "listen": ["127.0.0.1:1"], "log": None,
                "loopback_client_exempt": exempt}

    def A(h, port=443, **k):
        return {"host": h, "port": port, "method": "CONNECT", "allowed": True, "client": "172.17.0.5", **k}

    def run(web_mode, recs, attempts, tool_hosts=(), model_host=None, other_log=False):
        d = tempfile.mkdtemp(dir=root)
        eg = os.path.join(d, "egress.jsonl")
        with open(eg, "w") as f:
            for a in attempts:
                f.write(json.dumps(a) + "\n")
        with open(os.path.join(d, POLICY_LOG_NAME), "w") as f:
            for r in recs:
                r = dict(r)
                r["log"] = os.path.join(d, "other.jsonl") if other_log else eg
                f.write(json.dumps(r) + "\n")
        return network(eg, web_mode, model_host, tool_hosts=list(tool_hosts))

    HF = "huggingface.co is ADMITTED by the allowlist"
    cases = [
        # (name, want ok, must contain, must not contain, runner)
        ("1 allow entry is a subdomain of a granted tool_host", False,
         ["tool_hosts the proxy did not admit", "sidecar does not"], [],
         lambda: run("none", [rec(allow=["eutils.ncbi.nlm.nih.gov"])],
                     [A("eutils.ncbi.nlm.nih.gov"), A(GW)], ["ncbi.nlm.nih.gov"])),
        ("2 allow entry broader than the granted tool_host", False,
         ["admits hosts the policy does not grant: ['ncbi.nlm.nih.gov']"], [],
         lambda: run("none", [rec(allow=["ncbi.nlm.nih.gov"])], [A(GW)], ["eutils.ncbi.nlm.nih.gov"])),
        ("3 bind_error start, then a good retry", True,
         ["died at bind", "pid(s) [2]"], ["never came up", "a resume"],
         lambda: run("none", [rec(pid=1, bind_error="OSError: addr in use"), rec(pid=2)], [A(GW)])),
        ("4 allow_all on a closed row", False, ["implies mode allowlist"], [],
         lambda: run("none", [rec(mode="allow_all", deny=["huggingface.co", "hf.co"])], [A(GW)])),
        ("5 evilhuggingface.co on a closed row (dot boundary)", True,
         ["huggingface.co not on the allowlist"], [HF],
         lambda: run("none", [rec(allow=["evilhuggingface.co"])], [A(GW)], ["evilhuggingface.co"])),
        ("6 datasets-server.huggingface.co admitted on a closed benchmark", False,
         [HF + " (['datasets-server.huggingface.co'])"], ["huggingface.co not on the allowlist"],
         lambda: run("none", [rec(allow=["datasets-server.huggingface.co"])], [A(GW)],
                     ["datasets-server.huggingface.co"])),
        ("7 connect_error and denied rows", True,
         ["failed to connect upstream", "attempt(s) refused"], ["FAIL"],
         lambda: run("none", [rec()], [A(GW), dict(A("huggingface.co"), allowed=False, denied=True),
                                       dict(A("api.x.org"), connect_error="gaierror")])),
        ("8 open_web with a meter_only bypass attempt", True, ["PAST the meter"], ["FAIL"],
         lambda: run("open_web", [rec(mode="allow_all", deny=["huggingface.co", "hf.co"])],
                     [A("google.serper.dev"), dict(A(GW), allowed=False, meter_only=True)])),
        ("9 loopback_client_exempt=false", False, ["loopback_client_exempt is not true"], [],
         lambda: run("none", [rec(exempt=False)], [A(GW)])),
        ("10 --model-host differs from the record's gateway", False, ["is not loopback-only"], [],
         lambda: run("none", [rec()], [A(GW)], model_host="other-gateway.example.com")),
        ("11 host:port forms on either side", True, ["allowlist = 2 tool_hosts + backbone"], ["FAIL"],
         lambda: run("none", [rec(allow=["rest.uniprot.org", "api.x.org:443"])], [A(GW)],
                     ["rest.uniprot.org:443", "api.x.org"])),
        ("12 backbone undeclared, one unexplained reached host", None,
         ["may be the gateway", "backbone unknown"], ["FAIL"],
         lambda: run("none", [rec(gw=None, allow=["rest.uniprot.org"])],
                     [A("rest.uniprot.org"), A(GW)], ["rest.uniprot.org"])),
        ("13 allow cdn-lfs.huggingface.co, empty tool_hosts", False,
         [HF + " (['cdn-lfs.huggingface.co'])"], ["huggingface.co not on the allowlist"],
         lambda: run("none", [rec(allow=["cdn-lfs.huggingface.co"])], [A("cdn-lfs.huggingface.co"), A(GW)])),
        ("14 bare IP allow entry", False, ["pin them as IP:PORT"], [],
         lambda: run("none", [rec(allow=["172.17.0.1"])], [A(GW)])),
        ("15 IP:PORT allow entry reached on that port", True,
         ["host-side services admitted (IP:PORT): ['127.0.0.2:8900']"], ["FAIL"],
         lambda: run("none", [rec(allow=["127.0.0.2:8900", "rest.uniprot.org"])],
                     [A(GW), A("127.0.0.2", 8900)], ["rest.uniprot.org"])),
        ("16 good start, then a resume that died at bind", True,
         ["died at bind", "pid(s) [1]"], ["never came up"],
         lambda: run("none", [rec(pid=1), rec(pid=2, bind_error="OSError: [Errno 98] Address already in use")],
                     [A(GW)])),
        ("17 every start died at bind", False, ["never came up: 2 start(s)"], [],
         lambda: run("none", [rec(pid=1, bind_error="OSError: x"), rec(pid=2, bind_error="OSError: y")],
                     [A(GW)])),
        ("18 reached a subdomain of an exact tool_host", False,
         ["['eutils.ncbi.nlm.nih.gov']: subdomain(s) of a granted host", "sidecar does not"], [],
         lambda: run("none", [rec(allow=["ncbi.nlm.nih.gov"])], [A("eutils.ncbi.nlm.nih.gov"), A(GW)],
                     ["ncbi.nlm.nih.gov"])),
        ("19 reached exactly the tool_host (the asymmetry named, not failed)", True,
         ["exact tool_hosts + backbone, as the sidecar admits them", "gost addrMatcher"], ["FAIL"],
         lambda: run("none", [rec(allow=["ncbi.nlm.nih.gov"])], [A("ncbi.nlm.nih.gov"), A(GW)],
                     ["ncbi.nlm.nih.gov"])),
        ("20 backbone undeclared, two unexplained reached hosts", False,
         ["at most one of these can be the gateway"], [],
         lambda: run("none", [rec(gw=None, allow=["rest.uniprot.org"])],
                     [A("rest.uniprot.org"), A(GW), A("google.serper.dev")], ["rest.uniprot.org"])),
        ("21 IP:PORT allow entry, reached on another port", False, ["beyond its backbone"], [],
         lambda: run("none", [rec(allow=["127.0.0.2:8900"])], [A(GW), A("127.0.0.2", 5432)])),
        ("22 hf subdomain listed but a deny row covers it (deny wins)", True,
         ["listed (['cdn-lfs.huggingface.co']) but each entry is denied"], [HF],
         lambda: run("none", [rec(allow=["cdn-lfs.huggingface.co"], deny=["cdn-lfs.huggingface.co"])],
                     [A(GW)], ["cdn-lfs.huggingface.co"])),
        ("23 wildcard tool_host: the proxy has no glob", False, ["no glob"], [],
         lambda: run("none", [rec(allow=["*.example.com"])], [A(GW)], ["*.example.com"])),
        ("24 two starts that bound, identical policy", True, ["a resume"], ["FAIL"],
         lambda: run("none", [rec(pid=1), rec(pid=2)], [A(GW)])),
        ("25 two starts that bound, different policies", False, ["DIFFERENT enforced policies"], [],
         lambda: run("none", [rec(pid=1), rec(pid=2, allow=["api.x.org"])], [A(GW)])),
        ("26 open_web without the answer-key deny", True, ["huggingface.co reachable (open web, not denied)"],
         ["FAIL"],
         lambda: run("open_web", [rec(mode="allow_all")], [A("google.serper.dev")])),
        ("27 policy record belongs to another log", False, ["belongs to log"], [],
         lambda: run("none", [rec()], [A(GW)], other_log=True)),
        ("28 backbone undeclared, one allow entry beyond tool_hosts (policy side undecided)", None,
         ["is presumably the backbone"], ["FAIL"],
         lambda: run("none", [rec(gw=None, allow=["rest.uniprot.org", GW])], [A("rest.uniprot.org")],
                     ["rest.uniprot.org"])),
        ("29 no policy record at all", None, ["NO POLICY RECORD"], ["FAIL"],
         lambda: (lambda d: (lambda eg: (open(eg, "w").write(json.dumps(A(GW)) + "\n"),
                                         network(eg, "none", GW))[1])(os.path.join(d, "egress.jsonl")))
                 (tempfile.mkdtemp(dir=root))),
    ]
    matcher = [
        (_sidecar_admits("a.example.com", "example.com"), False, "sidecar: bare line is exact"),
        (_sidecar_admits("example.com", "example.com"), True, "sidecar: bare line matches itself"),
        (_sidecar_admits("a.example.com", "*.example.com"), True, "sidecar: *. matches a subdomain"),
        (_sidecar_admits("a.b.example.com", "*.example.com"), True, "sidecar: *. matches a deeper subdomain"),
        (_sidecar_admits("example.com", "*.example.com"), False, "sidecar: *. does not match the apex"),
        (_sidecar_admits("xexample.com", "*.example.com"), False, "sidecar: *. is dot-bounded"),
        (_same_or_sub("a.example.com", "example.com"), True, "proxy: bare entry admits a subdomain"),
        (_same_or_sub("evilhuggingface.co", "huggingface.co"), False, "proxy: dot boundary"),
    ]
    failed = 0
    for got, want, label in matcher:
        okk = got is want
        failed += not okk
        print(f"  {'PASS' if okk else 'FAIL'}  {label} (got {got}, want {want})")
    try:
        for name, want, must, mustnot, fn in cases:
            ok, detail = fn()
            problems = []
            if ok is not want:
                problems.append(f"verdict {ok!r}, want {want!r}")
            problems += [f"missing {s!r}" for s in must if s not in detail]
            problems += [f"contains {s!r}" for s in mustnot if s in detail]
            failed += bool(problems)
            print(f"  {'PASS' if not problems else 'FAIL'}  {name}" + ("" if not problems else
                  "\n          " + "; ".join(problems) + "\n          " + detail.replace("\n", "\n          ")))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n  gates self-test: {len(cases) + len(matcher) - failed}/{len(cases) + len(matcher)} pass")
    return 1 if failed else 0


def main():
    if "--selftest" in sys.argv[1:]:
        return _selftest()
    ap = argparse.ArgumentParser(description="Post-run gates for a run of a purpose-built agent.")
    ap.add_argument("--selftest", action="store_true",
                    help="Run the network gate's synthetic cases and exit (no other argument needed).")
    ap.add_argument("--system", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--log", required=True, help="Run log file or directory.")
    ap.add_argument("--expect-model", required=True)
    ap.add_argument("--pairs", help="JSON [[our_id, our_gold, their_id, their_gold], ...]")
    ap.add_argument("--raw", help="JSON {\"values\": [...], \"golds\": [...]}")
    ap.add_argument("--egress-log", help="JSONL from egress_proxy.py for this run.")
    ap.add_argument("--policy-log", help=f"The proxy's resolved-policy record for this run "
                                         f"(default: {POLICY_LOG_NAME} beside --egress-log).")
    ap.add_argument("--web-mode", help="The benchmark's web_mode, from its run_policy.json "
                                       "(read from --run-policy when omitted).")
    ap.add_argument("--run-policy", help="The benchmark's run_policy.json: supplies web_mode and "
                                         "tool_hosts, the grant the allowlist is held against.")
    ap.add_argument("--model-host", help="Host of the model endpoint, which is always allowed "
                                         "(default: the gateway the policy record names).")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--reported", type=float, default=None)
    a = ap.parse_args()

    text = _load(a.log)
    results = []
    if a.pairs:
        results.append(("alignment", *alignment(json.loads(a.pairs))))
    results.append(("backbone", *backbone(text, a.expect_model)))
    results.append(("scaffold", *scaffold(text, a.system)))
    web_mode, tool_hosts = a.web_mode, []
    if a.run_policy:
        pol = json.loads(Path(a.run_policy).read_text(encoding="utf-8"))
        web_mode = web_mode or pol.get("web_mode")
        tool_hosts = list(pol.get("tool_hosts") or [])
    if web_mode:
        results.append(("network", *network(a.egress_log, web_mode, a.model_host,
                                             policy_log=a.policy_log, tool_hosts=tool_hosts)))
    if a.raw:
        d = json.loads(a.raw)
        results.append(("metric", *metric(d["values"], d["golds"], a.tol, a.reported)))

    print(f"  {a.system} on {a.benchmark}")
    failed = unknown = 0
    for name, ok, detail in results:
        mark = "ok  " if ok else ("FAIL" if ok is False else "?   ")
        if ok is False:
            failed += 1
        elif ok is None:
            unknown += 1
        print(f"    {mark} {name:10s} {detail}")

    if failed:
        print(f"\n  {failed} gate(s) failed. This run's number must not be reported.")
        return 2
    if unknown:
        print(f"\n  {unknown} gate(s) could not decide. A number is only as good as the "
              f"checks that could have refused it.")
        return 1
    print("\n  all gates pass.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
