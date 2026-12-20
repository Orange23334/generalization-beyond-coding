"""Emit the SF_PROFILES JSON that pins every SearchOS role to the comparison's two models.

Three modes; none of them makes a model call:

    searchos_sf_profiles.py                 one compact JSON object on stdout; the caller does
                                            ``export SF_PROFILES="$(...)"``
    searchos_sf_profiles.py --map           the per-ROLE map (role -> profile, model, effort,
                                            max_tokens), for the run record. No api_base: that is
                                            the run's meter and differs between host and sandbox.
    searchos_sf_profiles.py --verify [--expect MAP.json]
                                            resolve every role THROUGH settings with the
                                            SF_PROFILES that is actually in the environment, print
                                            the map, and refuse unless it matches --expect and
                                            every invariant below holds.

Run from inside the SearchOS clone (cwd must be the repository root so that ``searchos`` imports),
with ``OPENAI_BASE_URL`` already pointing at this run's usage meter -- except for ``--map``, which
needs no endpoint and is therefore usable on the host before a meter exists.

TWO MODELS, AND WHERE THE SPLIT COMES FROM. Upstream does NOT run one model. Its paper
(arXiv 2607.15257): "We use GLM-5 as the backbone for the agent roles and Qwen3.5-35B-A3B for
Evidence Extraction." The repository says the same thing twice:

  * ``searchos/config/profiles.py`` binds extraction, alias_resolver and skill_runtime to the
    ``qwen3.5-35b`` profile and synthesis to ``qwen3.5-synthesis`` -- both Qwen3.5-35B-A3B --
    while the other seven roles take a GLM-5 profile.
  * ``searchos/config/providers.py`` puts those same four roles in the ``fast`` and ``synthesis``
    tiers and gives exactly those two tiers ``fast_model``; its comment says judge and reformat
    stay on the main model because grading and table export are precision-sensitive.

So the four roles upstream runs on its small model run on SMALL_MODEL, and the other seven on
BACKBONE_MODEL, the model the coding agent runs on. The set is DERIVED from the clone two
independent ways (by profile model, and by provider-preset tier) and then checked against the
pinned four; any disagreement refuses, so an upstream edit cannot quietly widen what runs on the
small model.

SYNTHESIS IS IN THE SET AND MAKES NO CALL HERE. ``eval/runner.py`` builds every session with
``skip_synthesis=True``, and ``searchos/harness/session.py`` then exports the eval table instead of
calling ``_harness_synthesize``, the only use of the synthesis model. The role is bound (and
therefore mapped, as upstream binds it) but under ``eval.run`` it is never called.

Fields, and why each is what it is:

  model          two values only: SEARCHOS_BACKBONE (default BACKBONE_MODEL) and
                 SEARCHOS_SMALL_BACKBONE (default SMALL_MODEL). Setting SEARCHOS_SMALL_BACKBONE to
                 the same value as SEARCHOS_BACKBONE puts the whole system on one model.
  provider       openai_compatible -- NEVER "anthropic". config/models.py constructs ChatAnthropic
                 for that value and langchain_anthropic is a core dependency, so an anthropic
                 profile is a working call to another vendor, not an error.
  api_base       the meter. A hand-written SF_PROFILES in the clone's ``.env`` with the endpoint's
                 own URL would bypass the usage meter (cost reads zero) and get no bytes through
                 the network sandbox. The base is only known once the meter has a port, so the
                 JSON is built at launch time. python-dotenv's ``load_dotenv`` defaults to
                 ``override=False``, so an SF_PROFILES exported before ``eval.run`` starts wins over
                 one in ``.env``.
  api_key_env    OPENAI_API_KEY for every profile. Upstream's extraction profiles read
                 SF_EXTRACTION_API_KEY and the opus profile reads SF_OPUS_API_KEY; neither is set
                 inside the sandbox, and a profile with an unset key env fails at call time.
  temperature    None -- "omit temperature entirely", the ProviderPreset.temperature_ok=False case.
                 The backbone's endpoint answers 400 on any temperature but its default, and the
                 small model answers 400 on temperature 0 as well.
  max_tokens     kept per profile: reformat needs 65536 to emit a 600-row table verbatim.
  rpm / tpm      kept as upstream sets them (90 rpm on every builtin profile). Upstream throttles
                 itself per (api_base, model, api_key_env).
  thinking_style "none" -- the extra_body thinking switches are vendor-specific and the endpoint
                 rejects unknown parameters.
  extra          use_responses_api: the backbone refuses function tools on /chat/completions.
                 reasoning_effort: SEARCHOS_REASONING_EFFORT, where unset and empty both mean
                 medium, always sent. With use_responses_api, langchain-openai puts the constructor
                 kwarg on the wire as ``reasoning: {"effort": "medium"}``.

WHY IT ENUMERATES RATHER THAN LISTS. ``builtin_profiles()`` is the set of profiles the 11 roles in
``ROLE_NAMES`` are bound to by ``builtin_roles()``. Enumerating it means a profile added upstream
cannot quietly keep its own vendor: every name that exists gets repointed, and the script refuses
if any role is unbound or bound to a name it did not emit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse

# The four roles that run on the small model: the ones upstream binds to Qwen3.5-35B-A3B.
# DERIVED below as well; this is the value the derivation must agree with.
SMALL_ROLES_PINNED = frozenset({"extraction", "alias_resolver", "skill_runtime", "synthesis"})

DEFAULT_BACKBONE = os.environ.get("BACKBONE_MODEL", "gpt-5.6-sol")
DEFAULT_SMALL_BACKBONE = os.environ.get("SMALL_MODEL", "gpt-5.6-luna")

VALID_EFFORTS = ("low", "medium", "high")


def _fail(msg: str) -> int:
    print(f"refusing: {msg}", file=sys.stderr)
    return 3


def _effort() -> str:
    """The pinned reasoning effort. Unset or empty means medium."""
    return os.environ.get("SEARCHOS_REASONING_EFFORT", "").strip() or "medium"


def _backbones() -> tuple[str, str]:
    big = os.environ.get("SEARCHOS_BACKBONE", "").strip() or DEFAULT_BACKBONE
    small = os.environ.get("SEARCHOS_SMALL_BACKBONE", "").strip() or DEFAULT_SMALL_BACKBONE
    return big, small


def _is_meter(base: str) -> bool:
    """Whether ``base`` is a local usage meter: loopback, the Docker bridge (DOCKER_BRIDGE_IP, or
    the address the metering layer bound, PROXY_SANDBOX_BIND), or a host named in
    SEARCHOS_METER_HOSTS (comma-separated). The meter is the only endpoint a run may be given;
    the model endpoint itself must not appear in a profile."""
    host = (urllib.parse.urlsplit(base).hostname or "").lower()
    allowed = {"127.0.0.1", "localhost", "host.docker.internal",
               os.environ.get("DOCKER_BRIDGE_IP", "172.17.0.1"),
               os.environ.get("PROXY_SANDBOX_BIND", "127.0.0.1")}
    allowed |= {h.strip().lower() for h in os.environ.get("SEARCHOS_METER_HOSTS", "").split(",") if h.strip()}
    return host in allowed


def _small_roles() -> tuple[set[str], set[str], str, str]:
    """The roles upstream runs on its small model, derived from the clone two ways.

    Returns (roles, small profile names, upstream big model, upstream small model). Raises
    ValueError with the reason when the two derivations disagree, or when either no longer matches
    SMALL_ROLES_PINNED.
    """
    from searchos.config.profiles import ROLE_NAMES, builtin_profiles, builtin_roles
    from searchos.config.providers import _ROLE_TIERS

    roles, profs = builtin_roles(), builtin_profiles()
    missing = [r for r in ROLE_NAMES if r not in roles or roles[r] not in profs]
    if missing:
        raise ValueError(f"roles with no usable profile binding upstream: {missing}")

    big_model = profs[roles["orchestrator"]].model      # "the agent roles" in the paper
    small_model = profs[roles["extraction"]].model      # "Evidence Extraction" in the paper
    if small_model == big_model:
        raise ValueError(
            "upstream no longer splits its models (orchestrator and extraction name the same "
            f"model {big_model!r}); the small-model tier was derived from a split that is gone"
        )

    by_model = {r for r in ROLE_NAMES if profs[roles[r]].model == small_model}
    # providers.py:393-397 -- only the fast and synthesis tiers take fast_model.
    by_tier = {r for r, tier in _ROLE_TIERS.items() if tier in ("fast", "synthesis")}
    if by_model != by_tier:
        raise ValueError(
            "upstream's two statements of the small-model set disagree: by profile model "
            f"{sorted(by_model)}, by preset tier {sorted(by_tier)}"
        )
    if by_model != set(SMALL_ROLES_PINNED):
        raise ValueError(
            f"upstream's small-model set is {sorted(by_model)}, this file pins "
            f"{sorted(SMALL_ROLES_PINNED)}; re-read upstream's paper and profiles before changing either"
        )
    return by_model, {roles[r] for r in by_model}, big_model, small_model


def build_profiles(base: str) -> tuple[dict, dict]:
    """(SF_PROFILES dict, role map). ``base`` is the api_base every profile gets."""
    from searchos.config.profiles import ROLE_NAMES, builtin_profiles, builtin_roles

    big, small = _backbones()
    effort = _effort()
    small_roles, small_profiles, up_big, up_small = _small_roles()

    upstream = builtin_profiles()
    profiles = {
        name: {
            "model": small if name in small_profiles else big,
            "provider": "openai_compatible",
            "api_base": base,
            "api_key_env": "OPENAI_API_KEY",
            "api_key_fallback": "",
            "temperature": None,
            "max_tokens": prof.max_tokens,
            "enable_thinking": False,
            "thinking_style": "none",
            "rpm": prof.rpm,
            "tpm": prof.tpm,
            "extra": {"use_responses_api": True, "reasoning_effort": effort},
        }
        for name, prof in upstream.items()
    }

    roles = builtin_roles()
    role_map = {
        role: {
            "profile": roles[role],
            "model": profiles[roles[role]]["model"],
            "upstream_model": upstream[roles[role]].model,
            "small_tier": role in small_roles,
            "reasoning_effort": effort,
            "max_tokens": profiles[roles[role]]["max_tokens"],
            "temperature": None,
        }
        for role in ROLE_NAMES
    }
    meta = {
        "backbone": big,
        "small_backbone": small,
        "upstream_backbone": up_big,
        "upstream_small_model": up_small,
        "small_roles": sorted(small_roles),
        "small_profiles": sorted(small_profiles),
        "reasoning_effort": effort,
        "profiles_bound_to_no_role": sorted(set(profiles) - {roles[r] for r in ROLE_NAMES}),
        "eval_never_calls": ["synthesis"],   # eval/runner.py builds sessions with skip_synthesis=True
    }
    return profiles, {"roles": role_map, "meta": meta}


def _check_common(big: str, small: str, effort: str) -> str | None:
    if effort not in VALID_EFFORTS:
        return (f"SEARCHOS_REASONING_EFFORT={effort!r} is not one of {VALID_EFFORTS}; "
                "unset or empty means medium")
    return None


def _check_map(role_map: dict, big: str, small: str, effort: str) -> str | None:
    """The invariant of the role map: only upstream's small-model set may be on the small model."""
    err = _check_common(big, small, effort)
    if err:
        return err
    for role, row in role_map.items():
        if row["model"] not in (big, small):
            return f"role {role!r} resolves to {row['model']!r}, which is neither backbone"
        if row["reasoning_effort"] != effort:
            return f"role {role!r} carries effort {row['reasoning_effort']!r}, not {effort!r}"
        if row["temperature"] is not None:
            return f"role {role!r} binds a temperature ({row['temperature']!r}); it must be omitted"
    if big != small:
        on_small = {r for r, row in role_map.items() if row["model"] == small}
        if on_small != set(SMALL_ROLES_PINNED):
            return (f"the small model {small!r} must carry exactly {sorted(SMALL_ROLES_PINNED)}; "
                    f"extra {sorted(on_small - set(SMALL_ROLES_PINNED))}, "
                    f"missing {sorted(set(SMALL_ROLES_PINNED) - on_small)}")
    return None


def _emit(args: argparse.Namespace) -> int:
    base = os.environ.get("OPENAI_BASE_URL", "").strip()
    if args.map and not base:
        # --map answers a question about roles, not about endpoints, so it runs before a meter
        # exists. The placeholder never reaches a profile that is used: --map prints no api_base.
        base = "http://map-only.invalid/v1"
    if not base:
        return _fail("OPENAI_BASE_URL is empty")
    if not args.map and not _is_meter(base):
        return _fail(f"OPENAI_BASE_URL is not a local usage meter: {base}")
    if os.environ.get("SF_PROVIDER", "").strip():
        # A preset replaces the builtin profile NAMES with tier names (main/judge/fast/...), so the
        # JSON below would add seven profiles nothing is bound to while the roles point at the
        # preset's vendor.
        return _fail("SF_PROVIDER is set; this configuration drives the builtin profiles")

    try:
        profiles, mapping = build_profiles(base)
    except ValueError as e:
        return _fail(str(e))

    big, small = _backbones()
    err = _check_map(mapping["roles"], big, small, _effort())
    if err:
        return _fail(err)

    print(json.dumps(mapping, indent=1, sort_keys=True) if args.map
          else json.dumps(profiles, separators=(",", ":")))
    return 0


def _verify(args: argparse.Namespace) -> int:
    """Resolve every role through the real Settings, with the environment as the sandbox has it."""
    if not os.environ.get("SF_PROFILES", "").strip():
        return _fail("SF_PROFILES is not in the environment; nothing to verify")
    base = os.environ.get("OPENAI_BASE_URL", "").strip()
    if not base or not _is_meter(base):
        return _fail(f"OPENAI_BASE_URL is not this run's meter: {base or '<unset>'}")

    from searchos.config.models import resolve_profile
    from searchos.config.profiles import ROLE_NAMES, builtin_profiles, builtin_roles

    upstream_roles, upstream_profiles = builtin_roles(), builtin_profiles()
    big, small = _backbones()
    effort = _effort()
    live: dict = {}
    for role in ROLE_NAMES:
        prof = resolve_profile(role)      # settings.roles -> settings.profiles, as the run does
        extra = dict(prof.extra or {})
        live[role] = {
            "profile": upstream_roles[role],
            "model": prof.model,
            "upstream_model": upstream_profiles[upstream_roles[role]].model,
            "small_tier": prof.model == small and big != small,
            "reasoning_effort": extra.get("reasoning_effort")
            or (extra.get("reasoning") or {}).get("effort"),
            "max_tokens": prof.max_tokens,
            "temperature": prof.temperature,
            "api_base": prof.api_base,
            "api_key_env": prof.api_key_env,
            "provider": prof.provider,
            "use_responses_api": bool(extra.get("use_responses_api")),
        }

    for role, row in live.items():
        if row["api_base"] != base:
            return _fail(f"role {role!r} resolves to api_base {row['api_base']!r}, not the meter {base!r}")
        if row["provider"] != "openai_compatible":
            return _fail(f"role {role!r} resolves to provider {row['provider']!r}")
        if row["api_key_env"] != "OPENAI_API_KEY":
            return _fail(f"role {role!r} reads key env {row['api_key_env']!r}, which is unset here")
        if not row["use_responses_api"]:
            return _fail(f"role {role!r} would call /chat/completions, where the backbone refuses function tools")
    err = _check_map(live, big, small, effort)
    if err:
        return _fail(err)

    if args.expect:
        with open(args.expect, encoding="utf-8") as fh:
            expect = json.load(fh)["roles"]
        fields = ("profile", "model", "upstream_model", "small_tier", "reasoning_effort",
                  "max_tokens", "temperature")
        diff = {
            r: {"expected": {f: expect.get(r, {}).get(f) for f in fields},
                "live": {f: live[r][f] for f in fields}}
            for r in live
            if any(expect.get(r, {}).get(f) != live[r][f] for f in fields)
        }
        if diff or set(expect) != set(live):
            print(json.dumps(diff or {"roles_expected": sorted(expect),
                                      "roles_live": sorted(live)}, indent=1), file=sys.stderr)
            return _fail("the role map inside the sandbox is not the map recorded before the run")

    # The human listing goes to STDERR so stdout stays a clean JSON document the caller redirects
    # into the run directory; inside the sandbox stderr goes to the run log, where a reader looks first.
    print("[sandbox] profiles pinned to (role -> profile -> model @ effort), resolved through settings:",
          file=sys.stderr)
    for role, row in sorted(live.items(), key=lambda kv: (not kv[1]["small_tier"], kv[0])):
        print(f"[sandbox]   {role:<15} {row['profile']:<18} {row['model']:<26} "
              f"effort={row['reasoning_effort']} max_tokens={row['max_tokens']} "
              f"temperature={row['temperature']}", file=sys.stderr)
    print(f"[sandbox]   matches the recorded map: {bool(args.expect)}"
          f"{' (' + args.expect + ')' if args.expect else ' -- NO --expect WAS GIVEN'}",
          file=sys.stderr)

    print(json.dumps({"roles": live,
                      "meta": {"backbone": big, "small_backbone": small,
                               "reasoning_effort": effort, "api_base": base,
                               "expect_file": args.expect or ""}},
                     indent=1, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--map", action="store_true",
                    help="print the per-role map instead of SF_PROFILES")
    ap.add_argument("--verify", action="store_true",
                    help="resolve the roles through settings using the SF_PROFILES in the environment")
    ap.add_argument("--expect", default="", help="with --verify: the role map recorded before the run")
    args = ap.parse_args(argv)
    if args.verify and args.map:
        return _fail("--map and --verify are different questions; ask one")
    return _verify(args) if args.verify else _emit(args)


if __name__ == "__main__":
    sys.exit(main())
