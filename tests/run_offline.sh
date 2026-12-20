#!/usr/bin/env bash
# Run every offline test of the repository: no network, no model call, no Docker.
#
#     tests/run_offline.sh              every test module: one line each, then a total
#     tests/run_offline.sh -v           also print the output of each module
#     tests/run_offline.sh PATTERN      only the modules whose path contains PATTERN
#
# The script can be started from any folder. It uses pytest when the interpreter has it and the
# standard library's unittest otherwise (RUN_OFFLINE_RUNNER=unittest forces unittest). PYTHON names
# the interpreter (default python3).
#
# A test module is a file `test_*.py` under tests/, monitor/, compare/, explain/, benchmarks/ or
# sota_agents/. Every module runs in a process of its own with the repository on PYTHONPATH. The
# settings of .env.example are removed from the environment of the tests (credentials and endpoints
# included), the work root is a temporary folder, and the proxy variables point at a closed loopback
# port, so a test that tried to leave the machine would fail at once. SOTA_NONCONFORMING_OUT and
# MBT_OUT are options of single tests and are kept.
#
# Exit status: 0 when every module passes, 1 when a module fails, 2 when no module was found.
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2

VERBOSE=0
PATTERN=""
for arg in "$@"; do
  case "$arg" in
    -v|--verbose) VERBOSE=1 ;;
    -h|--help) sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) PATTERN="$arg" ;;
  esac
done

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || { echo "run_offline: interpreter not found: $PY" >&2; exit 2; }

# Modules that need an optional dependency group: "<path>|<python module>|<group of pyproject.toml>".
NEEDS="monitor/audit/test_audit_gates.py|litellm|audit"

# ---- a clean environment ------------------------------------------------------------------------
KEEP=" PYTHON SOTA_NONCONFORMING_OUT MBT_OUT "
if [ -f "$REPO/.env.example" ]; then
  for name in $(grep -oE '^#?[A-Z][A-Z0-9_]*=' "$REPO/.env.example" | tr -d '#='); do
    case "$KEEP" in *" $name "*) ;; *) unset "$name" ;; esac
  done
fi
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/run_offline.XXXXXX")" || exit 2
trap 'rm -rf "$SCRATCH"' EXIT
export COMPARE_WORK="$SCRATCH/work"
export AUDIT_ROOT="$SCRATCH/audit"
mkdir -p "$COMPARE_WORK" "$AUDIT_ROOT"
export PYTHONPATH="$REPO"
export PYTHONDONTWRITEBYTECODE=1
export http_proxy="http://127.0.0.1:9" https_proxy="http://127.0.0.1:9"
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
export no_proxy="127.0.0.1,localhost" NO_PROXY="127.0.0.1,localhost"

# ---- the runner ---------------------------------------------------------------------------------
RUNNER=unittest
if [ "${RUN_OFFLINE_RUNNER:-}" != "unittest" ] && "$PY" -c "import pytest" >/dev/null 2>&1; then
  RUNNER=pytest
fi

MODULES=()
while IFS= read -r file; do
  case "$file" in *"$PATTERN"*) MODULES+=("$file") ;; esac
done < <(find tests monitor compare explain benchmarks sota_agents -name 'test_*.py' \
              -not -path '*/__pycache__/*' 2>/dev/null | LC_ALL=C sort)
if [ "${#MODULES[@]}" -eq 0 ]; then
  echo "run_offline: no test module found${PATTERN:+ for pattern '$PATTERN'}" >&2
  exit 2
fi

number() {                     # number "<text>" "<word>": the count that precedes <word>, or 0
  local n
  n="$(printf '%s\n' "$1" | grep -oE "[0-9]+ $2" | tail -1 | grep -oE '^[0-9]+')"
  echo "${n:-0}"
}

n_ok=0; n_fail=0; n_skip=0; t_tests=0; t_skipped=0; t_failed=0
OUT="$SCRATCH/module.out"
printf 'runner: %s, %s\n' "$RUNNER" "$("$PY" -c 'import sys; print("Python " + sys.version.split()[0])')"

for file in "${MODULES[@]}"; do
  # an optional dependency that is not installed
  need="$(printf '%s\n' $NEEDS | awk -F'|' -v f="$file" '$1 == f {print $2 "|" $3}')"
  if [ -n "$need" ] && ! "$PY" -c "import ${need%%|*}" >/dev/null 2>&1; then
    printf 'skip  %-46s needs the "%s" dependencies (%s is not installed): pip install -e ".[%s]"\n' \
           "$file" "${need##*|}" "${need%%|*}" "${need##*|}"
    n_skip=$((n_skip + 1))
    continue
  fi

  start=$(date +%s)
  tests=0; skipped=0; failed=0
  if ! grep -q 'unittest' "$file"; then
    # a test that is a plain script: it prints one line per check and its exit status is the verdict
    "$PY" "$file" >"$OUT" 2>&1; rc=$?
    tests="$(grep -cE '^ +ok ' "$OUT")"; failed="$(grep -cE '^ +FAIL' "$OUT")"
    tests=$((tests + failed)); unit=checks
    reasons=""
  elif [ "$RUNNER" = pytest ]; then
    "$PY" -m pytest -q -rs -p no:cacheprovider "$file" >"$OUT" 2>&1; rc=$?
    last="$(grep -E '(passed|failed|skipped|error|no tests ran)' "$OUT" | tail -1)"
    passed="$(number "$last" passed)"; skipped="$(number "$last" skipped)"
    failed=$(( $(number "$last" failed) + $(number "$last" 'errors?') ))
    tests=$((passed + skipped + failed)); unit=tests
    reasons="$(grep -E '^SKIPPED ' "$OUT" | sed -E 's/^SKIPPED \[[0-9]+\] [^ ]+: //' | sort -u)"
  else
    "$PY" -m unittest -v "$file" >"$OUT" 2>&1; rc=$?
    tests="$(number "$(grep -E '^Ran [0-9]+ tests?' "$OUT" | tail -1 | sed 's/^Ran //')" 'tests?')"
    verdict="$(tail -1 "$OUT")"
    skipped="$(printf '%s\n' "$verdict" | grep -oE 'skipped=[0-9]+' | grep -oE '[0-9]+')"; skipped="${skipped:-0}"
    f1="$(printf '%s\n' "$verdict" | grep -oE 'failures=[0-9]+' | grep -oE '[0-9]+')"
    f2="$(printf '%s\n' "$verdict" | grep -oE 'errors=[0-9]+' | grep -oE '[0-9]+')"
    failed=$(( ${f1:-0} + ${f2:-0} )); unit=tests
    reasons="$(grep -oE "skipped ['\"].*['\"]$" "$OUT" | sed -E "s/^skipped ['\"]//; s/['\"]$//" | sort -u)"
  fi
  secs=$(( $(date +%s) - start ))

  if [ "$rc" -eq 0 ] && [ "$tests" -gt 0 ]; then
    word=ok; n_ok=$((n_ok + 1))
  else
    word=FAIL; n_fail=$((n_fail + 1))
    [ "$failed" -gt 0 ] || failed=1
  fi
  printf '%-5s %-46s %3d %s, %d skipped, %d failed  (%ds)\n' "$word" "$file" "$tests" "$unit" "$skipped" "$failed" "$secs"
  if [ -n "$reasons" ]; then
    printf '%s\n' "$reasons" | sed 's/^/      skipped: /'
  fi
  if [ "$VERBOSE" -eq 1 ]; then
    sed 's/^/      | /' "$OUT"
  elif [ "$word" = FAIL ]; then
    tail -40 "$OUT" | sed 's/^/      | /'
  fi
  t_tests=$((t_tests + tests)); t_skipped=$((t_skipped + skipped)); t_failed=$((t_failed + failed))
done

printf 'total: %d modules ok, %d failed, %d not run; %d tests and checks, %d skipped, %d failed\n' \
       "$n_ok" "$n_fail" "$n_skip" "$t_tests" "$t_skipped" "$t_failed"
[ "$n_fail" -eq 0 ]
