# Locations and model names for shell scripts. Source it: `. "$(dirname "$0")/../env.sh"` (adjust the path).
# The same names and defaults as compare/paths.py.
COMPARE_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export COMPARE_REPO
export COMPARE_WORK="${COMPARE_WORK:-$PWD/work}"
export COMPARE_AGENTS_DIR="${COMPARE_AGENTS_DIR:-$COMPARE_WORK/agents}"
export BACKBONE_MODEL="${BACKBONE_MODEL:-gpt-5.6-sol}"
export SMALL_MODEL="${SMALL_MODEL:-gpt-5.6-luna}"
export DOCKER_BRIDGE_IP="${DOCKER_BRIDGE_IP:-172.17.0.1}"
