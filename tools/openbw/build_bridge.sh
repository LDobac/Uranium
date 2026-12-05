#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BWAPI_DIR="${URANIUM_OPENBW_TREE:-$ROOT/third_party}/bwapi"
[[ -f "$BWAPI_DIR/build/lib/libBWAPILIB.so" ]] || { echo "run tools/openbw/build.sh first" >&2; exit 1; }
GEN=()
if command -v ninja >/dev/null 2>&1; then GEN=(-G Ninja); fi
cmake -S "$ROOT/bridge/openbw" -B "$ROOT/bridge/openbw/build" ${GEN[@]+"${GEN[@]}"} -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DBWAPI_DIR="$BWAPI_DIR"
cmake --build "$ROOT/bridge/openbw/build" --parallel "$(nproc)"
echo "[bridge] $ROOT/bridge/openbw/build/liburanium_bridge.so"
